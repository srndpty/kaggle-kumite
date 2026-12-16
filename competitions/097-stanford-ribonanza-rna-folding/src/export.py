"""#097 選定済み勝者モデルの再ロード検証・全件生予測境界検査・submission.csv.zip 生成 CLI。"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from artifacts import (
    EXPORT_SUMMARY,
    FOLD_TRAIN_EVIDENCE,
    MODELS_BUNDLE,
    PROBE_PREDS,
    SUBMISSION_CSV,
    SUBMISSION_ZIP,
    export_artifact_contract,
    validate_submission_zip,
)
from cache import CACHE_DIR, PROBE_COUNT_PER_BUCKET, LoadedCache, load_or_build_cache
from experiment import (
    PLANS,
    RECIPES,
    check_submission_id_alignment_from_cache,
    load_selection_plan,
    make_assessor,
    receipt_file,
    source_spec,
    verify_run,
)
from final_selection import FINAL_SELECTION_FILE, verify_final_selection
from folds import (
    N_SPLITS,
    check_sequence_group_disjoint,
    compute_split_hash,
    make_cluster_splits,
)
from inputs import DATA, MAX_TRAIN_LEN, REPO, ROOT, SUBMISSION_COLUMNS, audit_input
from metric import apply_clip_postprocess, check_raw_predictions_pre_postprocess
from models import (
    TrainConfig,
    load_fold_models,
    load_fold_train_evidence,
    predict_concat_sequences,
    resolve_device,
    verify_target_weighting_train_only,
)

from kumite.provenance import file_sha256
from kumite.quality_gates import (
    CV_EVIDENCE,
    audit_export,
    create_export_recorder,
    publish_export,
    verify_selection,
)
from kumite.runs import RunStore


def verify_winner_cv_invariants(
    *,
    cv_store: RunStore,
    winner_id: str,
    expected_split_hash: str,
    cached: LoadedCache,
    splits: list[tuple[np.ndarray, np.ndarray]],
    cfg: TrainConfig,
) -> dict[str, object]:
    """勝者 CV の封印証跡・models.npz・fold_train_evidence.npz を照合し、不変条件を独立再実行する (P1-1)。"""
    ev_path = cv_store.runs_dir / winner_id / CV_EVIDENCE
    if not ev_path.is_file():
        raise FileNotFoundError(f"勝者 CV 証跡が見つかりません: {ev_path}")
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    rec = ev.get("record")
    if not isinstance(rec, dict) or rec.get("run_id") != winner_id:
        raise ValueError(f"CV 証跡の run_id が勝者と一致しません: {winner_id}")
    if rec.get("split_hash") != expected_split_hash:
        raise ValueError("CV 証跡の split_hash が active split と一致しません")

    assurance = ev.get("assurance")
    checks = assurance.get("checks") if isinstance(assurance, dict) else None
    if not isinstance(checks, list):
        raise ValueError("CV 証跡に assurance.checks が含まれていません")
    passed = [
        c
        for c in checks
        if isinstance(c, dict)
        and c.get("name") == "target_weighting_train_only"
        and c.get("status") == "passed"
    ]
    if not passed:
        raise ValueError("勝者 CV 証跡で target_weighting_train_only の通過が確認できません")

    artifacts = ev.get("artifacts")
    if (
        not isinstance(artifacts, dict)
        or MODELS_BUNDLE not in artifacts
        or FOLD_TRAIN_EVIDENCE not in artifacts
    ):
        raise ValueError("CV 証跡に models.npz または fold_train_evidence.npz が封印されていません")

    model_path = cv_store.artifact_path(winner_id, MODELS_BUNDLE)
    actual_model_sha = file_sha256(model_path)
    if actual_model_sha != artifacts[MODELS_BUNDLE]:
        raise ValueError("models.npz の SHA-256 が CV 証跡と一致しません")

    fev_path = cv_store.artifact_path(winner_id, FOLD_TRAIN_EVIDENCE)
    actual_fev_sha = file_sha256(fev_path)
    if actual_fev_sha != artifacts[FOLD_TRAIN_EVIDENCE]:
        raise ValueError("fold_train_evidence.npz の SHA-256 が CV 証跡と一致しません")

    # 永続化済みインデックス証跡から target_weighting_train_only を独立再実行して検証する
    fold_evidences = load_fold_train_evidence(fev_path)
    reverified = verify_target_weighting_train_only(
        fold_evidences=fold_evidences,
        splits=splits,
        reactivity=cached.reactivity,
        sn_filter=cached.sn_filter,
        signal_to_noise=cached.signal_to_noise,
        cluster_id=cached.cluster_id,
        cfg=cfg,
    )
    return {
        "winner_id": winner_id,
        "models_sha256": actual_model_sha,
        "fold_train_evidence_sha256": actual_fev_sha,
        "reverified_folds": reverified["n_folds_verified"],
    }


def write_submission_zip_streaming(
    out_zip: Path,
    *,
    models: list[torch.nn.Module],
    cached: LoadedCache,
    batch_size: int,
    device: torch.device,
    seq_chunk_size: int = 8192,
) -> dict[str, object]:
    """全テスト配列を clip=False でチャンク推論し、全件クリップ前境界検査・ストリーミングハッシュ後に ZIP 書出する。"""
    n_test = int(cached.test_seq_len.shape[0])
    total_pos = int(cached.test_id_max[-1]) + 1
    header = ",".join(SUBMISSION_COLUMNS) + "\n"

    written_rows = 0
    n_chunks = 0
    n_non_finite = 0
    raw_min = float("inf")
    raw_max = float("-inf")
    below_zero_count = 0
    above_one_count = 0
    raw_hasher = hashlib.sha256()

    with (
        zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf,
        zf.open(SUBMISSION_CSV, "w", force_zip64=True) as raw_fh,
    ):
        buf = io.BufferedWriter(raw_fh, buffer_size=4 * 1024 * 1024)
        buf.write(header.encode("ascii"))

        for s0 in range(0, n_test, seq_chunk_size):
            s1 = min(s0 + seq_chunk_size, n_test)
            chunk_indices = np.arange(s0, s1, dtype=np.int32)
            raw_preds = predict_concat_sequences(
                models,
                tokens_concat=cached.test_tokens_concat,
                seq_len=cached.test_seq_len,
                id_min=cached.test_id_min,
                id_max=cached.test_id_max,
                seq_indices=chunk_indices,
                batch_size=batch_size,
                device=device,
                clip=False,
            )
            id0 = int(cached.test_id_min[s0])
            id1 = int(cached.test_id_max[s1 - 1]) + 1
            expected_n = id1 - id0
            if id0 != written_rows:
                raise ValueError(f"書出 id 不連続: id0={id0}, written_rows={written_rows}")

            # P1-5: クリップ前に全チャンクの生予測の形状・有限性を厳密検査する
            n_non_finite += int((~np.isfinite(raw_preds)).sum())
            check_raw_predictions_pre_postprocess(raw_preds, (expected_n, 2))
            raw_c = np.ascontiguousarray(raw_preds, dtype=np.float32)
            raw_hasher.update(raw_c.tobytes())
            raw_min = min(raw_min, float(raw_c.min()))
            raw_max = max(raw_max, float(raw_c.max()))
            below_zero_count += int((raw_c < 0.0).sum())
            above_one_count += int((raw_c > 1.0).sum())
            n_chunks += 1

            preds = apply_clip_postprocess(raw_c)
            ids = np.arange(id0, id1, dtype=np.int64)
            sub_step = 131_072
            for k0 in range(0, expected_n, sub_step):
                k1 = min(k0 + sub_step, expected_n)
                lines = [
                    f"{rid},{v0:.5f},{v1:.5f}\n"
                    for rid, v0, v1 in zip(
                        ids[k0:k1].tolist(),
                        preds[k0:k1, 0].tolist(),
                        preds[k0:k1, 1].tolist(),
                        strict=True,
                    )
                ]
                buf.write("".join(lines).encode("ascii"))
            written_rows += expected_n

        buf.flush()

    if written_rows != total_pos:
        raise ValueError(f"総書出行数不一致: written={written_rows} != expected={total_pos}")
    total_elements = written_rows * 2
    return {
        "n_test_sequences": n_test,
        "n_positions": written_rows,
        "n_elements": total_elements,
        "n_non_finite": n_non_finite,
        "min": raw_min,
        "max": raw_max,
        "below_zero_rate": below_zero_count / max(total_elements, 1),
        "above_one_rate": above_one_count / max(total_elements, 1),
        "n_chunks": n_chunks,
        "raw_stream_sha256": raw_hasher.hexdigest(),
    }


def run_export(
    *,
    export_id: str,
    phase: str = "p4",
    final_selection_path: Path | None = None,
    root: Path = ROOT,
    repo: Path = REPO,
    data_dir: Path = DATA,
    cache_dir: Path = CACHE_DIR,
    n_splits: int = N_SPLITS,
    max_train_len: int = MAX_TRAIN_LEN,
    probe_per_bucket: int = PROBE_COUNT_PER_BUCKET,
    epochs_override: int | None = None,
    device_str: str = "auto",
) -> Path:
    """選定済み勝者モデルを再ロード検証し、全テスト生予測境界検査のうえ submission.csv.zip を公開する。"""
    manifest = audit_input(data_dir)
    cv_store = RunStore(root)
    export_store = RunStore(root / "outputs" / "exports")

    cached_ro = load_or_build_cache(
        manifest=manifest,
        cache_dir=cache_dir,
        max_train_len=max_train_len,
        probe_per_bucket=probe_per_bucket,
        read_only=True,
    )
    has_sn1 = (cached_ro.sn_filter[:, 0] == 1) | (cached_ro.sn_filter[:, 1] == 1)
    splits = make_cluster_splits(cached_ro.cluster_id, has_sn1, n_splits=n_splits)
    split_hash = compute_split_hash(len(cached_ro.tokens), splits)
    assess = make_assessor(
        cached_ro,
        splits,
        expected_data_hash=manifest.data_hash,
        expected_split_hash=split_hash,
    )

    adopted_phase = phase
    fs_sha256: str | None = None
    if phase == "p6" or final_selection_path is not None:
        fs_path = (
            final_selection_path
            if final_selection_path is not None
            else (root / FINAL_SELECTION_FILE)
        )
        if not fs_path.is_file():
            raise FileNotFoundError(
                f"最終採用証跡が存在しません。先に final_selection.py write を実行してください: {fs_path}"
            )
        decision = verify_final_selection(
            cv_store=cv_store,
            assess=assess,
            receipt_path=fs_path,
            root=root,
        )
        adopted_phase = decision.adopted_phase
        fs_sha256 = file_sha256(fs_path)
        plan = load_selection_plan(adopted_phase, root)
        rec_path = receipt_file(adopted_phase, root)
        if not rec_path.is_file():
            raise FileNotFoundError(
                f"選定記録が存在しません。先に select を実行してください: {rec_path}"
            )
        selected = verify_selection(cv_store, plan, rec_path, assess)
        if selected.winner != decision.final_winner:
            raise ValueError(
                f"最終採用証跡と active selection の勝者が不一致です: "
                f"final={decision.final_winner}, active={selected.winner}"
            )
    else:
        plan = load_selection_plan(phase, root)
        rec_path = receipt_file(phase, root)
        if not rec_path.is_file():
            raise FileNotFoundError(
                f"選定記録が存在しません。先に select を実行してください: {rec_path}"
            )
        selected = verify_selection(cv_store, plan, rec_path, assess)

    winner_id = selected.winner
    recipe_name = winner_id.split("-")[0]
    recipe = RECIPES[recipe_name]
    base_source = source_spec(
        recipe,
        manifest,
        policy_root=root,
        n_splits=n_splits,
        max_train_len=max_train_len,
        epochs_override=epochs_override,
    )
    rel_prefix = ROOT.relative_to(REPO).as_posix()
    export_files = (
        f"{rel_prefix}/src/export.py",
        f"{rel_prefix}/src/final_selection.py",
    )
    device = resolve_device(device_str)

    n_test_positions = int(cached_ro.test_id_max[-1]) + 1
    exp_contract = export_artifact_contract(
        n_test_positions=n_test_positions,
        n_folds=n_splits,
        arch=recipe.arch,
    )
    recorder = create_export_recorder(cv_store, export_id, base_source, export_files=export_files)

    def write_export_outputs(stage: Path, winner_record: object) -> None:
        _ = winner_record
        cached = load_or_build_cache(
            manifest=manifest,
            cache_dir=cache_dir,
            max_train_len=max_train_len,
            probe_per_bucket=probe_per_bucket,
            recorder=recorder,
            read_only=True,
        )
        recorder.run(
            "sequence_group_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": manifest.data_hash, "split_hash": split_hash},
            check=lambda: check_sequence_group_disjoint(cached.cluster_id, splits),
        )
        recorder.run(
            "submission_id_alignment",
            kind="invariant",
            boundary="prepare",
            subject_hashes={
                "data_hash": manifest.data_hash,
                "test_cache": cached.asset_hashes["test_cache.npz"],
            },
            check=lambda: check_submission_id_alignment_from_cache(cached),
        )
        src_model_path = cv_store.artifact_path(winner_id, MODELS_BUNDLE)
        src_fev_path = cv_store.artifact_path(winner_id, FOLD_TRAIN_EVIDENCE)
        train_cfg = recipe.to_train_config(epochs_override=epochs_override)
        recorder.run(
            "target_weighting_train_only",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={
                "data_hash": manifest.data_hash,
                "models_sha256": file_sha256(src_model_path),
                "fold_train_evidence_sha256": file_sha256(src_fev_path),
            },
            check=lambda: verify_winner_cv_invariants(
                cv_store=cv_store,
                winner_id=winner_id,
                expected_split_hash=split_hash,
                cached=cached,
                splits=splits,
                cfg=train_cfg,
            ),
        )

        # モデル束を stage に複製し、その実際の公開対象ファイルから再ロードして推論する
        staged_model_path = stage / MODELS_BUNDLE
        shutil.copy2(src_model_path, staged_model_path)
        reloaded_models, meta = load_fold_models(staged_model_path, device=device)

        # 1) 全テスト配列のクリップ前生予測を全チャンク検査し、ストリーミング ZIP を生成する (P1-5)
        out_zip = stage / SUBMISSION_ZIP
        raw_stats = write_submission_zip_streaming(
            out_zip,
            models=reloaded_models,
            cached=cached,
            batch_size=max(256, recipe.batch_size),
            device=device,
        )
        raw_stream_sha = str(raw_stats["raw_stream_sha256"])
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": manifest.data_hash,
                "raw_stream_sha256": raw_stream_sha,
            },
            check=lambda: raw_stats,
        )

        # 2) 全 (future, seq_len) バケットを網羅する固定プローブでモデル再ロードパリティを検証する (P2-5)
        saved_probe_preds = np.load(cv_store.artifact_path(winner_id, PROBE_PREDS))
        reloaded_probe_raw = predict_concat_sequences(
            reloaded_models,
            tokens_concat=cached.test_tokens_concat,
            seq_len=cached.test_seq_len,
            id_min=cached.test_id_min,
            id_max=cached.test_id_max,
            seq_indices=cached.probe_seq_indices,
            batch_size=max(256, recipe.batch_size),
            device=device,
            clip=False,
        )
        check_raw_predictions_pre_postprocess(reloaded_probe_raw, saved_probe_preds.shape)
        reloaded_probe_preds = apply_clip_postprocess(reloaded_probe_raw)
        max_abs_diff = float(np.max(np.abs(saved_probe_preds - reloaded_probe_preds)))

        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left=saved_probe_preds,
            right=reloaded_probe_preds,
            left_label="cv_saved_probe_preds",
            right_label="reloaded_model_probe_preds",
            subject_paths={
                MODELS_BUNDLE: staged_model_path,
                SUBMISSION_ZIP: out_zip,
            },
            atol=1e-4,
        )

        summary: dict[str, object] = {
            "winner_id": winner_id,
            "adopted_phase": adopted_phase,
            "arch": str(meta["arch"]),
            "n_folds": int(meta["n_folds"]),
            "n_test_sequences": int(cached.test_seq_len.shape[0]),
            "n_test_positions": n_test_positions,
            "probe_max_abs_diff": max_abs_diff,
            "submission_sha256": file_sha256(out_zip),
            "raw_stream_sha256": raw_stream_sha,
            "n_raw_chunks": int(str(raw_stats["n_chunks"])),
        }
        if fs_sha256 is not None:
            summary["final_selection_sha256"] = fs_sha256
        (stage / EXPORT_SUMMARY).write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def validate_outputs(stage: Path) -> None:
        validate_submission_zip(
            stage / SUBMISSION_ZIP,
            {"n_test_positions": n_test_positions},
        )

    publish_export(
        cv_store,
        export_id,
        plan=plan,
        receipt=rec_path,
        assess=assess,
        source=base_source,
        write=write_export_outputs,
        required_outputs=(SUBMISSION_ZIP, MODELS_BUNDLE, EXPORT_SUMMARY),
        validate_outputs=validate_outputs,
        export_files=export_files,
        artifact_contract=exp_contract,
        recorder=recorder,
    )
    return export_store.artifact_path(export_id, SUBMISSION_ZIP)


def verify_published_export(
    *,
    export_id: str,
    phase: str = "p4",
    root: Path = ROOT,
    repo: Path = REPO,
    data_dir: Path = DATA,
    cache_dir: Path = CACHE_DIR,
    n_splits: int = N_SPLITS,
    max_train_len: int = MAX_TRAIN_LEN,
    probe_per_bucket: int = PROBE_COUNT_PER_BUCKET,
    final_selection_path: Path | None = None,
) -> dict[str, object]:
    """公開済み export を選定記録（および指定時は P4→P6 最終採用証跡）結合のうえ semantic_reverified で監査する。"""
    manifest = audit_input(data_dir)
    cv_store = RunStore(root)
    export_store = RunStore(root / "outputs" / "exports")

    cached = load_or_build_cache(
        manifest=manifest,
        cache_dir=cache_dir,
        max_train_len=max_train_len,
        probe_per_bucket=probe_per_bucket,
        read_only=True,
    )
    has_sn1 = (cached.sn_filter[:, 0] == 1) | (cached.sn_filter[:, 1] == 1)
    splits = make_cluster_splits(cached.cluster_id, has_sn1, n_splits=n_splits)
    split_hash = compute_split_hash(len(cached.tokens), splits)
    assess = make_assessor(
        cached,
        splits,
        expected_data_hash=manifest.data_hash,
        expected_split_hash=split_hash,
    )
    final_decision_dict: dict[str, object] | None = None
    if final_selection_path is not None:
        decision = verify_final_selection(
            cv_store=cv_store,
            assess=assess,
            receipt_path=final_selection_path,
            root=root,
        )
        selected = decision.active_selection
        final_decision_dict = decision.to_receipt_dict()
    else:
        plan = load_selection_plan(phase, root)
        rec_path = receipt_file(phase, root)
        selected = verify_selection(cv_store, plan, rec_path, assess)
    recipe_name = selected.winner.split("-")[0]
    recipe = RECIPES[recipe_name]
    exp_contract = export_artifact_contract(
        n_test_positions=int(cached.test_id_max[-1]) + 1,
        n_folds=n_splits,
        arch=recipe.arch,
    )
    audit = audit_export(
        export_store,
        export_id,
        artifact_contract=exp_contract,
        expected_selection=selected,
        require_level="semantic_reverified",
    )
    out: dict[str, object] = {
        "export_id": export_id,
        "winner": selected.winner,
        "level": audit.level,
        "unverified_aspects": audit.unverified_aspects,
    }
    if final_decision_dict is not None:
        out["final_selection"] = final_decision_dict
    return out


def _verify_saved_recipe_matches(cv_store: RunStore, run_id: str, recipe_name: str) -> None:
    """保存済み cv_evidence.json のレシピ名と指定 recipe_name の一致を厳密検査する (P1-2)。"""
    ev_path = cv_store.runs_dir / run_id / CV_EVIDENCE
    if not ev_path.is_file():
        raise FileNotFoundError(f"CV 証跡が見つかりません: {ev_path}")
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    rec = ev.get("record")
    saved_name = rec.get("params", {}).get("name") if isinstance(rec, dict) else None
    if saved_name != recipe_name:
        raise ValueError(
            f"保存済み run ({run_id}) のレシピ ({saved_name!r}) が指定レシピ ({recipe_name!r}) と一致しません"
        )


def export_baseline_submission(
    *,
    run_id: str = "E00",
    recipe_name: str = "E00",
    out_dir: Path | None = None,
    root: Path = ROOT,
    data_dir: Path = DATA,
    cache_dir: Path = CACHE_DIR,
    n_splits: int = N_SPLITS,
    max_train_len: int = MAX_TRAIN_LEN,
    probe_per_bucket: int = PROBE_COUNT_PER_BUCKET,
    epochs_override: int | None = None,
    device_str: str = "auto",
) -> Path:
    """公開済み CV run (E00) から上書き禁止・原子的公開で P3 初回提出 ZIP と証跡を生成する (P1-2)。"""
    target_dir = out_dir if out_dir is not None else (root / "outputs" / "p3_baseline")
    out_zip = target_dir / f"{run_id.lower()}_submission.csv.zip"
    out_ev = target_dir / f"{run_id.lower()}_p3_export_evidence.json"
    if out_zip.exists() or out_ev.exists():
        raise FileExistsError(f"既存の P3 Baseline 成果物は上書きしません: {out_zip} / {out_ev}")

    cv_store = RunStore(root)
    _verify_saved_recipe_matches(cv_store, run_id, recipe_name)
    cv_audit = verify_run(
        run_id=run_id,
        recipe_name=recipe_name,
        root=root,
        data_dir=data_dir,
        cache_dir=cache_dir,
        n_splits=n_splits,
        max_train_len=max_train_len,
        probe_per_bucket=probe_per_bucket,
    )
    manifest = audit_input(data_dir)
    cached = load_or_build_cache(
        manifest=manifest,
        cache_dir=cache_dir,
        max_train_len=max_train_len,
        probe_per_bucket=probe_per_bucket,
        read_only=True,
    )
    has_sn1 = (cached.sn_filter[:, 0] == 1) | (cached.sn_filter[:, 1] == 1)
    splits = make_cluster_splits(cached.cluster_id, has_sn1, n_splits=n_splits)
    split_hash = compute_split_hash(len(cached.tokens), splits)
    recipe = RECIPES[recipe_name]
    train_cfg = recipe.to_train_config(epochs_override=epochs_override)
    inv_res = verify_winner_cv_invariants(
        cv_store=cv_store,
        winner_id=run_id,
        expected_split_hash=split_hash,
        cached=cached,
        splits=splits,
        cfg=train_cfg,
    )

    device = resolve_device(device_str)
    models, meta = load_fold_models(cv_store.artifact_path(run_id, MODELS_BUNDLE), device=device)

    saved_probe_preds = np.load(cv_store.artifact_path(run_id, PROBE_PREDS))
    reloaded_probe_raw = predict_concat_sequences(
        models,
        tokens_concat=cached.test_tokens_concat,
        seq_len=cached.test_seq_len,
        id_min=cached.test_id_min,
        id_max=cached.test_id_max,
        seq_indices=cached.probe_seq_indices,
        batch_size=max(256, recipe.batch_size),
        device=device,
        clip=False,
    )
    check_raw_predictions_pre_postprocess(reloaded_probe_raw, saved_probe_preds.shape)
    reloaded_probe_preds = apply_clip_postprocess(reloaded_probe_raw)
    max_abs_diff = float(np.max(np.abs(saved_probe_preds - reloaded_probe_preds)))
    if max_abs_diff > 1e-4:
        raise ValueError(f"P3 baseline probe reload parity 超過: max_abs_diff={max_abs_diff}")

    # 一時ディレクトリで全生成・全行検証・ハッシュ計算を完了してから原子的に正式パスへ配置する
    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target_dir, prefix=f".tmp-{run_id.lower()}-") as tmp_s:
        tmp_dir = Path(tmp_s)
        stage_zip = tmp_dir / out_zip.name
        stage_ev = tmp_dir / out_ev.name
        raw_stats = write_submission_zip_streaming(
            stage_zip,
            models=models,
            cached=cached,
            batch_size=max(256, recipe.batch_size),
            device=device,
        )
        n_test_positions = int(cached.test_id_max[-1]) + 1
        validate_submission_zip(stage_zip, {"n_test_positions": n_test_positions})

        evidence = {
            "run_id": run_id,
            "recipe": recipe_name,
            "arch": str(meta["arch"]),
            "cv_audit": cv_audit,
            "cv_invariants": inv_res,
            "probe_max_abs_diff": max_abs_diff,
            "raw_stats": raw_stats,
            "submission_zip": out_zip.name,
            "submission_sha256": file_sha256(stage_zip),
        }
        stage_ev.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if out_zip.exists() or out_ev.exists():
            raise FileExistsError(f"公開直前に既存の P3 Baseline 成果物を検出しました: {out_zip}")
        stage_zip.replace(out_zip)
        stage_ev.replace(out_ev)
    return out_zip


def main() -> None:
    parser = argparse.ArgumentParser(description="#097 Ribonanza export・再監査 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="選定済み勝者から submission.csv.zip を生成・公開する")
    p_exp.add_argument("--export-id", required=True)
    p_exp.add_argument("--phase", default="p4", choices=sorted(PLANS))
    p_exp.add_argument(
        "--final-selection",
        default=None,
        help="P4→P6 最終採用証跡 JSON パス（--phase p6 時は既定で final_selection.json を必須参照）",
    )
    p_exp.add_argument("--epochs", type=int, default=None)
    p_exp.add_argument("--device", default="auto")

    p_p3 = sub.add_parser(
        "p3-baseline", help="公開済み E00 から重複学習なしで P3 初回提出 ZIP を生成する"
    )
    p_p3.add_argument("--run-id", default="E00")
    p_p3.add_argument("--recipe", default="E00", choices=sorted(RECIPES))
    p_p3.add_argument("--epochs", type=int, default=None)
    p_p3.add_argument("--device", default="auto")

    p_ver = sub.add_parser("verify", help="公開済み export を semantic_reverified で再監査する")
    p_ver.add_argument("--export-id", required=True)
    p_ver.add_argument("--phase", default="p6", choices=sorted(PLANS))
    p_ver.add_argument(
        "--final-selection",
        default=str(ROOT / FINAL_SELECTION_FILE),
        help="P4→P6 最終採用証跡 JSON パス（空文字なら --phase のみ照合）",
    )

    args = parser.parse_args()
    if args.cmd == "export":
        fs_path = Path(args.final_selection) if args.final_selection else None
        out = run_export(
            export_id=args.export_id,
            phase=args.phase,
            final_selection_path=fs_path,
            epochs_override=args.epochs,
            device_str=args.device,
        )
        print(f"published submission: {out}")
    elif args.cmd == "p3-baseline":
        out = export_baseline_submission(
            run_id=args.run_id,
            recipe_name=args.recipe,
            epochs_override=args.epochs,
            device_str=args.device,
        )
        print(f"wrote P3 baseline submission: {out}")
    elif args.cmd == "verify":
        fs_path = Path(args.final_selection) if args.final_selection else None
        res = verify_published_export(
            export_id=args.export_id,
            phase=args.phase,
            final_selection_path=fs_path,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
