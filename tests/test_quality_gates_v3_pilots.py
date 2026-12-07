"""Quality Gate v3 Phase C: 実コンペ 5 題パイロット検証テスト。

順序:
- C1: #008 Microsoft Malware Prediction (G301, G303, G308)
- C2: #056 LLM - Detect AI Generated Text (G307, G304, G306)
- C3: #062 RSNA Pneumonia Detection Challenge (G302, G304, G306, G307)
- C4: #057 Kaggle - LLM Science Exam (G304, G305, G307, G302)
- C5: #017 Riiid Answer Correctness Prediction (G304, G306, G301, external_evaluation="unavailable")

各パイロットで 区分 A（過去の修正前実装または targeted mutation）・区分 B（現行 v2 + 個別検証）・
区分 C（現行実コンペコード + v3 共通基盤）を分離して検証し、v3 の追加的な検出効果を実証する。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pilot_adapters_v3 import (
    DETECT_AI_DIR,
    MALWARE_DIR,
    RIIID_DIR,
    RSNA_DIR,
    SCIENCE_DIR,
    activate_modules,
    detect_ai_model_validator_contract,
    detect_ai_nll_validator_contract,
    detect_ai_submission_validator_contract,
    deterministic_nll_stub,
    load_competition_modules,
    load_module_from_file,
    malware_holdout_reconciler_contract,
    malware_unknown_validator_contract,
    riiid_holdout_reconciler_contract,
    riiid_state_validator_contract,
    rsna_audit_reconciler_contract,
    rsna_detection_validator_contract,
    science_retrieval_reconciler_contract,
)

from kumite.contracts import (
    AnalysisManifest,
    ArraySchema,
    ArtifactContract,
    DerivedAssetContract,
    DerivedAssetStore,
    JsonSchema,
    NpzSchema,
    PinnedAsset,
    TableSchema,
    audit_analysis_bundle,
    canonical_sha256,
    parse_gate_policy_bytes,
    stage_pinned_files,
    verify_pinned_asset,
    write_analysis_bundle,
)
from kumite.crossfit import FoldOutput, cross_fit_splits, split_roles
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    dense_oof,
    publish_export,
    reserve_cv,
    select_runs,
    verify_cv_run,
    verify_export,
    write_selection,
)
from kumite.runs import RunStore


def _setup_isolated_v3_comp(
    tmp_path: Path,
    name: str,
    real_comp_dir: Path,
    src_files: tuple[str, ...],
    policy_toml: str,
    *,
    extra_rel_files: tuple[str, ...] = (),
) -> tuple[Path, RunStore]:
    """実コンペのソースを無改変で `tmp_path` へ一時コピーし、隔離した v3 `RunStore` を作る。"""
    comp = tmp_path / name
    (comp / "src").mkdir(parents=True)
    for fname in src_files:
        shutil.copy2(real_comp_dir / "src" / fname, comp / "src" / fname)
    for rel in extra_rel_files:
        dst = comp / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(real_comp_dir / rel, dst)
    (comp / "quality-gates.toml").write_text(policy_toml, encoding="utf-8")
    return comp, RunStore(comp)


V2_POLICY = "version = 2\n"


def _publish_v2_formal_cv(
    tmp_path: Path,
    name: str,
    real_comp_dir: Path,
    src_files: tuple[str, ...],
    rel_files: tuple[str, ...],
    settings: dict[str, object],
    execution: ExecutionContract,
    evaluation: Evaluation,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    result: Any,
    write: Callable[[Path], object],
    shape: tuple[int, ...],
    assess: Any,
    *,
    extra_rel_files: tuple[str, ...] = (),
) -> str:
    """v2 の正式な reserve_cv / publish_cv_run / verify_cv_run を通し、公開された run_id を返す。"""
    comp, store = _setup_isolated_v3_comp(
        tmp_path, name, real_comp_dir, src_files, V2_POLICY, extra_rel_files=extra_rel_files
    )
    source = _source_for_isolated_comp(comp, rel_files, settings, execution)
    plan = SelectionPlan(("V2",), 0.0, {"pilot": "v2-control"})

    def _write(out: Path) -> None:
        write(out)

    with reserve_cv(store, "V2", source, {}, plan) as (res, start):
        publish_cv_run(
            store,
            res,
            evaluation,
            Trial("v2", "同じ障害を v2 正式経路で公開する", "v2", "pilot"),
            y,
            splits,
            result,
            0.01,
            _write,
            save_query=False,
            gate=(source, start, shape),
        )
    verified = verify_cv_run(store, "V2", assess)
    assert verified.run_id == "V2"
    return verified.run_id


def _source_for_isolated_comp(
    comp: Path,
    rel_files: tuple[str, ...],
    settings: dict[str, object],
    execution: ExecutionContract,
    *,
    import_roots: tuple[str, ...] = ("src",),
) -> SourceSpec:
    return SourceSpec(
        root=comp,
        files=("quality-gates.toml", *rel_files),
        settings=settings,
        import_roots=import_roots,
        execution=execution,
    )


# ===========================================================================
# Pilot C1: #008 Microsoft Malware Prediction (G301, G303, G308)
# ===========================================================================

C1_POLICY = """\
version = 3

[v3]
task_family = "tabular"
uses_external_assets = false
uses_pretrained_model = false
uses_derived_cache = false
has_postprocessing = false
has_dual_execution_path = false
uses_holdout = true
external_evaluation = "kaggle_late"
required_invariants = ["unknown_mask_integrity"]
"""


def _build_c1_archive(path: Path, prep_mod: Any) -> None:
    """`prepare.prepare` で `high` 列が成立し、known / unknown 両方の行が出る軽量 ZIP を作る。"""
    import csv
    import io
    from zipfile import ZipFile

    fields = [prep_mod.ID, *prep_mod.FEATURES]
    with ZipFile(path, "w") as archive:
        for split in ("train", "test"):
            header = [*fields, prep_mod.TARGET] if split == "train" else fields[:]
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=header)
            writer.writeheader()
            n_rows = 2600 if split == "train" else 2
            for i in range(n_rows):
                # role-0 に 1050 種以上の既知 ProductName を作り、後半は半分が既知・半分が未知になるようにする
                if split == "train":
                    if i < 1200:
                        prod = f"known-{i}"
                    else:
                        prod = f"known-{i % 200}" if i % 2 == 0 else f"novel-{i}"
                else:
                    prod = f"known-{i}"
                row: dict[str, object] = {
                    prep_mod.ID: f"{split}{i}",
                    prep_mod.VERSION: (f"1.{i // 200}.1.0" if split == "train" else "1.20.1.0"),
                    "Census_TotalPhysicalRAM": (i % 140) + 1,
                    "ProductName": prod,
                }
                if split == "train":
                    row[prep_mod.TARGET] = (i + (i % 7 == 0)) % 2
                writer.writerow(row)
            archive.writestr(f"{split}.csv", buf.getvalue())
        archive.writestr(
            "sample_submission.csv",
            f"{prep_mod.ID},{prep_mod.TARGET}\ntest0,0.5\ntest1,0.5\n",
        )


def _prepare_c1_real_dataset(tmp_path: Path) -> dict[str, Any]:
    """実コンペ `#008` の `prepare.prepare` + `model.dictionaries` + `model.design` を実行する。"""
    mods = load_competition_modules(MALWARE_DIR, ("prepare", "model", "experiment"))
    prep_mod: Any = mods["prepare"]
    model_mod: Any = mods["model"]
    exp_mod: Any = mods["experiment"]

    archive = tmp_path / "c1_official.zip"
    prepared_dir = tmp_path / "c1_prepared"
    _build_c1_archive(archive, prep_mod)
    prep_mod.prepare(archive, prepared_dir)
    manifest: dict[str, Any] = json.loads((prepared_dir / "manifest.json").read_bytes())

    import polars as pl

    roles_frames = [pl.read_parquet(prepared_dir / f"role-{r}.parquet") for r in range(4)]
    dev = pl.concat(roles_frames)
    holdout = pl.read_parquet(prepared_dir / "role-4.parquet")
    roles = np.concatenate(
        [np.full(frame.height, r, dtype=np.int64) for r, frame in enumerate(roles_frames)]
    )
    splits = [(np.flatnonzero(roles <= r), np.flatnonzero(roles == r + 1)) for r in range(3)]
    y_dev = dev[prep_mod.TARGET].to_numpy().astype(np.int64)
    y_hold = holdout[prep_mod.TARGET].to_numpy().astype(np.int64)

    # 実コンペ model.dictionaries / model.design で未知カテゴリマスクを生成する
    recipe = model_mod.Recipe()
    numbers: list[str] = manifest["numbers"]
    cats: list[str] = manifest["cats"]
    high: list[str] = manifest["high"]
    ram_idx = numbers.index("Census_TotalPhysicalRAM")

    # CV 用未知マスク（各検証 fold ごとに学習側辞書のみで未知判定）
    oof_unknown_all = np.zeros(len(y_dev), dtype=np.bool_)
    oof_preds = np.full(len(y_dev), np.nan, dtype=np.float64)
    for train_idx, valid_idx in splits:
        tr_frame = dev[train_idx.tolist()]
        va_frame = dev[valid_idx.tolist()]
        dictionary = model_mod.dictionaries(tr_frame, cats)
        x_tr, _, _, _ = model_mod.design(tr_frame, numbers, cats, high, dictionary, recipe)
        x_va, _, unk_va, _ = model_mod.design(va_frame, numbers, cats, high, dictionary, recipe)
        oof_unknown_all[valid_idx] = unk_va.all_columns
        # 軽量な決定的スコアリング（実前処理・実未知マスク・実評価をそのまま使う）
        x_tr_arr = np.asarray(x_tr, dtype=np.float64)
        x_va_arr = np.asarray(x_va, dtype=np.float64)
        col_mean = float(np.nanmean(x_tr_arr[:, ram_idx]))
        raw_score = np.nan_to_num(x_va_arr[:, ram_idx], nan=col_mean) - col_mean
        oof_preds[valid_idx] = 1.0 / (1.0 + np.exp(-np.clip(raw_score / 50.0, -4.0, 4.0)))

    # ホールドアウト用未知マスク・統計・予測（dev 全行の辞書から実 model.design で生成）
    full_dict = model_mod.dictionaries(dev, cats)
    x_dev_full, _, _, _ = model_mod.design(dev, numbers, cats, high, full_dict, recipe)
    x_hold, _, hold_unknown, hold_stats = model_mod.design(
        holdout, numbers, cats, high, full_dict, recipe
    )
    dev_mean = float(np.nanmean(np.asarray(x_dev_full, dtype=np.float64)[:, ram_idx]))
    hold_raw = (
        np.nan_to_num(np.asarray(x_hold, dtype=np.float64)[:, ram_idx], nan=dev_mean) - dev_mean
    )
    hold_preds = 1.0 / (1.0 + np.exp(-np.clip(hold_raw / 50.0, -4.0, 4.0)))
    hold_rows = np.arange(len(y_hold), dtype=np.int64)

    return {
        "mods": mods,
        "prep_mod": prep_mod,
        "model_mod": model_mod,
        "exp_mod": exp_mod,
        "manifest": manifest,
        "data_hash": file_sha256(prepared_dir / "manifest.json"),
        "splits": splits,
        "y_dev": y_dev,
        "oof_preds": oof_preds,
        "oof_unknown_all": oof_unknown_all,
        "y_hold": y_hold,
        "hold_rows": hold_rows,
        "hold_preds": hold_preds,
        "hold_unknown": hold_unknown,
        "hold_stats": hold_stats,
    }


def test_pilot_c1_malware_prediction(tmp_path: Path) -> None:
    """C1 (#008 Malware): 区分 A (mutation) / 区分 B (現行 v2) / 区分 C (v3 共通基盤) を実コードで検証。"""
    ds = _prepare_c1_real_dataset(tmp_path)
    exp_mod: Any = ds["exp_mod"]
    y_dev: np.ndarray = ds["y_dev"]
    oof_preds: np.ndarray = ds["oof_preds"]
    splits = ds["splits"]
    validated = np.sort(np.concatenate([v for _, v in splits]))
    y_val = y_dev[validated]
    p_val = oof_preds[validated]
    unk_bool: np.ndarray = ds["oof_unknown_all"][validated]
    assert unk_bool.dtype == np.bool_
    assert bool(unk_bool.any()) and bool((~unk_bool).any())

    # ------------------------------------------------------------------
    # 区分 A: 過去の修正前コードは単一スカッシュコミット dcf79cc のため取得不可。
    # 当時の契約不足を模擬した明示的 targeted mutation で障害再現を確認する。
    # ------------------------------------------------------------------
    int64_mask = unk_bool.astype(np.int64)
    # Mutation A1: validate_unknown を省いた旧監査では int64 マスクが fancy indexing として静かに通る
    mutated_known_rows = len(y_val[~int64_mask])
    assert mutated_known_rows == len(
        y_val
    )  # 本来の known 行数と異なり、全行数の誤集計が例外なく通る
    assert mutated_known_rows != int((~unk_bool).sum())

    # ------------------------------------------------------------------
    # 区分 B: 現行 v2 + 個別検証器による拒否確認
    # ------------------------------------------------------------------
    with pytest.raises(ValueError, match="shape or dtype"):
        exp_mod.validate_unknown(int64_mask, len(y_val))
    with pytest.raises(ValueError, match="shape or dtype"):
        exp_mod.audit(y_val, p_val, int64_mask)
    with pytest.raises(ValueError, match="shape or dtype"):
        exp_mod.check_saved_unknown(unk_bool[:-1], unk_bool)
    flipped_mask = unk_bool.copy()
    flipped_mask[0] = ~flipped_mask[0]
    with pytest.raises(ValueError, match="Saved unknown mask differs"):
        exp_mod.check_saved_unknown(flipped_mask, unk_bool)

    # ------------------------------------------------------------------
    # 区分 C: 現行実コンペコード + Quality Gate v3 共通基盤
    # ------------------------------------------------------------------
    comp, store = _setup_isolated_v3_comp(
        tmp_path,
        "c1_v3",
        MALWARE_DIR,
        ("prepare.py", "model.py", "experiment.py"),
        C1_POLICY,
    )
    ref_dir = tmp_path / "c1_refs"
    ref_dir.mkdir()
    expected_unk_path = ref_dir / "expected_unknown.npy"
    np.save(expected_unk_path, unk_bool)
    hold_y_path = ref_dir / "holdout_y.npy"
    hold_rows_path = ref_dir / "holdout_rows.npy"
    hold_unk_all_path = ref_dir / "holdout_unk_all.npy"
    hold_unk_nosig_path = ref_dir / "holdout_unk_nosig.npy"
    hold_stats_path = ref_dir / "holdout_stats.json"
    np.save(hold_y_path, ds["y_hold"])
    np.save(hold_rows_path, ds["hold_rows"])
    np.save(hold_unk_all_path, ds["hold_unknown"].all_columns)
    np.save(hold_unk_nosig_path, ds["hold_unknown"].without_signature)
    hold_stats_path.write_text(json.dumps(ds["hold_stats"]), encoding="utf-8")

    split_hash = array_sha256(split_roles(len(y_dev), splits))
    assess = dense_oof(
        y_dev, splits, exp_mod.score, expected_shape=(len(y_dev),), data_hash=ds["data_hash"]
    )
    exec_contract = ExecutionContract(ds["data_hash"], {"recipe": "E00", "pilot": "C1"})
    source = _source_for_isolated_comp(
        comp,
        ("src/prepare.py", "src/model.py", "src/experiment.py"),
        {"pilot": "C1"},
        exec_contract,
    )
    plan = SelectionPlan(("E00",), 0.0005, {"candidates": ["E00"]})
    evaluation = Evaluation(
        "008-microsoft-malware-prediction",
        "roc_auc",
        True,
        exp_mod.score,
        ds["data_hash"],
        "version-expanding-v1",
        split_hash,
        8,
    )
    cf_result = cross_fit_splits(
        len(y_dev),
        splits,
        lambda _tr, va: FoldOutput(oof_preds[va], np.zeros(0, dtype=np.float64), {"rows": len(va)}),
    )

    unknown_validator = malware_unknown_validator_contract(
        rows=len(y_val), expected_unknown_path=expected_unk_path
    )
    cv_contract = ArtifactContract(
        rules={
            "oof.npy": ArraySchema(dtype="float64", shape=(len(y_dev),), finite="masked"),
            "fold_info.json": JsonSchema(root_type="array"),
            "unknown.npy": unknown_validator,
        },
        allow_extra=False,
    )
    schema_only_contract = ArtifactContract(
        rules={
            "oof.npy": ArraySchema(dtype="float64", shape=(len(y_dev),), finite="masked"),
            "fold_info.json": JsonSchema(root_type="array"),
            "unknown.npy": ArraySchema(dtype="bool", shape=(len(y_val),)),
        },
        allow_extra=False,
    )
    valid_mask = np.zeros(len(y_dev), dtype=np.bool_)
    valid_mask[validated] = True

    def _run_cv_attempt(
        run_id: str,
        *,
        saved_mask: np.ndarray,
        record_invariant: bool = True,
        contract: ArtifactContract | None = cv_contract,
    ) -> Path:
        p = SelectionPlan((run_id,), 0.0005, {"candidates": [run_id]})
        with reserve_cv(store, run_id, source, {}, p) as (res, start):
            assert start.recorder is not None
            if record_invariant:
                start.recorder.run(
                    "unknown_mask_integrity",
                    kind="invariant",
                    boundary="feature_build",
                    check=lambda: {"unknown_count": int(unk_bool.sum())},
                    subject_hashes={"expected_unknown": file_sha256(expected_unk_path)},
                )
            return publish_cv_run(
                store,
                res,
                evaluation,
                Trial("P4", "malware unknown mask", "baseline", "prepared-v1"),
                y_dev,
                splits,
                cf_result,
                0.01,
                lambda out: np.save(out / "unknown.npy", saved_mask),
                save_query=False,
                gate=(source, start, (len(y_dev),)),
                artifact_contract=contract,
                valid_masks={"oof.npy": valid_mask},
            )

    # C1-正常対照: bool unknown mask -> 正式公開 + verify_cv_run 再検証 PASS
    _run_cv_attempt("E00", saved_mask=unk_bool)
    verified_e00 = verify_cv_run(
        store,
        "E00",
        assess,
        artifact_contract=cv_contract,
        valid_masks={"oof.npy": valid_mask},
        require_level="semantic_reverified",
    )
    assert verified_e00.run_id == "E00"

    # C1-異常1: 同じ shape の int64 型 unknown mask -> 純粋な ArraySchema (dtype="bool") だけでも拒否、正式公開されない
    with pytest.raises(ValueError, match="dtype"):
        _run_cv_attempt("E01", saved_mask=int64_mask, contract=schema_only_contract)
    assert all(r.run_id != "E01" for r in store.records())

    # C1-異常2: 行数が異なる unknown mask -> v3 ArraySchema shape で拒否
    with pytest.raises(ValueError, match="形状"):
        _run_cv_attempt("E02", saved_mask=unk_bool[:-1], contract=schema_only_contract)
    assert all(r.run_id != "E02" for r in store.records())

    # C1-異常3: shape/dtype は bool だが対応行が 1 行異なる unknown mask -> ValidatorContract (実 check_saved_unknown) で拒否
    with pytest.raises(ValueError, match="Saved unknown mask differs"):
        _run_cv_attempt("E03", saved_mask=flipped_mask)
    assert all(r.run_id != "E03" for r in store.records())

    # C1-v3追加効果1: 個別スキーマ検証 (artifact_contract) を省略しても v3 公開経路が拒否する
    with pytest.raises(ValueError, match="artifact_contract"):
        _run_cv_attempt("E04", saved_mask=unk_bool, contract=None)
    assert all(r.run_id != "E04" for r in store.records())

    # C1-v3追加効果2: 必須不変条件 (unknown_mask_integrity) の呼び忘れを v3 公開経路が拒否する
    with pytest.raises(ValueError, match="unknown_mask_integrity"):
        _run_cv_attempt("E05", saved_mask=unk_bool, record_invariant=False)
    assert all(r.run_id != "E05" for r in store.records())
    # 同じ呼び忘れを v2 の正式公開経路で実行すると公開され、verify_cv_run が成功する
    _publish_v2_formal_cv(
        tmp_path,
        "c1_v2",
        MALWARE_DIR,
        ("prepare.py", "model.py", "experiment.py"),
        ("src/prepare.py", "src/model.py", "src/experiment.py"),
        {"pilot": "C1"},
        exec_contract,
        evaluation,
        y_dev,
        splits,
        cf_result,
        lambda out: np.save(out / "unknown.npy", unk_bool),
        (len(y_dev),),
        assess,
    )

    # --- ホールドアウト証跡再構築・改ざん・欠落・余剰キー・再監査時契約不一致 ---
    selection = select_runs(store, plan, assess)
    receipt = comp / "selection.json"
    write_selection(receipt, selection)
    selection_sha = file_sha256(receipt)

    expected_holdout = exp_mod.holdout_evidence(
        ds["y_hold"],
        ds["hold_rows"],
        selection_sha,
        ds["hold_preds"],
        ds["hold_unknown"],
        ds["hold_stats"],
    )
    holdout_reconciler = malware_holdout_reconciler_contract(
        selection_sha=selection_sha,
        holdout_y_path=hold_y_path,
        holdout_rows_path=hold_rows_path,
        unknown_all_path=hold_unk_all_path,
        unknown_without_signature_path=hold_unk_nosig_path,
        categorical_stats_path=hold_stats_path,
    )
    export_contract = ArtifactContract(
        rules={
            "holdout_pred.npy": ArraySchema(
                dtype="float64", shape=(len(ds["y_hold"]),), min_value=0.0, max_value=1.0
            ),
            "holdout.json": JsonSchema(
                required_keys=(
                    "rows",
                    "selection",
                    "audit",
                    "audit_without_signature",
                    "categorical",
                ),
            ),
            "submission.csv": TableSchema(
                columns=("MachineIdentifier", "HasDetections"),
                id_column="MachineIdentifier",
                finite_numeric_columns=("HasDetections",),
                numeric_bounds={"HasDetections": (0.0, 1.0)},
            ),
        },
        roles={
            "holdout_pred.npy": "holdout_prediction",
            "holdout.json": "holdout_evidence",
            "submission.csv": "submission",
        },
        allow_extra=False,
    )

    def _run_export(
        export_id: str,
        holdout_payload: Any,
        *,
        pass_reconciler: bool = True,
    ) -> Path:
        def _write(out: Path, _selected: Any) -> None:
            np.save(out / "holdout_pred.npy", ds["hold_preds"])
            (out / "holdout.json").write_text(json.dumps(holdout_payload), encoding="utf-8")
            (out / "submission.csv").write_text(
                "MachineIdentifier,HasDetections\nt0,0.5\n", encoding="utf-8"
            )

        def _check(out: Path, rec: Any) -> None:
            reloaded = np.load(out / "holdout_pred.npy", allow_pickle=False)

            def _unknown_still_matches() -> dict[str, int]:
                if int(unk_bool.sum()) != int(np.load(expected_unk_path).sum()):
                    raise ValueError("export 時の unknown mask が準備済みマスクと一致しません")
                return {"unknown_count": int(unk_bool.sum())}

            rec.run(
                "unknown_mask_integrity",
                kind="invariant",
                boundary="feature_build",
                check=_unknown_still_matches,
                subject_hashes={
                    "data_hash": ds["data_hash"],
                    "expected_unknown": file_sha256(expected_unk_path),
                },
            )
            rec.verify_parity(
                "export_reload",
                boundary="export_reload",
                left_label="saved_holdout_pred",
                left=reloaded,
                right_label="recomputed_holdout_pred",
                right=ds["hold_preds"],
                subject_paths={
                    "holdout_pred": out / "holdout_pred.npy",
                    "submission": out / "submission.csv",
                },
            )

        return publish_export(
            store,
            export_id,
            plan=plan,
            receipt=receipt,
            assess=assess,
            source=source,
            write=_write,
            required_outputs=("holdout_pred.npy", "holdout.json", "submission.csv"),
            validate_outputs=lambda _out: None,
            check_outputs=_check,
            artifact_contract=export_contract,
            reconcilers={"holdout.json": holdout_reconciler} if pass_reconciler else None,
        )

    export_store = RunStore(comp / "outputs" / "exports")

    # C1-export 正常対照 -> 正式公開 + verify_export (semantic_reverified) PASS
    _run_export("F00", expected_holdout)
    verified_f00 = verify_export(
        export_store,
        "F00",
        artifact_contract=export_contract,
        reconcilers={"holdout.json": holdout_reconciler},
        require_level="semantic_reverified",
    )
    assert verified_f00.run_id == "F00"

    # C1-export 異常1: ホールドアウト証跡の部分改変 -> 拒否
    tampered_val = json.loads(json.dumps(expected_holdout))
    tampered_val["audit"]["auc"] = round(float(tampered_val["audit"]["auc"]) + 0.05, 6)
    with pytest.raises(ValueError, match="不一致"):
        _run_export("F01", tampered_val)
    assert all(r.run_id != "F01" for r in export_store.records())

    # C1-export 異常2: ホールドアウト証跡の欠落キー -> 拒否
    missing_key = dict(expected_holdout)
    missing_key.pop("categorical")
    with pytest.raises(ValueError, match=r"必須キー|欠落"):
        _run_export("F02", missing_key)
    assert all(r.run_id != "F02" for r in export_store.records())

    # C1-export 異常3: ホールドアウト証跡の余剰キー -> 拒否
    extra_key = {**expected_holdout, "injected_note": "extra"}
    with pytest.raises(ValueError, match="余剰"):
        _run_export("F03", extra_key)
    assert all(r.run_id != "F03" for r in export_store.records())

    # C1-v3追加効果3: reconcilers を省略した場合も v3 publish_export が拒否する
    with pytest.raises(ValueError, match="reconcilers"):
        _run_export("F04", expected_holdout, pass_reconciler=False)
    assert all(r.run_id != "F04" for r in export_store.records())

    # C1-異常4: 公開時と再監査時の契約不一致 -> verify_export が拒否
    mismatched_reconciler = malware_holdout_reconciler_contract(
        selection_sha="0" * 64,
        holdout_y_path=hold_y_path,
        holdout_rows_path=hold_rows_path,
        unknown_all_path=hold_unk_all_path,
        unknown_without_signature_path=hold_unk_nosig_path,
        categorical_stats_path=hold_stats_path,
    )
    with pytest.raises(ValueError, match="公開時の契約と一致しません"):
        verify_export(
            export_store,
            "F00",
            artifact_contract=export_contract,
            reconcilers={"holdout.json": mismatched_reconciler},
            audit_mode="published_contract",
            require_level="semantic_reverified",
        )

    # --- G308: 実監査集計コード (`experiment.audit`) を用いた AnalysisManifest 再生成と不正 manifest 拒否 ---
    real_audit_result = exp_mod.audit(y_val, p_val, unk_bool)
    oof_path = store.artifact_path("E00", "oof.npy")
    unk_path = store.artifact_path("E00", "unknown.npy")
    oof_sha = file_sha256(oof_path)
    unk_sha = file_sha256(unk_path)

    def _recompute_c1_audit(_manifest: AnalysisManifest) -> dict[str, object]:
        oof_loaded = np.load(oof_path, allow_pickle=False)
        unk_loaded = np.load(unk_path, allow_pickle=False)
        return dict(exp_mod.audit(y_dev[validated], oof_loaded[validated], unk_loaded))

    good_manifest = AnalysisManifest(
        analysis_id="c1_audit_ok",
        competition_id="008-microsoft-malware-prediction",
        input_runs={"E00": {"oof.npy": oof_sha, "unknown.npy": unk_sha}},
        code_files={"src/experiment.py": file_sha256(comp / "src" / "experiment.py")},
        parameters={"validated_rows": len(validated)},
        results=real_audit_result,
    )
    good_bundle = comp / "analysis_ok.json"
    write_analysis_bundle(good_bundle, good_manifest)
    ok_rep = audit_analysis_bundle(
        good_bundle,
        cv_store=store,
        repo_root=comp,
        recompute=_recompute_c1_audit,
        require_level="analysis_reproduced",
    )
    assert ok_rep.level == "analysis_reproduced"
    assert ok_rep.unverified_aspects == ()

    # 誤った集計結果と整合する results_sha256 を持つ manifest:
    # analysis_identity だけでは analysis_reproduced を名乗れず、再生成検証では拒否される
    wrong_results = json.loads(json.dumps(real_audit_result))
    wrong_results["auc"] = 0.999999
    bad_manifest = AnalysisManifest(
        analysis_id="c1_audit_wrong",
        competition_id="008-microsoft-malware-prediction",
        input_runs={"E00": {"oof.npy": oof_sha, "unknown.npy": unk_sha}},
        code_files={"src/experiment.py": file_sha256(comp / "src" / "experiment.py")},
        parameters={"validated_rows": len(validated)},
        results=wrong_results,
    )
    bad_bundle = comp / "analysis_wrong.json"
    write_analysis_bundle(bad_bundle, bad_manifest)
    id_only_rep = audit_analysis_bundle(
        bad_bundle,
        cv_store=store,
        repo_root=comp,
        require_level="analysis_identity",
    )
    assert id_only_rep.level == "analysis_identity"
    assert "results_recomputation" in id_only_rep.unverified_aspects
    with pytest.raises(ValueError, match="不一致"):
        audit_analysis_bundle(
            bad_bundle,
            cv_store=store,
            repo_root=comp,
            recompute=_recompute_c1_audit,
            require_level="analysis_reproduced",
        )


# ===========================================================================
# Pilot C2: #056 LLM - Detect AI Generated Text (G307, G304, G306)
# ===========================================================================

C2_POLICY = """\
version = 3

[v3]
task_family = "nlp"
uses_external_assets = true
uses_pretrained_model = true
uses_derived_cache = true
has_postprocessing = false
has_dual_execution_path = false
uses_holdout = false
external_evaluation = "kaggle_late"
required_invariants = ["corpus_alignment"]
"""


def _build_c2_tables(root: Path) -> dict[str, Path]:
    """実コンペ `#056/src/data.py` の `load_training_table` に通る公式2課題・外部コーパス・テスト表を作る。"""
    import pandas as pd

    root.mkdir(parents=True, exist_ok=True)
    prompts_df = pd.DataFrame(
        {
            "prompt_id": [0, 1],
            "prompt_name": ["Car-free cities", "Does the electoral college work?"],
        }
    )
    prompts_csv = root / "train_prompts.csv"
    prompts_df.to_csv(prompts_csv, index=False)

    rows_official: list[dict[str, object]] = []
    rows_corpus: list[dict[str, object]] = []
    for i in range(24):
        pid = i % 2
        pname = "Car-free cities" if pid == 0 else "Does the electoral college work?"
        gen = (i // 2) % 2
        body = (
            f"Essay sample {i} discussing {pname}. "
            + (
                "Structured synthetic summary with uniform cadence. "
                if gen == 1
                else "Personal thoughts and varied stories! "
            )
            + f"Topic token {i * 3}."
        )
        rows_official.append(
            {"id": f"off_{i:02d}", "prompt_id": pid, "text": body, "generated": gen}
        )
        rows_corpus.append({"text": body, "label": gen, "prompt_name": pname})

    # 追加の外部コーパス行（公式課題のみ）
    for j in range(16):
        pid = j % 2
        pname = "Car-free cities" if pid == 0 else "Does the electoral college work?"
        gen = (j // 2) % 2
        body = (
            f"External corpus essay {j} about {pname}. "
            + (
                "Uniform generated prose pattern. "
                if gen == 1
                else "Informal student perspective? "
            )
            + f"Extra token {j * 5}."
        )
        rows_corpus.append({"text": body, "label": gen, "prompt_name": pname})

    essays_csv = root / "train_essays.csv"
    corpus_csv = root / "daigt-v2-official-prompts.csv"
    test_csv = root / "test_essays.csv"
    pd.DataFrame(rows_official).to_csv(essays_csv, index=False)
    pd.DataFrame(rows_corpus).to_csv(corpus_csv, index=False)
    pd.DataFrame(
        {
            "id": ["t0", "t1", "t2", "t3"],
            "prompt_id": [0, 1, 0, 1],
            "text": [
                "Car-free city essay with human phrasing!",
                "Electoral college structured synthetic prose.",
                "Another human opinion on cars and streets?",
                "Formal overview of electoral systems.",
            ],
        }
    ).to_csv(test_csv, index=False)

    return {
        "essays": essays_csv,
        "prompts": prompts_csv,
        "corpus": corpus_csv,
        "test": test_csv,
    }


def _build_c2_pinned_model_dir(root: Path) -> tuple[Path, PinnedAsset]:
    """軽量な固定モデル資産ディレクトリと `PinnedAsset` を作る（未宣言ファイル隔離検証に使う）。"""
    root.mkdir(parents=True, exist_ok=True)
    files_payload = {
        "config.json": b'{"model_type":"gpt2","n_layer":1}\n',
        "tokenizer.json": b'{"version":"1.0","model":{"type":"WordLevel"}}\n',
        "model.safetensors": b"STUB_PINNED_MODEL_WEIGHTS_BYTES_V1",
    }
    hashes: dict[str, str] = {}
    for name, payload in files_payload.items():
        p = root / name
        p.write_bytes(payload)
        hashes[name] = file_sha256(p)
    asset = PinnedAsset(
        name="distilgpt2_pilot",
        source_url="https://huggingface.co/distilbert/distilgpt2",
        revision="2290a62682d06624634c1f46a6ad5be0f47f38aa",
        files=hashes,
        hash_origin="upstream_pinned",
    )
    return root, asset


def test_pilot_c2_detect_ai_text(tmp_path: Path) -> None:
    """C2 (#056 Detect AI): 区分 A (実修正前コミット 7642f7c~1) / 区分 B (現行 v2) / 区分 C (v3 共通基盤)。"""
    import importlib

    import pandas as pd

    joblib_mod: Any = importlib.import_module("joblib")

    mods = load_competition_modules(DETECT_AI_DIR, ("data", "features", "model"))
    data_mod: Any = mods["data"]
    feat_mod: Any = mods["features"]
    model_mod: Any = mods["model"]

    tables = _build_c2_tables(tmp_path / "c2_data")
    table: pd.DataFrame = data_mod.load_training_table(
        tables["essays"], tables["prompts"], tables["corpus"]
    )
    texts: list[str] = table["text"].astype(str).tolist()
    y = table["generated"].to_numpy(dtype=np.int64)
    prompt_ids = table["prompt_id"].to_numpy(dtype=np.int64)
    table_hash: str = data_mod.table_sha256(table)

    # ------------------------------------------------------------------
    # 区分 A: 実際の修正前コミット 7642f7c~1 の `features.py` を git から取得して検証
    # ------------------------------------------------------------------
    prefix_proc = subprocess.run(
        ["git", "show", "7642f7c~1:competitions/056-llm-detect-ai-generated-text/src/features.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    prefix_path = tmp_path / "prefix_056_features.py"
    prefix_path.write_bytes(prefix_proc.stdout)
    prefix_feat: Any = load_module_from_file("prefix_056_features", prefix_path)

    # 実修正前コードでは load_pinned_model による未宣言ファイル隔離が存在しなかった
    assert not hasattr(prefix_feat, "load_pinned_model")

    # 実修正前 cached_nll(texts, cache, compute): nll.npy を別値へ改ざんしても values_sha256 照合がなく静かに返す
    prefix_cache = tmp_path / "prefix_cache"
    orig_nll = prefix_feat.cached_nll(texts, prefix_cache, deterministic_nll_stub)
    tampered_nll = orig_nll + 9.0
    np.save(prefix_cache / "nll.npy", tampered_nll, allow_pickle=False)
    loaded_tampered = prefix_feat.cached_nll(texts, prefix_cache, deterministic_nll_stub)
    assert np.array_equal(loaded_tampered, tampered_nll)  # 修正前コードは改ざんを検出できない

    # ------------------------------------------------------------------
    # 区分 B: 現行 v2 コード + 個別検証器による拒否確認
    # ------------------------------------------------------------------
    v2_cache = tmp_path / "v2_cache"
    v2_contract = {"schema_version": 2, "model": "stub", "max_length": 256}
    v2_nll, _ = feat_mod.cached_nll(texts, v2_cache, deterministic_nll_stub, v2_contract)
    np.save(v2_cache / "nll.npy", v2_nll + 1.0, allow_pickle=False)
    with pytest.raises(ValueError, match="NLL キャッシュの値が記録と一致しません"):
        feat_mod.cached_nll(texts, v2_cache, deterministic_nll_stub, v2_contract)

    # 公式学習データと外部コーパスのラベル不一致・課題番号不一致 -> 実 load_training_table が拒否
    bad_label_corpus = tmp_path / "bad_label_corpus.csv"
    corp_df = pd.read_csv(tables["corpus"])
    first_label = int(corp_df["label"].to_numpy()[0])
    corp_df.loc[0, "label"] = 1 - first_label
    corp_df.to_csv(bad_label_corpus, index=False)
    with pytest.raises(ValueError, match="generated が食い違う"):
        data_mod.load_training_table(tables["essays"], tables["prompts"], bad_label_corpus)

    bad_prompt_corpus = tmp_path / "bad_prompt_corpus.csv"
    corp_df2 = pd.read_csv(tables["corpus"])
    corp_df2.loc[0, "prompt_name"] = (
        "Does the electoral college work?"
        if corp_df2.loc[0, "prompt_name"] == "Car-free cities"
        else "Car-free cities"
    )
    corp_df2.to_csv(bad_prompt_corpus, index=False)
    with pytest.raises(ValueError, match="prompt_id が食い違う"):
        data_mod.load_training_table(tables["essays"], tables["prompts"], bad_prompt_corpus)

    # ------------------------------------------------------------------
    # 区分 C: 現行実コンペコード + Quality Gate v3 共通基盤
    # ------------------------------------------------------------------
    comp, store = _setup_isolated_v3_comp(
        tmp_path,
        "c2_v3",
        DETECT_AI_DIR,
        ("data.py", "features.py", "model.py"),
        C2_POLICY,
    )
    model_dir, pinned_asset = _build_c2_pinned_model_dir(tmp_path / "c2_model_dir")

    # 未宣言ファイルをモデルディレクトリへ混入させ、stage_pinned_files による隔離を検証する
    rogue_file = model_dir / "pytorch_model.bin"
    rogue_file.write_bytes(b"UNDECLARED_ROGUE_WEIGHTS")
    with pytest.raises(ValueError, match="未宣言ファイル"):
        verify_pinned_asset(model_dir, pinned_asset, allow_extra=False)
    with stage_pinned_files(model_dir, pinned_asset) as staged_dir:
        staged_names = sorted(p.name for p in staged_dir.iterdir())
        assert staged_names == sorted(pinned_asset.files)
        assert "pytorch_model.bin" not in staged_names
    rogue_file.unlink()

    # DerivedAssetStore + DerivedAssetContract (実 features.cached_nll + check_nll_values を包む)
    nll_validator = detect_ai_nll_validator_contract(n_rows=len(texts))
    nll_out_contract = ArtifactContract(
        rules={"nll.npy": nll_validator, "nll.json": JsonSchema()},
        allow_extra=False,
    )
    gen_spec = SourceSpec(
        root=comp,
        files=("src/features.py",),
        settings={"max_length": 256, "batch": 8, "salt": "pilot-v3"},
    )
    derived_contract = DerivedAssetContract(
        name="nll_train_cache",
        schema_version=2,
        input_hashes={"texts": feat_mod.text_list_hash(texts)},
        upstream_assets=(pinned_asset,),
        generator=gen_spec,
        runtime={"python": "3.12", "numpy": np.__version__},
        output_contract=nll_out_contract,
    )
    derived_store = DerivedAssetStore()
    cache_root = comp / "outputs" / "derived_nll"

    call_count = 0

    def _compute_nll_via_real_code(out_dir: Path) -> None:
        nonlocal call_count
        call_count += 1
        # 実 features.cached_nll 経由で nll.npy + nll.json を生成する
        feat_mod.cached_nll(
            texts,
            out_dir,
            deterministic_nll_stub,
            {"schema_version": 2, "salt": "pilot-v3"},
        )

    # 1. 正常なキャッシュ生成
    files_dir_1, receipt_1 = derived_store.get_or_compute(
        cache_root,
        derived_contract,
        upstream_roots={pinned_asset.name: model_dir},
        compute=_compute_nll_via_real_code,
    )
    assert receipt_1["cache_hit"] is False
    assert call_count == 1
    nll_values = np.load(files_dir_1 / "nll.npy", allow_pickle=False)

    # 2. 正常なキャッシュヒットで生成処理が再実行されないこと
    files_dir_2, receipt_2 = derived_store.get_or_compute(
        cache_root,
        derived_contract,
        upstream_roots={pinned_asset.name: model_dir},
        compute=_compute_nll_via_real_code,
    )
    assert receipt_2["cache_hit"] is True
    assert files_dir_2 == files_dir_1
    assert call_count == 1  # 生成コールバック未再実行

    # 3. 生成コード・設定・出力スキーマ変更時の契約不一致
    changed_settings_contract = DerivedAssetContract(
        name="nll_train_cache",
        schema_version=2,
        input_hashes={"texts": feat_mod.text_list_hash(texts)},
        upstream_assets=(pinned_asset,),
        generator=SourceSpec(
            root=comp,
            files=("src/features.py",),
            settings={"max_length": 512, "batch": 8, "salt": "pilot-v3"},
        ),
        runtime={"python": "3.12", "numpy": np.__version__},
        output_contract=nll_out_contract,
    )
    with pytest.raises(ValueError, match="生成契約が一致しません"):
        derived_store.verify_cached(
            cache_root,
            changed_settings_contract,
            upstream_roots={pinned_asset.name: model_dir},
        )

    # 4. 同一生成契約に対する値ファイル改変 -> 拒否
    orig_nll_bytes = (files_dir_1 / "nll.npy").read_bytes()
    np.save(files_dir_1 / "nll.npy", nll_values + 0.25, allow_pickle=False)
    with pytest.raises(ValueError, match="同一生成契約の派生資産ハッシュが不一致"):
        derived_store.get_or_compute(
            cache_root,
            derived_contract,
            upstream_roots={pinned_asset.name: model_dir},
            compute=_compute_nll_via_real_code,
        )
    (files_dir_1 / "nll.npy").write_bytes(orig_nll_bytes)

    # 5. キャッシュヒット時の上位モデル原本 1 バイト改変 -> 拒否
    weights_path = model_dir / "model.safetensors"
    orig_weights = weights_path.read_bytes()
    weights_path.write_bytes(orig_weights[:-1] + b"X")
    with pytest.raises(ValueError, match="ファイルハッシュが一致しません"):
        derived_store.get_or_compute(
            cache_root,
            derived_contract,
            upstream_roots={pinned_asset.name: model_dir},
            compute=_compute_nll_via_real_code,
        )
    weights_path.write_bytes(orig_weights)

    # 6. 生成途中の原本変更による公開拒否
    mid_cache = comp / "outputs" / "derived_mid_tamper"

    def _compute_that_tampers_upstream(out_dir: Path) -> None:
        feat_mod.cached_nll(
            texts,
            out_dir,
            deterministic_nll_stub,
            {"schema_version": 2, "salt": "pilot-v3"},
        )
        weights_path.write_bytes(orig_weights[:-1] + b"Z")

    with pytest.raises(ValueError, match="ファイルハッシュが一致しません"):
        derived_store.get_or_compute(
            mid_cache,
            derived_contract,
            upstream_roots={pinned_asset.name: model_dir},
            compute=_compute_that_tampers_upstream,
        )
    assert not (mid_cache / DerivedAssetStore.CURRENT_MARKER).exists()
    weights_path.write_bytes(orig_weights)

    # 7. CV 正式公開 (実 model.fit_probabilities + model.roc_auc) と v3 追加効果検証
    splits = [
        (np.flatnonzero(prompt_ids == 1), np.flatnonzero(prompt_ids == 0)),
        (np.flatnonzero(prompt_ids == 0), np.flatnonzero(prompt_ids == 1)),
    ]
    split_hash = array_sha256(split_roles(len(y), splits))
    assess = dense_oof(y, splits, model_mod.roc_auc, expected_shape=(len(y),), data_hash=table_hash)
    exec_contract = ExecutionContract(table_hash, {"block": "nll", "pilot": "C2"})
    source = _source_for_isolated_comp(
        comp,
        ("src/data.py", "src/features.py", "src/model.py"),
        {"block": "nll"},
        exec_contract,
    )
    plan = SelectionPlan(("E00",), 0.0005, {"candidates": ["E00"]})
    evaluation = Evaluation(
        "056-llm-detect-ai-generated-text",
        "roc_auc",
        True,
        model_mod.roc_auc,
        table_hash,
        "leave-one-prompt-out-v1",
        split_hash,
        56,
    )
    cv_contract = ArtifactContract(
        rules={
            "oof.npy": ArraySchema(dtype="float64", shape=(len(y),), min_value=0.0, max_value=1.0),
            "fold_info.json": JsonSchema(root_type="array"),
            "nll_cache_receipt.json": JsonSchema(
                required_keys=("name", "contract_sha256", "manifest_sha256", "files")
            ),
        },
        allow_extra=False,
    )

    def _run_c2_cv(
        run_id: str,
        *,
        use_derived_store: bool = True,
        record_derived_check: bool = True,
        record_external_check: bool = True,
        nll_override: np.ndarray | None = None,
    ) -> Path:
        p = SelectionPlan((run_id,), 0.0005, {"candidates": [run_id]})
        with reserve_cv(store, run_id, source, {}, p) as (res, start):
            rec = start.recorder
            assert rec is not None
            verified_asset = verify_pinned_asset(model_dir, pinned_asset, recorder=rec)
            if record_external_check:
                rec.run(
                    "external_assets",
                    kind="asset",
                    boundary="prepare",
                    check=lambda: {"files": len(verified_asset)},
                    subject_hashes={
                        f"{pinned_asset.name}/{k}": v for k, v in verified_asset.items()
                    },
                )
            rec.run(
                "model_load",
                kind="invariant",
                boundary="model_load",
                check=lambda: {"staged_only_declared": True},
                subject_hashes={
                    f"{pinned_asset.name}/model.safetensors": verified_asset["model.safetensors"]
                },
            )
            rec.run(
                "corpus_alignment",
                kind="invariant",
                boundary="prepare",
                check=lambda: {"rows": len(table)},
                subject_hashes={"training_table": table_hash},
            )
            cache_receipt: dict[str, object]
            train_nll = nll_values if nll_override is None else nll_override
            if use_derived_store:
                files_dir, cache_receipt = derived_store.verify_cached(
                    cache_root,
                    derived_contract,
                    upstream_roots={pinned_asset.name: model_dir},
                    recorder=rec,
                )
                verified_nll = np.load(files_dir / "nll.npy", allow_pickle=False)
                train_nll = verified_nll if nll_override is None else nll_override
                if record_derived_check:
                    nll_path = files_dir / "nll.npy"

                    def _bound_nll() -> dict[str, object]:
                        on_disk = np.load(nll_path, allow_pickle=False)
                        if train_nll.shape != on_disk.shape or not np.array_equal(
                            train_nll, on_disk
                        ):
                            raise ValueError("学習に使用した NLL が検証済み派生資産と一致しません")
                        return {
                            "cache_hit": True,
                            "used_nll_sha256": array_sha256(np.asarray(train_nll)),
                        }

                    rec.run(
                        "derived_cache",
                        kind="asset",
                        boundary="feature_build",
                        check=_bound_nll,
                        subject_paths={f"{derived_contract.name}/nll.npy": nll_path},
                        subject_hashes={
                            f"{derived_contract.name}:manifest": str(
                                cache_receipt["manifest_sha256"]
                            )
                        },
                    )
            else:
                cache_receipt = {
                    "name": "bare_cache",
                    "contract_sha256": "0" * 64,
                    "manifest_sha256": "1" * 64,
                    "files": {},
                }
                if record_derived_check:
                    # 原本検証を通さない裸キャッシュのハッシュを渡す -> 未登録資産ハッシュとして v3 が拒否
                    rec.run(
                        "derived_cache",
                        kind="asset",
                        boundary="feature_build",
                        check=lambda: {"cache_hit": True},
                        subject_hashes={"bare_cache": "1" * 64},
                    )
            cf_result = cross_fit_splits(
                len(y),
                splits,
                lambda tr, va: FoldOutput(
                    model_mod.fit_probabilities(
                        train_nll[tr].reshape(-1, 1),
                        y[tr],
                        train_nll[va].reshape(-1, 1),
                    ),
                    np.zeros(0, dtype=np.float64),
                    {"rows": len(va)},
                ),
            )

            def _write_receipt(out: Path) -> None:
                (out / "nll_cache_receipt.json").write_text(
                    json.dumps(cache_receipt), encoding="utf-8"
                )

            return publish_cv_run(
                store,
                res,
                evaluation,
                Trial("P4", "frozen NLL distinguishes generated text", "nll", "official-2prompts"),
                y,
                splits,
                cf_result,
                0.01,
                _write_receipt,
                save_query=False,
                gate=(source, start, (len(y),)),
                artifact_contract=cv_contract,
            )

    # C2-CV 正常対照 -> 検証済み世代の NLL で fit し、キャッシュヒットのまま正式公開する
    calls_before_cv = call_count
    _run_c2_cv("E00")
    assert call_count == calls_before_cv == 1
    assert (
        verify_cv_run(
            store, "E00", assess, artifact_contract=cv_contract, require_level="semantic_reverified"
        ).run_id
        == "E00"
    )

    # C2-v3追加効果1: 派生資産の検査証跡 (derived_cache) を欠落 -> v3 公開経路が拒否
    with pytest.raises(ValueError, match="derived_cache"):
        _run_c2_cv("E01", record_derived_check=False)
    assert all(r.run_id != "E01" for r in store.records())

    # C2-v3追加効果2: 原本検証を行わない裸キャッシュ経路を使用 -> 未登録資産アンカーとして v3 が拒否
    with pytest.raises(ValueError, match="結び付いていません"):
        _run_c2_cv("E02", use_derived_store=False, record_derived_check=True)
    assert all(r.run_id != "E02" for r in store.records())

    # C2-v3追加効果3: 外部資産検査証跡 (external_assets) を欠落 -> v3 公開経路が拒否
    with pytest.raises(ValueError, match="external_assets"):
        _run_c2_cv("E03", record_external_check=False)
    assert all(r.run_id != "E03" for r in store.records())

    # C2-代表追加効果: 正しい派生資産を検証したまま別 NLL で学習する。v3 は拒否し、v2 正式経路は公開する。
    swapped_nll = nll_values + 0.5
    with pytest.raises(ValueError, match="検証済み派生資産"):
        _run_c2_cv("E04", nll_override=swapped_nll)
    assert all(r.run_id != "E04" for r in store.records())
    assert call_count == 1
    swapped_cf = cross_fit_splits(
        len(y),
        splits,
        lambda tr, va: FoldOutput(
            model_mod.fit_probabilities(
                swapped_nll[tr].reshape(-1, 1), y[tr], swapped_nll[va].reshape(-1, 1)
            ),
            np.zeros(0, dtype=np.float64),
            {"rows": len(va)},
        ),
    )
    _publish_v2_formal_cv(
        tmp_path,
        "c2_v2",
        DETECT_AI_DIR,
        ("data.py", "features.py", "model.py"),
        ("src/data.py", "src/features.py", "src/model.py"),
        {"block": "nll"},
        exec_contract,
        evaluation,
        y,
        splits,
        swapped_cf,
        lambda out: (out / "nll_cache_receipt.json").write_text("{}", encoding="utf-8"),
        (len(y),),
        assess,
    )

    # 8. Export: 実 SubmissionModel 保存・再ロード・再推論 parity と提出 CSV 改ざん検出
    selection = select_runs(store, plan, assess)
    receipt = comp / "selection.json"
    write_selection(receipt, selection)

    test_df = pd.read_csv(tables["test"])
    test_texts: list[str] = test_df["text"].astype(str).tolist()
    full_linear = model_mod.fit_linear(nll_values.reshape(-1, 1), y)
    sub_model: Any = model_mod.SubmissionModel("nll", None, full_linear)
    test_nll = deterministic_nll_stub(test_texts, salt="pilot-v3")
    expected_scores = full_linear.predict(test_nll.reshape(-1, 1))
    model_mod.check_probabilities(expected_scores, len(test_df))

    export_contract = ArtifactContract(
        rules={
            "model.joblib": detect_ai_model_validator_contract(block="nll"),
            "submission.csv": detect_ai_submission_validator_contract(
                block="nll", test_csv_path=tables["test"]
            ),
        },
        roles={"model.joblib": "model", "submission.csv": "submission"},
        allow_extra=False,
    )

    def _run_c2_export(
        export_id: str,
        *,
        swap_ids: bool = False,
        tweak_pred: bool = False,
    ) -> Path:
        def _write(out: Path, _selected: Any) -> None:
            with activate_modules(mods):
                joblib_mod.dump(sub_model, out / "model.joblib")
            ids_out = list(test_df["id"].tolist())
            scores_out = expected_scores.copy()
            if swap_ids:
                ids_out[0], ids_out[1] = ids_out[1], ids_out[0]
            if tweak_pred:
                scores_out[0] = min(1.0, float(scores_out[0]) + 0.05)
            pd.DataFrame({"id": ids_out, "generated": scores_out}).to_csv(
                out / "submission.csv", index=False
            )

        def _check(out: Path, rec: Any) -> None:
            verified_asset = verify_pinned_asset(model_dir, pinned_asset, recorder=rec)
            rec.run(
                "external_assets",
                kind="asset",
                boundary="prepare",
                check=lambda: {"files": len(verified_asset)},
                subject_hashes={f"{pinned_asset.name}/{k}": v for k, v in verified_asset.items()},
            )
            rec.run(
                "model_load",
                kind="invariant",
                boundary="model_load",
                check=lambda: {"staged_only_declared": True},
                subject_hashes={
                    f"{pinned_asset.name}/model.safetensors": verified_asset["model.safetensors"]
                },
            )
            rec.run(
                "corpus_alignment",
                kind="invariant",
                boundary="prepare",
                check=lambda: {"rows": len(table)},
                subject_hashes={"training_table": table_hash},
            )
            nll_path = files_dir_1 / "nll.npy"

            def _bound_export_nll() -> dict[str, object]:
                on_disk = np.load(nll_path, allow_pickle=False)
                if nll_values.shape != on_disk.shape or not np.array_equal(nll_values, on_disk):
                    raise ValueError("export に使う NLL が検証済み派生資産と一致しません")
                return {"used_nll_sha256": array_sha256(np.asarray(nll_values))}

            rec.run(
                "derived_cache",
                kind="asset",
                boundary="feature_build",
                check=_bound_export_nll,
                subject_paths={f"{derived_contract.name}/nll.npy": nll_path},
            )
            with activate_modules(mods):
                reloaded_model: Any = joblib_mod.load(out / "model.joblib")
            recomputed = reloaded_model.linear.predict(test_nll.reshape(-1, 1))
            saved_sub = pd.read_csv(out / "submission.csv")
            saved_scores = saved_sub["generated"].to_numpy(dtype=np.float64)
            rec.verify_parity(
                "export_reload",
                boundary="export_reload",
                left_label="submission_csv",
                left=saved_scores,
                right_label="reloaded_model_predict",
                right=recomputed,
                subject_paths={
                    "model": out / "model.joblib",
                    "submission": out / "submission.csv",
                },
            )

        return publish_export(
            store,
            export_id,
            plan=plan,
            receipt=receipt,
            assess=assess,
            source=source,
            write=_write,
            required_outputs=("model.joblib", "submission.csv"),
            validate_outputs=lambda _out: None,
            check_outputs=_check,
            artifact_contract=export_contract,
        )

    export_store = RunStore(comp / "outputs" / "exports")
    _run_c2_export("F00")
    assert (
        verify_export(
            export_store,
            "F00",
            artifact_contract=export_contract,
            require_level="semantic_reverified",
        ).run_id
        == "F00"
    )

    # 提出 CSV の行 ID 入れ替え -> ValidatorContract (ID 順序照合) が拒否
    with pytest.raises(ValueError, match="順序まで一致しません"):
        _run_c2_export("F01", swap_ids=True)
    assert all(r.run_id != "F01" for r in export_store.records())

    # 提出 CSV の予測値改変 -> 保存モデル再ロード・再推論 parity (`export_reload`) が拒否
    with pytest.raises(ValueError, match="パリティ違反"):
        _run_c2_export("F02", tweak_pred=True)
    assert all(r.run_id != "F02" for r in export_store.records())


# ===========================================================================
# Pilot C3: #062 RSNA Pneumonia Detection Challenge (G302, G304, G306, G307)
# ===========================================================================

C3_POLICY = """\
version = 3

[v3]
task_family = "vision"
uses_external_assets = false
uses_pretrained_model = false
uses_derived_cache = false
has_postprocessing = true
has_dual_execution_path = false
uses_holdout = false
external_evaluation = "kaggle_late"
required_invariants = ["checkpoint_resume_parity"]

[v3.not_applicable]
model_load = "軽量 TinyDetector で学習・推論経路を検証（事前学習重みロードは C4 で検証）"
"""


def test_pilot_c3_rsna_pneumonia(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C3 (#062 RSNA): 実 RunStore・実 model.fit/predict/postprocess/validate_checkpoint・実 model_dependencies を検証。"""
    import torch

    mods = load_competition_modules(RSNA_DIR, ("prepare", "model", "experiment"))
    prep_mod: Any = mods["prepare"]
    model_mod: Any = mods["model"]
    exp_mod: Any = mods["experiment"]

    # 軽量合成画像・教師ボックス（CACHE_SIDE に合わせた最小配列。DICOM 全件は使わない）
    n_rows = 8
    rows_meta: list[dict[str, Any]] = [
        {
            "id": f"p{i}",
            "width": 16,
            "height": 16,
            "class": "Lung Opacity" if i % 2 == 0 else "Normal",
            "boxes": [[2.0, 2.0, 10.0, 10.0]] if i % 2 == 0 else [],
        }
        for i in range(n_rows)
    ]
    pixels = np.stack(
        [
            np.full((prep_mod.CACHE_SIDE, prep_mod.CACHE_SIDE), i + 1, dtype=np.uint8)
            for i in range(n_rows)
        ]
    )
    rows_idx = np.arange(n_rows, dtype=np.int64)
    splits = [
        (np.array([0, 1, 2, 3], dtype=np.int64), np.array([4, 5, 6, 7], dtype=np.int64)),
        (np.array([4, 5, 6, 7], dtype=np.int64), np.array([0, 1, 2, 3], dtype=np.int64)),
    ]
    rows_json_path = tmp_path / "c3_rows.json"
    rows_json_path.write_text(json.dumps(rows_meta), encoding="utf-8")
    data_hash = file_sha256(rows_json_path)
    eval_ids_path = tmp_path / "c3_eval_ids.npy"
    np.save(eval_ids_path, rows_idx)
    weight_digest = "a" * 64

    # ------------------------------------------------------------------
    # 区分 A: 過去の修正前コードは単一スカッシュコミット a87eea9 のため取得不可。
    # targeted mutation で「クリッピング・フィルタリングによる NaN/Inf 隠蔽」を再現する。
    # ------------------------------------------------------------------
    nan_boxes = np.array(
        [[float("nan"), 2.0, 10.0, 10.0], [2.0, 2.0, 10.0, 10.0]], dtype=np.float32
    )
    nan_scores = np.array([0.9, 0.8], dtype=np.float32)
    # Mutation A1: isfinite 検査なしで clip + (x2 > x1) フィルタすると NaN 行が静かに消えて正常終了する
    clipped = nan_boxes.copy()
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0, 16)
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0, 16)
    valid_after_clip = (clipped[:, 2:] > clipped[:, :2]).all(axis=1)
    assert valid_after_clip.tolist() == [False, True]
    silently_packed = model_mod.pack(clipped[valid_after_clip], nan_scores[valid_after_clip])
    assert np.isfinite(silently_packed).all()  # 異常な NaN が後処理で隠蔽された

    # ------------------------------------------------------------------
    # 区分 B: 現行 v2 + 個別検証器（実 model.predict / validate_checkpoint）
    # ------------------------------------------------------------------
    class _BadCoordDetector:
        def __init__(self, bad_val: float) -> None:
            self.bad_val = bad_val

        def eval(self) -> None:
            return None

        def __call__(self, images: list[Any]) -> list[dict[str, Any]]:
            return [
                {
                    "boxes": torch.tensor([[self.bad_val, 2.0, 10.0, 10.0]], dtype=torch.float32),
                    "scores": torch.tensor([0.9], dtype=torch.float32),
                }
                for _ in images
            ]

    for bad_coord in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Nonfinite predicted coordinates"):
            model_mod.predict(
                _BadCoordDetector(bad_coord),
                pixels,
                rows_meta,
                np.array([0], dtype=np.int64),
                16,
                torch.device("cpu"),
            )

    # チェックポイント契約不一致 (epoch / size / rows / lr) -> 実 validate_checkpoint が拒否
    base_ckpt_contract = {"rows": array_sha256(rows_idx), "size": 16, "lr": 0.001, "epochs": 2}
    assert (
        model_mod.validate_checkpoint(
            {"epoch": 1, "contract": base_ckpt_contract}, base_ckpt_contract, 2
        )
        == 1
    )
    with pytest.raises(ValueError, match="Invalid checkpoint epoch"):
        model_mod.validate_checkpoint(
            {"epoch": 3, "contract": base_ckpt_contract}, base_ckpt_contract, 2
        )
    for bad_key, bad_val in (("size", 32), ("rows", "0" * 64), ("lr", 0.01)):
        with pytest.raises(ValueError, match="Checkpoint training contract differs"):
            model_mod.validate_checkpoint(
                {"epoch": 1, "contract": {**base_ckpt_contract, bad_key: bad_val}},
                base_ckpt_contract,
                2,
            )

    # 実 model.fit を用いた軽量 TinyDetector の連続学習 vs checkpoint resume 完全一致
    class _TinyDetector(torch.nn.Module):
        def __init__(self, interrupt: bool) -> None:
            super().__init__()
            self.backbone = torch.nn.Identity()
            self.weight = torch.nn.Parameter(torch.tensor(0.5))
            self.calls = 0
            self.interrupt = interrupt

        def forward(self, images: list[Any], _targets: Any = None) -> Any:
            if self.training:
                self.calls += 1
                if self.interrupt and self.calls == 3:
                    raise RuntimeError("simulated interruption")
                return {"loss": (self.weight * torch.rand(()) - images[0].mean()) ** 2}
            box_hi = float(torch.clamp(10.0 + self.weight.detach(), 6.0, 15.0))
            return [
                {
                    "boxes": torch.tensor([[2.0, 2.0, box_hi, box_hi]], dtype=torch.float32),
                    "scores": torch.tensor([0.85], dtype=torch.float32),
                }
                for _ in images
            ]

    def _factory_continuous(*_args: object) -> _TinyDetector:
        return _TinyDetector(False)

    def _factory_interrupt(*_args: object) -> _TinyDetector:
        return _TinyDetector(True)

    monkeypatch.setattr(model_mod, "create_model", _factory_continuous)
    continuous_model = model_mod.fit(
        pixels, rows_meta, rows_idx, 16, None, torch.device("cpu"), epochs=2
    )
    ckpt_path = tmp_path / "c3_resume.pth"
    monkeypatch.setattr(model_mod, "create_model", _factory_interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        model_mod.fit(
            pixels,
            rows_meta,
            rows_idx,
            16,
            None,
            torch.device("cpu"),
            epochs=2,
            checkpoint=ckpt_path,
        )
    monkeypatch.setattr(model_mod, "create_model", _factory_continuous)
    resumed_model = model_mod.fit(
        pixels, rows_meta, rows_idx, 16, None, torch.device("cpu"), epochs=2, checkpoint=ckpt_path
    )
    raw_continuous = model_mod.predict(
        continuous_model, pixels, rows_meta, rows_idx, 16, torch.device("cpu")
    )
    raw_resumed = model_mod.predict(
        resumed_model, pixels, rows_meta, rows_idx, 16, torch.device("cpu")
    )
    assert np.array_equal(raw_continuous, raw_resumed)

    # ------------------------------------------------------------------
    # 区分 C: 実 RunStore + 実 model_dependencies / post_all / audit + v3 共通基盤
    # ------------------------------------------------------------------
    comp, store = _setup_isolated_v3_comp(
        tmp_path,
        "c3_v3",
        RSNA_DIR,
        ("prepare.py", "model.py", "experiment.py"),
        C3_POLICY,
    )

    def _map_score(y_idx: np.ndarray, pred_boxes: np.ndarray) -> float:
        rep = exp_mod.audit(rows_meta, y_idx, pred_boxes)
        val = rep["all"]["map"]
        return 0.0 if val is None else float(val)

    e00_recipe = exp_mod.P4["E00"]
    e01_recipe = exp_mod.P4["E01"]
    e00_exec = ExecutionContract(data_hash, exp_mod.settings(e00_recipe, weight_digest))
    e01_exec = ExecutionContract(data_hash, exp_mod.settings(e01_recipe, weight_digest))
    e00_source = _source_for_isolated_comp(
        comp,
        ("src/prepare.py", "src/model.py", "src/experiment.py"),
        {"recipe": "E00"},
        e00_exec,
    )
    e01_source = _source_for_isolated_comp(
        comp,
        ("src/prepare.py", "src/model.py", "src/experiment.py"),
        {"recipe": "E01"},
        e01_exec,
    )
    plan = SelectionPlan(("E00", "E01", "E02", "E03", "E04"), 0.002, {"recipes": ["E00", "E01"]})
    split_hash = array_sha256(split_roles(n_rows, splits))
    evaluation = Evaluation(
        "062-rsna-pneumonia-detection-challenge",
        "map_iou",
        True,
        _map_score,
        data_hash,
        "patient-group-v1",
        split_hash,
        62,
    )
    assess = dense_oof(
        rows_idx,
        splits,
        _map_score,
        expected_shape=(n_rows, model_mod.MAX_BOXES, 5),
        data_hash=data_hash,
    )

    post_e00 = exp_mod.post_all(raw_continuous, e00_recipe)
    post_e01 = exp_mod.post_all(raw_continuous, e01_recipe)
    cf_e00 = cross_fit_splits(
        n_rows,
        splits,
        lambda _tr, va: FoldOutput(post_e00[va], np.zeros(0, dtype=np.float32), {"rows": len(va)}),
    )
    cf_e01 = cross_fit_splits(
        n_rows,
        splits,
        lambda _tr, va: FoldOutput(post_e01[va], np.zeros(0, dtype=np.float32), {"rows": len(va)}),
    )

    oof_validator = rsna_detection_validator_contract(count=n_rows, dtype="float64")
    raw_validator = rsna_detection_validator_contract(count=n_rows, dtype="float32")
    audit_reconciler = rsna_audit_reconciler_contract(
        pred_name="oof.npy", rows_json_path=tmp_path / "c3_rows.json", eval_ids_path=eval_ids_path
    )
    cv_contract = ArtifactContract(
        rules={
            "oof.npy": oof_validator,
            "raw.npy": raw_validator,
            "fold_info.json": JsonSchema(root_type="array"),
            "audit.json": JsonSchema(required_keys=("all",)),
        },
        allow_extra=False,
    )

    import hashlib
    import io

    raw_buf = io.BytesIO()
    np.save(raw_buf, raw_continuous, allow_pickle=False)
    raw_npy_bytes = raw_buf.getvalue()
    raw_npy_sha = hashlib.sha256(raw_npy_bytes).hexdigest()

    # 親 run E00 を正式公開
    with reserve_cv(store, "E00", e00_source, {}, plan) as (res0, start0):
        rec0 = start0.recorder
        assert rec0 is not None

        def _check_raw_and_post() -> dict[str, object]:
            if not all(model_mod.detections(row) is not None for row in raw_continuous):
                raise ValueError("検査した生予測が不正です")
            posted = exp_mod.post_all(raw_continuous, e00_recipe)
            if not np.array_equal(posted, post_e00):
                raise ValueError("CV に使った後処理結果が検査した生予測と一致しません")
            return {"checked": n_rows}

        rec0.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            check=_check_raw_and_post,
            subject_hashes={"raw.npy": raw_npy_sha},
        )
        rec0.verify_parity(
            "checkpoint_resume_parity",
            boundary="pre_postprocess",
            left_label="continuous_fit",
            left=raw_continuous,
            right_label="resumed_fit",
            right=raw_resumed,
            subject_hashes={"raw.npy": raw_npy_sha},
        )
        e00_audit = exp_mod.audit(rows_meta, rows_idx, post_e00)

        def _write_e00(out: Path) -> None:
            (out / "raw.npy").write_bytes(raw_npy_bytes)
            (out / "audit.json").write_text(json.dumps(e00_audit), encoding="utf-8")

        publish_cv_run(
            store,
            res0,
            evaluation,
            Trial("P4", "512px detector baseline", "baseline", "rsna-pilot"),
            rows_idx,
            splits,
            cf_e00,
            0.02,
            _write_e00,
            save_query=False,
            gate=(e00_source, start0, (n_rows, model_mod.MAX_BOXES, 5)),
            artifact_contract=cv_contract,
            reconcilers={"audit.json": audit_reconciler},
        )

    assert (
        verify_cv_run(
            store,
            "E00",
            assess,
            artifact_contract=cv_contract,
            reconcilers={"audit.json": audit_reconciler},
            require_level="semantic_reverified",
        ).run_id
        == "E00"
    )

    # 実 RunStore + 実 experiment.model_dependencies (モックなし) で正常親依存 E01 を公開・再検証
    e01_inputs = exp_mod.model_dependencies(store, "E01", "E00", data_hash, weight_digest, 2)
    assert e01_inputs == store.input_hashes("E00", "raw.npy")
    with reserve_cv(
        store,
        "E01",
        e01_source,
        e01_inputs,
        plan,
        dependency_contracts={"E00": e00_exec},
    ) as (res1, start1):
        rec1 = start1.recorder
        assert rec1 is not None
        rec1.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            check=lambda: {"checked": n_rows},
            subject_hashes={"raw_parent": e01_inputs["E00/raw.npy"]},
        )
        rec1.verify_parity(
            "checkpoint_resume_parity",
            boundary="pre_postprocess",
            left_label="continuous_fit",
            left=raw_continuous,
            right_label="resumed_fit",
            right=raw_resumed,
            subject_hashes={"raw_parent": e01_inputs["E00/raw.npy"]},
        )
        e01_audit = exp_mod.audit(rows_meta, rows_idx, post_e01)

        def _write_e01(out: Path) -> None:
            np.save(out / "raw.npy", raw_continuous)
            (out / "audit.json").write_text(json.dumps(e01_audit), encoding="utf-8")

        publish_cv_run(
            store,
            res1,
            evaluation,
            Trial(
                "P4",
                "raise score threshold to 0.40",
                "threshold=0.40",
                "rsna-pilot",
                inputs=e01_inputs,
            ),
            rows_idx,
            splits,
            cf_e01,
            0.01,
            _write_e01,
            save_query=False,
            gate=(e01_source, start1, (n_rows, model_mod.MAX_BOXES, 5)),
            artifact_contract=cv_contract,
            reconcilers={"audit.json": audit_reconciler},
        )
    assert (
        verify_cv_run(
            store,
            "E01",
            assess,
            artifact_contract=cv_contract,
            reconcilers={"audit.json": audit_reconciler},
            require_level="semantic_reverified",
        ).run_id
        == "E01"
    )

    # C3-異常1: ファイルハッシュは一致するが ExecutionContract が異なる親 run -> reserve_cv (実 verify_parent_execution) で拒否
    wrong_parent_exec = ExecutionContract(data_hash, exp_mod.settings(e00_recipe, "b" * 64))
    with (
        pytest.raises(ValueError, match="学習契約が現在の契約と一致しません"),
        reserve_cv(
            store,
            "E02",
            e01_source,
            e01_inputs,
            plan,
            dependency_contracts={"E00": wrong_parent_exec},
        ),
    ):
        pass
    assert all(r.run_id != "E02" for r in store.records())

    # C3-v3追加効果1: dependency_contracts を呼び忘れた場合 -> v3 reserve_cv が自動拒否
    with (
        pytest.raises(ValueError, match="dependency_contracts"),
        reserve_cv(store, "E02", e01_source, e01_inputs, plan),
    ):
        pass
    assert all(r.run_id != "E02" for r in store.records())

    # C3-異常2: 生予測座標への NaN 注入 -> pre_postprocess 実検証 (model.detections) が拒否し、
    # 例外を捕捉しても CheckRecorder の永続失敗により公開を拒否
    corrupted_raw = raw_continuous.copy()
    corrupted_raw[0, 0, 0] = np.nan
    with reserve_cv(
        store,
        "E03",
        e01_source,
        e01_inputs,
        plan,
        dependency_contracts={"E00": e00_exec},
    ) as (res3, start3):
        rec3 = start3.recorder
        assert rec3 is not None
        with pytest.raises(ValueError, match="Invalid detection array"):
            rec3.run(
                "pre_postprocess",
                kind="invariant",
                boundary="pre_postprocess",
                check=lambda: {"ok": [model_mod.detections(r).shape[0] for r in corrupted_raw]},
                subject_hashes={"raw": array_sha256(corrupted_raw)},
            )
        # 呼び出し側が例外を握りつぶして公開を試みても v3 が拒否する
        with pytest.raises(ValueError, match="失敗"):
            publish_cv_run(
                store,
                res3,
                evaluation,
                Trial("P4", "corrupted raw", "nan", "rsna-pilot", inputs=e01_inputs),
                rows_idx,
                splits,
                cf_e01,
                0.01,
                _write_e01,
                save_query=False,
                gate=(e01_source, start3, (n_rows, model_mod.MAX_BOXES, 5)),
                artifact_contract=cv_contract,
                reconcilers={"audit.json": audit_reconciler},
            )
    assert all(r.run_id != "E03" for r in store.records())

    # C3-v3追加効果2: pre_postprocess 検査を記録し忘れた場合 -> v3 publish_cv_run が自動拒否
    with (
        pytest.raises(ValueError, match="pre_postprocess"),
        reserve_cv(
            store,
            "E04",
            e01_source,
            e01_inputs,
            plan,
            dependency_contracts={"E00": e00_exec},
        ) as (res4, start4),
    ):
        rec4 = start4.recorder
        assert rec4 is not None
        rec4.verify_parity(
            "checkpoint_resume_parity",
            boundary="pre_postprocess",
            left_label="continuous_fit",
            left=raw_continuous,
            right_label="resumed_fit",
            right=raw_resumed,
            subject_hashes={"raw_parent": e01_inputs["E00/raw.npy"]},
        )
        publish_cv_run(
            store,
            res4,
            evaluation,
            Trial("P4", "forgot pre_postprocess", "omit", "rsna-pilot", inputs=e01_inputs),
            rows_idx,
            splits,
            cf_e01,
            0.01,
            _write_e01,
            save_query=False,
            gate=(e01_source, start4, (n_rows, model_mod.MAX_BOXES, 5)),
            artifact_contract=cv_contract,
            reconcilers={"audit.json": audit_reconciler},
        )
    assert all(r.run_id != "E04" for r in store.records())
    # 同じ pre_postprocess の呼び忘れを v2 正式経路で実行すると公開される
    _publish_v2_formal_cv(
        tmp_path,
        "c3_v2",
        RSNA_DIR,
        ("prepare.py", "model.py", "experiment.py"),
        ("src/prepare.py", "src/model.py", "src/experiment.py"),
        {"recipe": "E00"},
        e00_exec,
        evaluation,
        rows_idx,
        splits,
        cf_e00,
        lambda out: np.save(out / "raw.npy", raw_continuous),
        (n_rows, model_mod.MAX_BOXES, 5),
        assess,
    )

    # 検査した生予測と異なる後処理結果を CV に使うと、同じ pre_postprocess 検査が拒否する
    foreign_post = np.array(post_e00, copy=True)
    foreign_post.flat[0] = float(foreign_post.flat[0]) + 7.0
    cf_foreign = cross_fit_splits(
        n_rows,
        splits,
        lambda _tr, va: FoldOutput(
            foreign_post[va], np.zeros(0, dtype=np.float32), {"rows": len(va)}
        ),
    )
    foreign_plan = SelectionPlan(("E05",), 0.002, {"recipes": ["E05"]})
    with (
        pytest.raises(ValueError, match="後処理結果"),
        reserve_cv(store, "E05", e00_source, {}, foreign_plan) as (res5, start5),
    ):
        rec5 = start5.recorder
        assert rec5 is not None

        def _check_foreign() -> dict[str, object]:
            posted = exp_mod.post_all(raw_continuous, e00_recipe)
            if not np.array_equal(posted, foreign_post):
                raise ValueError("CV に使った後処理結果が検査した生予測と一致しません")
            return {"checked": n_rows}

        rec5.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            check=_check_foreign,
            subject_hashes={"raw.npy": raw_npy_sha},
        )
        publish_cv_run(
            store,
            res5,
            evaluation,
            Trial("P4", "foreign post", "mismatch", "rsna-pilot"),
            rows_idx,
            splits,
            cf_foreign,
            0.01,
            lambda out: np.save(out / "raw.npy", raw_continuous),
            save_query=False,
            gate=(e00_source, start5, (n_rows, model_mod.MAX_BOXES, 5)),
            artifact_contract=cv_contract,
            reconcilers={"audit.json": audit_reconciler},
        )
    assert all(r.run_id != "E05" for r in store.records())


# ===========================================================================
# Pilot C4: #057 Kaggle - LLM Science Exam (G304, G305, G307, G302)
# ===========================================================================

C4_POLICY = """\
version = 3

[v3]
task_family = "nlp"
uses_external_assets = true
uses_pretrained_model = true
uses_derived_cache = false
has_postprocessing = false
has_dual_execution_path = false
uses_holdout = false
external_evaluation = "kaggle_late"
required_invariants = ["cyclic_inverse_mapping"]
"""


def _build_c4_model_fixture(model_dir: Path) -> tuple[PinnedAsset, dict[str, int]]:
    """実 `science.tokenizer` / `science.prompt_ids` / `science.verify_frozen_weights` が通る軽量モデル資産を作る。"""
    import importlib

    import torch

    st_torch: Any = importlib.import_module("safetensors.torch")
    tf_mod: Any = importlib.import_module("transformers")
    tok_mod: Any = importlib.import_module("tokenizers")
    models_mod: Any = importlib.import_module("tokenizers.models")
    pretok_mod: Any = importlib.import_module("tokenizers.pre_tokenizers")

    model_dir.mkdir(parents=True, exist_ok=True)
    vocab_tokens = [
        "<pad>",
        "<eos>",
        "<unk>",
        "A",
        "B",
        "C",
        "D",
        "E",
        ":",
        "\n",
        "Choose",
        "the",
        "correct",
        "answer",
        "from",
        "Question",
        "Answer",
        "Context",
        "photon",
        "mitosis",
        "gravity",
        "entropy",
        "wrong1",
        "wrong2",
        "wrong3",
        "wrong4",
        "light",
        "cell",
        "mass",
        "heat",
        "science",
    ]
    vocab = {tok: i for i, tok in enumerate(vocab_tokens)}
    backend = tok_mod.Tokenizer(models_mod.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pretok_mod.BertPreTokenizer()
    fast_tok: Any = tf_mod.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    fast_tok.save_pretrained(str(model_dir))
    if not (model_dir / "special_tokens_map.json").is_file():
        (model_dir / "special_tokens_map.json").write_text(
            json.dumps({"eos_token": "<eos>", "pad_token": "<pad>", "unk_token": "<unk>"}),
            encoding="utf-8",
        )
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "t5",
                "vocab_size": len(vocab),
                "d_model": 8,
                "tie_word_embeddings": False,
                "decoder_start_token_id": vocab["<pad>"],
            }
        ),
        encoding="utf-8",
    )

    gen = torch.Generator().manual_seed(57)
    shared_w = torch.randn((len(vocab), 8), generator=gen, dtype=torch.float32)
    head_w = torch.randn((len(vocab), 8), generator=gen, dtype=torch.float32)
    st_torch.save_file(
        {"shared.weight": shared_w, "lm_head.weight": head_w},
        str(model_dir / "model.safetensors"),
    )

    declared = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "model.safetensors",
    )
    hashes = {name: file_sha256(model_dir / name) for name in declared}
    asset = PinnedAsset(
        name="flan_t5_pilot",
        source_url="https://huggingface.co/google/flan-t5-large",
        revision="1b3fc5a41feda76106352ffa24e8daced1d7c944",
        files=hashes,
        hash_origin="upstream_pinned",
    )
    return asset, vocab


def _build_content_sensitive_seq2seq(model_dir: Path, vocab: dict[str, int]) -> Any:
    """実 `verify_frozen_weights` と同じ重み共有契約を持ち、選択肢内容依存の logits を返す軽量 Seq2Seq。"""
    import importlib
    from types import SimpleNamespace

    import torch

    st_mod: Any = importlib.import_module("safetensors")
    with st_mod.safe_open(model_dir / "model.safetensors", framework="pt") as handle:
        shared_w: torch.Tensor = handle.get_tensor("shared.weight").clone()
        head_w: torch.Tensor = handle.get_tensor("lm_head.weight").clone()

    letter_ids = [vocab[ch] for ch in "ABCDE"]
    keyword_ids = {vocab["photon"], vocab["mitosis"], vocab["gravity"], vocab["entropy"]}
    answer_tok = vocab["Answer"]
    context_tok = vocab["Context"]

    class _Block(torch.nn.Module):
        def __init__(self, emb: torch.nn.Embedding) -> None:
            super().__init__()
            self.embed_tokens = emb

    class _ContentSeq2Seq(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                tie_word_embeddings=False,
                decoder_start_token_id=vocab["<pad>"],
            )
            self.shared = torch.nn.Embedding(len(vocab), 8)
            with torch.no_grad():
                self.shared.weight.copy_(shared_w)
            self.encoder = _Block(self.shared)
            self.decoder = _Block(self.shared)
            self.lm_head = torch.nn.Linear(8, len(vocab), bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(head_w)

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.shared

        def set_input_embeddings(self, new_emb: torch.nn.Embedding) -> None:
            self.shared = new_emb
            self.encoder.embed_tokens = new_emb
            self.decoder.embed_tokens = new_emb

        def get_output_embeddings(self) -> torch.nn.Linear:
            return self.lm_head

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            decoder_input_ids: torch.Tensor | None = None,
        ) -> Any:
            del attention_mask, decoder_input_ids
            batch_size = input_ids.shape[0]
            logits = torch.zeros(
                (batch_size, 1, len(vocab)), dtype=torch.float32, device=input_ids.device
            )
            pos_bias = [0.40, 0.20, 0.0, -0.20, -0.40]
            ids_np = input_ids.detach().cpu().numpy()
            for b in range(batch_size):
                seq: list[int] = [int(x) for x in ids_np[b]]
                slot_pos: list[int] = []
                for idx, tid in enumerate(seq):
                    if tid in letter_ids and idx + 1 < len(seq) and seq[idx + 1] == vocab[":"]:
                        slot_pos.append(idx)
                end_pos = len(seq)
                for idx, tid in enumerate(seq):
                    if tid in (answer_tok, context_tok) and slot_pos and idx > slot_pos[-1]:
                        end_pos = idx
                        break
                for k, start_i in enumerate(slot_pos[:5]):
                    stop_i = slot_pos[k + 1] if k + 1 < len(slot_pos) else end_pos
                    span = seq[start_i + 2 : stop_i]
                    has_keyword = any(tok in keyword_ids for tok in span)
                    content_score = 5.0 if has_keyword else 0.1 * float(sum(span) % 7)
                    logits[b, 0, letter_ids[k]] = content_score + pos_bias[k]
            return SimpleNamespace(logits=logits)

    return _ContentSeq2Seq()


def _verify_cyclic_inverse_mapping(
    reader: Any,
    rows: list[Any],
    index: dict[str, Any],
    sci_mod: Any,
) -> dict[str, object]:
    """選択肢内容依存モデルで cycles=1 と cycles=5 を比較し、逆写像が正解位置へ正しく戻ることを検証する。"""
    scores_1, _ = reader.infer(rows, index, sci_mod.Recipe(hits=0, options=False, cycles=1))
    scores_5, _ = reader.infer(rows, index, sci_mod.Recipe(hits=0, options=False, cycles=5))
    y = np.array([q.answer for q in rows], dtype=np.int64)
    map1 = sci_mod.score(y, scores_1)
    map5 = sci_mod.score(y, scores_5)
    top1 = np.argmax(scores_5, axis=1)
    if not np.array_equal(top1, y):
        raise ValueError(
            f"循環逆写像の予測順位が正解と一致しません: {top1.tolist()} vs {y.tolist()}"
        )
    return {"map1": map1, "map5": map5}


def _mutated_reader_infer(
    reader: Any,
    rows: list[Any],
    index: dict[str, Any],
    sci_mod: Any,
    *,
    mode: str,
) -> np.ndarray:
    """逆写像の向き反転 (`reversed`) または逆写像省略 (`omitted`) の targeted mutation。"""
    import torch

    recipe = sci_mod.Recipe(hits=0, options=False, cycles=5)
    predictions = np.zeros((len(rows), 5), dtype=np.float64)
    evidence = sci_mod.retrieve(index, rows, recipe)
    for i, row in enumerate(rows):
        context = [index["chunks"][hit]["tokens"] for hit in evidence[i]]
        for shift in range(recipe.cycles):
            ids, order = sci_mod.prompt_ids(reader.tok, row, context, shift)
            encoded = reader.tok.pad({"input_ids": [ids]}, return_tensors="pt")
            decoder = torch.full((1, 1), reader.start, dtype=torch.long)
            out = reader.model(**encoded, decoder_input_ids=decoder)
            row_scores = out.logits[0, 0, reader.codes].float().cpu().numpy()
            if mode == "reversed":
                wrong_order = [(j - shift) % 5 for j in range(5)]
                predictions[i, wrong_order] += row_scores
            elif mode == "omitted":
                predictions[i] += row_scores
            else:
                predictions[i, order] += row_scores
    predictions /= recipe.cycles
    return predictions


def test_pilot_c4_llm_science_exam(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C4 (#057 LLM Science Exam): 固定モデル資産・重み共有・r2 ロード異常・循環逆写像・対照 run 契約を検証。"""
    import csv

    import torch

    mods = load_competition_modules(SCIENCE_DIR, ("prepare", "science", "experiment"))
    sci_mod: Any = mods["science"]
    exp_mod: Any = mods["experiment"]

    model_dir = tmp_path / "c4_model"
    pinned_asset, vocab = _build_c4_model_fixture(model_dir)

    # 選択肢内容に明確な差異があり、正解位置が全スロット (0..4) に分散した問題群を作る
    q_specs = [
        ("q0", "light science", ("photon", "wrong1", "wrong2", "wrong3", "wrong4"), "A"),
        ("q1", "cell science", ("wrong1", "mitosis", "wrong2", "wrong3", "wrong4"), "B"),
        ("q2", "mass science", ("wrong1", "wrong2", "gravity", "wrong3", "wrong4"), "C"),
        ("q3", "heat science", ("wrong1", "wrong2", "wrong3", "entropy", "wrong4"), "D"),
        ("q4", "light science", ("wrong1", "wrong2", "wrong3", "wrong4", "photon"), "E"),
        ("q5", "cell science", ("mitosis", "wrong1", "wrong2", "wrong3", "wrong4"), "A"),
    ]
    data_dir = tmp_path / "c4_data"
    data_dir.mkdir()
    holdout_csv = data_dir / "holdout.csv"
    test_csv = data_dir / "test.csv"
    with holdout_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "prompt", "A", "B", "C", "D", "E", "answer"])
        for qid, prompt, opts, ans in q_specs:
            w.writerow([qid, prompt, *opts, ans])
    with test_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "prompt", "A", "B", "C", "D", "E"])
        for qid, prompt, opts, _ in q_specs[:2]:
            w.writerow([qid, prompt, *opts])

    questions_list = sci_mod.questions(holdout_csv, labelled=True)
    y = np.array([q.answer for q in questions_list], dtype=np.int64)
    chunks = [
        {"text": "photon light science", "tokens": [vocab["photon"], vocab["light"]]},
        {"text": "mitosis cell science", "tokens": [vocab["mitosis"], vocab["cell"]]},
        {"text": "gravity mass science", "tokens": [vocab["gravity"], vocab["mass"]]},
        {"text": "entropy heat science", "tokens": [vocab["entropy"], vocab["heat"]]},
    ]
    index = sci_mod.build_index(chunks)
    index_json = data_dir / "index.json"
    index_json.write_text(json.dumps(index), encoding="utf-8")

    # 実 science.Reader がローカル軽量 Seq2Seq モデルを読み、実 verify_frozen_weights と実 Reader.infer を通す
    content_model = _build_content_sensitive_seq2seq(model_dir, vocab)
    ok_loading = {
        "missing_keys": ["encoder.embed_tokens.weight", "decoder.embed_tokens.weight"],
        "unexpected_keys": [],
        "mismatched_keys": [],
        "error_msgs": [],
    }

    def _fake_from_pretrained(*_args: object, **_kwargs: object) -> tuple[Any, dict[str, Any]]:
        return content_model, ok_loading

    monkeypatch.setattr(sci_mod.AutoModelForSeq2SeqLM, "from_pretrained", _fake_from_pretrained)
    reader = sci_mod.Reader(model_dir)

    # ------------------------------------------------------------------
    # 区分 A (targeted mutation: 単一コミット e675359 のため修正前コミット取得不可)
    # 1. r2 ロード不具合 (入力埋め込み共有切断) が検証なしでは静かに通る
    # 2. 選択肢循環の逆写像反転・省略が選択肢内容依存モデルで誤予測を生む
    # ------------------------------------------------------------------
    reversed_preds = _mutated_reader_infer(reader, questions_list, index, sci_mod, mode="reversed")
    omitted_preds = _mutated_reader_infer(reader, questions_list, index, sci_mod, mode="omitted")
    real_preds_5, _ = reader.infer(
        questions_list, index, sci_mod.Recipe(hits=0, options=False, cycles=5)
    )
    assert sci_mod.score(y, real_preds_5) == 1.0
    # 逆写像の向き反転・逆写像省略は選択肢内容依存 logits に対して明確にスコアが低下・誤判定になる
    assert sci_mod.score(y, reversed_preds) < 1.0
    assert sci_mod.score(y, omitted_preds) < 1.0
    assert not np.array_equal(np.argmax(reversed_preds, axis=1), y)
    assert not np.array_equal(np.argmax(omitted_preds, axis=1), y)

    # ------------------------------------------------------------------
    # 区分 B: 現行 v2 + 個別検証器 (実 verify_frozen_weights / matching_model_hashes)
    # ------------------------------------------------------------------
    # 入力埋め込み共有を切断する targeted mutation -> 実 verify_frozen_weights が拒否
    severed_model = _build_content_sensitive_seq2seq(model_dir, vocab)
    copied_emb = torch.nn.Embedding(len(vocab), 8)
    with torch.no_grad():
        copied_emb.weight.copy_(severed_model.shared.weight)
    severed_model.encoder.embed_tokens = copied_emb
    with pytest.raises(ValueError, match="Encoder embedding is not shared"):
        sci_mod.verify_frozen_weights(severed_model, model_dir, ok_loading)

    # 過去の r2 ロード不具合 (decoder 層の missing_keys 漏れ / tie_word_embeddings=True) -> 実 verify_frozen_weights が拒否
    r2_loading = {
        "missing_keys": ["decoder.block.0.layer.0.SelfAttention.q.weight"],
        "unexpected_keys": [],
        "mismatched_keys": [],
        "error_msgs": [],
    }
    with pytest.raises(ValueError, match="Missing or mismatched frozen FLAN-T5 weights"):
        sci_mod.verify_frozen_weights(content_model, model_dir, r2_loading)

    tied_model = _build_content_sensitive_seq2seq(model_dir, vocab)
    tied_model.config.tie_word_embeddings = True
    with pytest.raises(ValueError, match="Unexpected output weight tying"):
        sci_mod.verify_frozen_weights(tied_model, model_dir, ok_loading)

    # ------------------------------------------------------------------
    # 区分 C: 実 RunStore + 実 Reader / verify_frozen_weights / verify_comparison_baseline + v3 共通基盤
    # ------------------------------------------------------------------
    comp, store = _setup_isolated_v3_comp(
        tmp_path,
        "c4_v3",
        SCIENCE_DIR,
        ("prepare.py", "science.py", "experiment.py"),
        C4_POLICY,
    )

    # 1. tokenizer.json の 1 バイト改変 -> PinnedAsset が拒否
    tok_json_path = model_dir / "tokenizer.json"
    orig_tok_bytes = tok_json_path.read_bytes()
    tok_json_path.write_bytes(orig_tok_bytes + b" ")
    with pytest.raises(ValueError, match="ファイルハッシュが一致しません"):
        verify_pinned_asset(model_dir, pinned_asset)
    tok_json_path.write_bytes(orig_tok_bytes)

    # 2. 実 RunStore での E00 (ベースライン) -> E01 (hits=1 検索比較) 公開と契約検証
    data_hash = file_sha256(index_json)
    splits = [
        (np.array([0, 1, 2], dtype=np.int64), np.array([3, 4, 5], dtype=np.int64)),
        (np.array([3, 4, 5], dtype=np.int64), np.array([0, 1, 2], dtype=np.int64)),
    ]
    split_hash = array_sha256(split_roles(len(y), splits))
    assess = dense_oof(y, splits, sci_mod.score, expected_shape=(len(y), 5), data_hash=data_hash)
    evaluation = Evaluation(
        "057-kaggle-llm-science-exam",
        "map3",
        True,
        sci_mod.score,
        data_hash,
        "group-2fold-v1",
        split_hash,
        57,
    )
    e00_exec = ExecutionContract(data_hash, {"hits": 0, "options": False, "cycles": 5})
    e01_exec = ExecutionContract(data_hash, {"hits": 1, "options": False, "cycles": 5})
    e00_source = _source_for_isolated_comp(
        comp,
        ("src/prepare.py", "src/science.py", "src/experiment.py"),
        {"recipe": "E00"},
        e00_exec,
    )
    e01_source = _source_for_isolated_comp(
        comp,
        ("src/prepare.py", "src/science.py", "src/experiment.py"),
        {"recipe": "E01"},
        e01_exec,
    )
    plan = SelectionPlan(("E00", "E01", "E02", "E03", "E04"), 0.002, {"recipes": ["E00", "E01"]})

    e00_preds, _ = reader.infer(
        questions_list, index, sci_mod.Recipe(hits=0, options=False, cycles=5)
    )
    e01_preds, _ = reader.infer(
        questions_list, index, sci_mod.Recipe(hits=1, options=False, cycles=5)
    )
    cf_e00 = cross_fit_splits(
        len(y),
        splits,
        lambda _tr, va: FoldOutput(e00_preds[va], np.zeros((0, 5)), {"rows": len(va)}),
    )
    cf_e01 = cross_fit_splits(
        len(y),
        splits,
        lambda _tr, va: FoldOutput(e01_preds[va], np.zeros((0, 5)), {"rows": len(va)}),
    )

    ret_reconciler_0 = science_retrieval_reconciler_contract(
        hits=0,
        options=False,
        cycles=5,
        index_json_path=index_json,
        holdout_csv_path=holdout_csv,
        test_csv_path=test_csv,
    )
    ret_reconciler_1 = science_retrieval_reconciler_contract(
        hits=1,
        options=False,
        cycles=5,
        index_json_path=index_json,
        holdout_csv_path=holdout_csv,
        test_csv_path=test_csv,
    )
    cv_contract = ArtifactContract(
        rules={
            "oof.npy": ArraySchema(dtype="float64", shape=(len(y), 5)),
            "fold_info.json": JsonSchema(root_type="array"),
            "retrieval.json": JsonSchema(required_keys=("holdout", "test")),
        },
        allow_extra=False,
    )

    def _run_c4_cv(
        run_id: str,
        src: SourceSpec,
        cf: Any,
        reconciler: Any,
        recipe_hits: int,
        *,
        inputs: dict[str, str] | None = None,
        dep_contracts: dict[str, ExecutionContract] | None = None,
        record_model_load: bool = True,
        record_cyclic: bool = True,
        preds_override: np.ndarray | None = None,
    ) -> Path:
        with reserve_cv(
            store, run_id, src, inputs or {}, plan, dependency_contracts=dep_contracts
        ) as (res, start):
            rec = start.recorder
            assert rec is not None
            verified_files = verify_pinned_asset(model_dir, pinned_asset, recorder=rec)
            live_preds, _retrieved = reader.infer(
                questions_list, index, sci_mod.Recipe(hits=recipe_hits, options=False, cycles=5)
            )
            used_preds = live_preds if preds_override is None else preds_override
            rec.run(
                "external_assets",
                kind="asset",
                boundary="model_load",
                check=lambda: {"verified": len(verified_files)},
                subject_hashes={f"{pinned_asset.name}/{k}": v for k, v in verified_files.items()},
            )
            if record_model_load:

                def _check_loaded_model() -> dict[str, object]:
                    sci_mod.verify_frozen_weights(reader.model, model_dir, ok_loading)
                    if used_preds.shape != live_preds.shape or not np.array_equal(
                        used_preds, live_preds
                    ):
                        raise ValueError("CV 予測が検証済みモデルの推論結果と一致しません")
                    return {"weights_verified": True}

                rec.run(
                    "model_load",
                    kind="invariant",
                    boundary="model_load",
                    check=_check_loaded_model,
                    subject_hashes={
                        f"{pinned_asset.name}/model.safetensors": verified_files[
                            "model.safetensors"
                        ]
                    },
                )
            if record_cyclic:
                rec.run(
                    "cyclic_inverse_mapping",
                    kind="invariant",
                    boundary="pre_postprocess",
                    check=lambda: _verify_cyclic_inverse_mapping(
                        reader, questions_list, index, sci_mod
                    ),
                    subject_hashes={"data_hash": data_hash},
                )
            test_rows = sci_mod.questions(test_csv, labelled=False)
            rec_recipe = sci_mod.Recipe(hits=recipe_hits, options=False, cycles=5)
            retrieval_doc = {
                "holdout": sci_mod.retrieve(index, questions_list, rec_recipe),
                "test": sci_mod.retrieve(index, test_rows, rec_recipe),
            }

            def _write_ret(out: Path) -> None:
                (out / "retrieval.json").write_text(json.dumps(retrieval_doc), encoding="utf-8")

            used_cf = cross_fit_splits(
                len(y),
                splits,
                lambda _tr, va: FoldOutput(used_preds[va], np.zeros((0, 5)), {"rows": len(va)}),
            )
            return publish_cv_run(
                store,
                res,
                evaluation,
                Trial(
                    "P4",
                    f"hits={recipe_hits}",
                    f"hits={recipe_hits}",
                    "science-pilot",
                    inputs=inputs or {},
                ),
                y,
                splits,
                used_cf,
                0.02,
                _write_ret,
                save_query=False,
                gate=(src, start, (len(y), 5)),
                artifact_contract=cv_contract,
                reconcilers={"retrieval.json": reconciler},
            )

    # C4-正常対照: E00 -> E01 (対照 run 契約一致) 公開・再検証 PASS
    _run_c4_cv("E00", e00_source, cf_e00, ret_reconciler_0, 0)
    assert (
        verify_cv_run(
            store,
            "E00",
            assess,
            artifact_contract=cv_contract,
            reconcilers={"retrieval.json": ret_reconciler_0},
            require_level="semantic_reverified",
        ).run_id
        == "E00"
    )

    exp_mod.verify_comparison_baseline(store, "p4", "E01", "E00", e00_exec)
    e01_inputs = store.input_hashes("E00", "oof.npy")
    _run_c4_cv(
        "E01",
        e01_source,
        cf_e01,
        ret_reconciler_1,
        1,
        inputs=e01_inputs,
        dep_contracts={"E00": e00_exec},
    )
    assert (
        verify_cv_run(
            store,
            "E01",
            assess,
            artifact_contract=cv_contract,
            reconcilers={"retrieval.json": ret_reconciler_1},
            require_level="semantic_reverified",
        ).run_id
        == "E01"
    )

    # C4-異常1: 実 RunStore での対照 run 契約不一致 -> 実 verify_comparison_baseline と reserve_cv の両方が拒否
    wrong_baseline_exec = ExecutionContract(data_hash, {"hits": 0, "options": True, "cycles": 5})
    with pytest.raises(ValueError, match="学習契約が現在の契約と一致しません"):
        exp_mod.verify_comparison_baseline(store, "p4", "E02", "E00", wrong_baseline_exec)
    with (
        pytest.raises(ValueError, match="学習契約が現在の契約と一致しません"),
        reserve_cv(
            store,
            "E02",
            e01_source,
            e01_inputs,
            plan,
            dependency_contracts={"E00": wrong_baseline_exec},
        ),
    ):
        pass
    assert all(r.run_id != "E02" for r in store.records())

    # C4-v3追加効果1: モデルロード不変条件 (model_load) の実行証跡を欠落 -> v3 公開経路が拒否
    with pytest.raises(ValueError, match="model_load"):
        _run_c4_cv("E02", e00_source, cf_e00, ret_reconciler_0, 0, record_model_load=False)
    assert all(r.run_id != "E02" for r in store.records())

    # C4-v3追加効果2: 循環逆写像不変条件 (cyclic_inverse_mapping) の実行証跡を欠落 -> v3 公開経路が拒否
    with pytest.raises(ValueError, match="cyclic_inverse_mapping"):
        _run_c4_cv("E03", e00_source, cf_e00, ret_reconciler_0, 0, record_cyclic=False)
    assert all(r.run_id != "E03" for r in store.records())
    # model_load を省いた同じ CV は v2 正式経路では公開される
    _publish_v2_formal_cv(
        tmp_path,
        "c4_v2",
        SCIENCE_DIR,
        ("prepare.py", "science.py", "experiment.py"),
        ("src/prepare.py", "src/science.py", "src/experiment.py"),
        {"recipe": "E00"},
        e00_exec,
        evaluation,
        y,
        splits,
        cf_e00,
        lambda out: (out / "retrieval.json").write_text(
            json.dumps({"holdout": [], "test": []}), encoding="utf-8"
        ),
        (len(y), 5),
        assess,
    )
    swapped_preds = np.array(e00_preds, copy=True)
    swapped_preds[:, 0] += 1.0
    with pytest.raises(ValueError, match="推論結果"):
        _run_c4_cv("E04", e00_source, cf_e00, ret_reconciler_0, 0, preds_override=swapped_preds)
    assert all(r.run_id != "E04" for r in store.records())


# ===========================================================================
# Pilot C5: #017 Riiid Answer Correctness Prediction (G304, G306, G301, 外部評価不能)
# ===========================================================================

C5_POLICY = """\
version = 3

[v3]
task_family = "tabular"
uses_external_assets = false
uses_pretrained_model = false
uses_derived_cache = false
has_postprocessing = false
has_dual_execution_path = true
uses_holdout = true
external_evaluation = "unavailable"
external_evaluation_reason = "Kaggle Late Submission が無効化されているため隔離ホールドアウトを主評価とする"
required_invariants = ["serving_state_contract"]
"""


def _build_c5_events() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """リングバッファ境界 (19, 20, 21)・同一コンテナ複数質問・講義混在を含む時系列イベント列を作る。"""
    n_questions = 30
    parts = np.array([(i % 7) + 1 for i in range(n_questions)], dtype=np.int8)
    tags = np.array([i % 5 for i in range(n_questions)], dtype=np.int8)

    rows: list[list[float]] = []
    users: list[int] = []
    containers: list[int] = []
    labels: list[int] = []
    row_id = 0

    # User 100: 22 個の単一質問コンテナ（リングバッファ容量 20 の直前 19・一致 20・直後 21 を通過）
    # 最初の正解ラベルを 0 に、1..20 を 1 にして、21 件目で最古の 0 が押し出され recent_accuracy が 1.0 になることを検証可能にする
    for c in range(22):
        lbl = 0 if c == 0 else 1
        rows.append([float(row_id), float(c * 1000), float(c % 10), 0.0, 2000.0, 1.0])
        users.append(100)
        containers.append(c)
        labels.append(lbl)
        row_id += 1

    # User 100: コンテナ 22 に 2 問同居（コンテナ内リーク禁止を検証）
    for sub in range(2):
        rows.append([float(row_id), float(22_000), float(10 + sub), 0.0, 1500.0, 1.0])
        users.append(100)
        containers.append(22)
        labels.append(sub)
        row_id += 1

    # User 200: 質問 -> 講義 -> 質問 の混在コンテナ列
    u200_specs = [
        (0, 0, 5, 0, 1),
        (1, 500, 1, 1, -1),  # lecture
        (2, 1200, 6, 0, 0),
        (3, 2500, 7, 0, 1),
    ]
    for cont, ts, cid, ctype, lbl in u200_specs:
        rows.append([float(row_id), float(ts), float(cid), float(ctype), 1000.0, 0.0])
        users.append(200)
        containers.append(cont)
        labels.append(lbl)
        row_id += 1

    return (
        np.array(rows, dtype=np.float64),
        np.array(users, dtype=np.int64),
        np.array(containers, dtype=np.int64),
        np.array(labels, dtype=np.int8),
        parts,
        tags,
    )


def _run_online_replay_batches(
    replay_mod: Any,
    events: np.ndarray,
    users: np.ndarray,
    containers: np.ndarray,
    labels: np.ndarray,
    parts: np.ndarray,
    tags: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """実 `replay.Replay.step` でコンテナ単位バッチを逐次処理してオンライン特徴量を独立生成する。"""
    rp: Any = replay_mod.Replay(parts, tags)
    # (user, container) の連続塊を 1 バッチずつ逐次投入する
    batches: list[slice] = []
    start = 0
    while start < len(events):
        end = start + 1
        while (
            end < len(events)
            and users[end] == users[start]
            and containers[end] == containers[start]
        ):
            end += 1
        batches.append(slice(start, end))
        start = end

    prev_payload = "[]"
    out_ids: list[np.ndarray] = []
    out_feats: list[np.ndarray] = []
    for sl in batches:
        ids_b, feats_b = rp.step(events[sl], users[sl], containers[sl], prev_payload)
        out_ids.append(ids_b)
        out_feats.append(feats_b)
        prev_payload = str([int(v) for v in labels[sl]])
    return np.concatenate(out_ids), np.vstack(out_feats)


def test_pilot_c5_riiid_prediction(tmp_path: Path) -> None:
    """C5 (#017 Riiid): 実 Replay / offline / Predictor / audit と外部評価不能ホールドアウト契約を検証。"""
    import importlib

    import pandas as pd

    lgb_mod: Any = importlib.import_module("lightgbm")

    mods = load_competition_modules(RIIID_DIR, ("prepare", "replay", "serving", "experiment"))
    replay_mod: Any = mods["replay"]
    serving_mod: Any = mods["serving"]
    exp_mod: Any = mods["experiment"]

    events, users, containers, labels, parts, tags = _build_c5_events()

    # 1. 実 offline と実 Replay.step の独立特徴生成 + リングバッファ境界 (19, 20, 21) + コンテナ内非リーク検証
    offline_all, initial_states, initial_rings = replay_mod.offline(
        events, users, containers, labels, parts, tags
    )
    q_mask = events[:, 3] == 0
    offline_q = offline_all[q_mask]
    online_ids, online_q = _run_online_replay_batches(
        replay_mod, events, users, containers, labels, parts, tags
    )
    assert np.array_equal(online_ids, events[q_mask, 0].astype(np.int64))
    assert np.array_equal(np.isnan(offline_q), np.isnan(online_q))
    np.testing.assert_allclose(offline_q, online_q, rtol=0.0, atol=0.0, equal_nan=True)

    # リングバッファ境界検証 (User 100 の index 19: answered=19, index 20: answered=20, index 21: answered=21)
    idx_recent_acc = replay_mod.COLUMNS.index("recent_accuracy")
    idx_recent_ans = replay_mod.COLUMNS.index("recent_answered")
    idx_answered = replay_mod.COLUMNS.index("answered")
    assert offline_q[19, idx_answered] == 19.0
    assert offline_q[19, idx_recent_ans] == 19.0
    assert np.isclose(offline_q[19, idx_recent_acc], 18.0 / 19.0, atol=1e-6)
    assert offline_q[20, idx_answered] == 20.0
    assert offline_q[20, idx_recent_ans] == 20.0
    assert np.isclose(offline_q[20, idx_recent_acc], 19.0 / 20.0, atol=1e-6)
    # 21 件目: 容量 20 を超えて最古の 0 が上書きされたため recent_answered==20 かつ recent_accuracy==1.0
    assert offline_q[21, idx_answered] == 21.0
    assert offline_q[21, idx_recent_ans] == 20.0
    assert np.isclose(offline_q[21, idx_recent_acc], 1.0, atol=1e-6)

    # 同一コンテナ (container 22, rows 22 & 23) の 2 問は同じ pre-container 履歴を見る（コンテナ内リークなし）
    assert offline_q[22, idx_answered] == offline_q[23, idx_answered] == 22.0

    # ------------------------------------------------------------------
    # 区分 A (targeted mutation: 単一コミット a07a74a のため修正前コミット取得不可)
    # Mutation A1: コンテナ内で 1 行目のラベルを即座に開示すると 2 行目の answered が +1 リークする
    # ------------------------------------------------------------------
    leaked_offline_q = offline_q.copy()
    leaked_offline_q[23, idx_answered] = 23.0  # コンテナ内リークを模擬
    assert not np.array_equal(
        np.nan_to_num(leaked_offline_q, nan=-999.0),
        np.nan_to_num(online_q, nan=-999.0),
    )

    # ------------------------------------------------------------------
    # 区分 B: 現行 v2 + 個別検証器 (実 Replay / parse_labels / Predictor)
    # ------------------------------------------------------------------
    # B1: ユーザー単位の時刻逆行 (正のタイムスタンプで前回より巻き戻す) -> 実 Replay.step が拒否
    rp_ts: Any = replay_mod.Replay(parts, tags)
    rp_ts.step(events[0:1], users[0:1], containers[0:1], "[]")
    rp_ts.step(events[1:2], users[1:2], containers[1:2], json.dumps([int(labels[0])]))
    regressed = events[2:3].copy()
    regressed[0, 1] = events[1, 1] - 500.0
    with pytest.raises(ValueError, match="User timestamps are not monotonic"):
        rp_ts.step(regressed, users[2:3], containers[2:3], json.dumps([int(labels[1])]))

    # B2: 不正な part / question_id / 保存状態 -> 実 Replay が拒否
    bad_parts = parts.copy()
    bad_parts[0] = 9
    with pytest.raises(ValueError, match="Invalid question metadata"):
        replay_mod.Replay(bad_parts, tags)

    rp_q: Any = replay_mod.Replay(parts, tags)
    bad_qid_event = events[0:1].copy()
    bad_qid_event[0, 2] = float(len(parts) + 5)
    with pytest.raises(ValueError, match="Unknown input content"):
        rp_q.step(bad_qid_event, users[0:1], containers[0:1], "[]")

    rp_state: Any = replay_mod.Replay(parts, tags)
    bad_state = initial_states.copy()
    bad_state[0, 5] = bad_state[0, 4] + 10  # correct > answered
    with pytest.raises(ValueError, match="Invalid saved replay state"):
        rp_state.restore(bad_state, initial_rings, np.array([22, 3], dtype=np.uint16))

    # B3: ラベル開示順序の破壊 (件数不一致・講義ラベル不正) -> 実 Replay.step / parse_labels が拒否
    rp_lbl: Any = replay_mod.Replay(parts, tags)
    rp_lbl.step(events[0:1], users[0:1], containers[0:1], "[]")
    with pytest.raises(ValueError, match="Previous batch label count differs"):
        rp_lbl.step(events[1:2], users[1:2], containers[1:2], "[0, 1]")
    with pytest.raises(ValueError, match="Invalid previous batch label"):
        rp_lbl.step(events[1:2], users[1:2], containers[1:2], "[-1]")

    # B4: 状態保存・復元時の項目欠落 -> 実 serving.Predictor が拒否
    missing_state_dir = tmp_path / "c5_missing_state"
    missing_state_dir.mkdir()
    cols = list(replay_mod.COLUMNS)
    (missing_state_dir / "columns.json").write_text(json.dumps(cols), encoding="utf-8")
    np.savez(missing_state_dir / "questions.npz", parts=parts, tags=tags)
    # container_0 を意図的に欠落させる
    np.savez(
        missing_state_dir / "initial.npz",
        state_0=initial_states,
        rings_0=initial_rings,
    )
    y_q = labels[q_mask].astype(np.int64)
    lgb_ds: Any = lgb_mod.Dataset(online_q, label=y_q, feature_name=cols)
    booster: Any = lgb_mod.train(
        {"objective": "binary", "verbosity": -1, "min_data_in_leaf": 2, "seed": 17},
        lgb_ds,
        num_boost_round=5,
    )
    with pytest.raises(KeyError, match=r"container_0|state_-1"):
        serving_mod.Predictor(missing_state_dir, booster)

    # ------------------------------------------------------------------
    # 区分 C: 実コンペコード + Quality Gate v3 共通基盤 + external_evaluation="unavailable"
    # ------------------------------------------------------------------
    # C5-異常0: external_evaluation="unavailable" で uses_holdout=false はポリシー解析時点で拒否
    with pytest.raises(ValueError, match="uses_holdout"):
        parse_gate_policy_bytes(
            C5_POLICY.replace("uses_holdout = true", "uses_holdout = false").encode("utf-8")
        )

    comp, store = _setup_isolated_v3_comp(
        tmp_path,
        "c5_v3",
        RIIID_DIR,
        ("prepare.py", "replay.py", "serving.py", "experiment.py"),
        C5_POLICY,
        extra_rel_files=("notebooks/predict.py",),
    )

    # C5-異常1: 推論経路 (src/serving.py) を SourceSpec.files から漏らすと静的ローカル import 監査が拒否
    data_hash = array_sha256(online_q)
    exec_contract = ExecutionContract(data_hash, {"columns": cols, "rounds": 5})
    incomplete_source = _source_for_isolated_comp(
        comp,
        ("src/prepare.py", "src/replay.py", "src/experiment.py"),
        {"pilot": "C5"},
        exec_contract,
    )
    with pytest.raises(ValueError, match="serving"):
        incomplete_source.snapshot()

    # Notebook 入口 (notebooks/predict.py) も SourceSpec に封印し、改変すれば指紋が変わることを確認
    full_source = _source_for_isolated_comp(
        comp,
        (
            "src/prepare.py",
            "src/replay.py",
            "src/serving.py",
            "src/experiment.py",
            "notebooks/predict.py",
        ),
        {"pilot": "C5"},
        exec_contract,
    )
    snap_before = full_source.snapshot()
    nb_path = comp / "notebooks" / "predict.py"
    orig_nb = nb_path.read_bytes()
    nb_path.write_bytes(orig_nb + b"\n# tampered entrypoint\n")
    assert full_source.snapshot() != snap_before
    nb_path.write_bytes(orig_nb)

    # CV 分割（全質問行を 2 fold）
    n_q = len(y_q)
    splits = [
        (np.arange(0, n_q // 2, dtype=np.int64), np.arange(n_q // 2, n_q, dtype=np.int64)),
        (np.arange(n_q // 2, n_q, dtype=np.int64), np.arange(0, n_q // 2, dtype=np.int64)),
    ]
    # 両クラスを含むよう fold 0 学習にクラス 0/1 が入ることを保証（index 0 が 0、他が 1、index 22/23/25 に 0/1）
    split_hash = array_sha256(split_roles(n_q, splits))
    oof_preds = np.asarray(booster.predict(online_q), dtype=np.float64)
    assess = dense_oof(y_q, splits, exp_mod.score, expected_shape=(n_q,), data_hash=data_hash)
    evaluation = Evaluation(
        "017-riiid-test-answer-prediction",
        "roc_auc",
        True,
        exp_mod.score,
        data_hash,
        "user-2fold-v1",
        split_hash,
        17,
    )
    cf_result = cross_fit_splits(
        n_q, splits, lambda _tr, va: FoldOutput(oof_preds[va], np.zeros(0), {"rows": len(va)})
    )
    plan = SelectionPlan(("E00",), 0.0005, {"candidates": ["E00"]})

    state_validator = riiid_state_validator_contract(roles=[0], n_questions=len(parts))
    cv_contract = ArtifactContract(
        rules={
            "oof.npy": ArraySchema(dtype="float64", shape=(n_q,), min_value=0.0, max_value=1.0),
            "fold_info.json": JsonSchema(root_type="array"),
            "initial.npz": state_validator,
        },
        allow_extra=False,
    )

    def _run_c5_cv(
        run_id: str,
        *,
        left_feats: np.ndarray = offline_q,
        record_parity: bool = True,
        record_state_inv: bool = True,
        drop_container_key: bool = False,
        feature_override: np.ndarray | None = None,
    ) -> Path:
        p = SelectionPlan((run_id,), 0.0005, {"candidates": [run_id]})
        train_feats = online_q if feature_override is None else feature_override
        with reserve_cv(store, run_id, full_source, {}, p) as (res, start):
            rec = start.recorder
            assert rec is not None
            if record_parity:
                rec.verify_parity(
                    "execution_path_parity",
                    boundary="feature_build",
                    left_label="offline_numba",
                    left=left_feats,
                    right_label="online_replay_step",
                    right=online_q,
                    subject_hashes={"data_hash": data_hash},
                    equal_nan=True,
                )
            if record_state_inv:

                def _check_state_and_features() -> dict[str, object]:
                    if not np.array_equal(
                        np.nan_to_num(train_feats, nan=-9.0),
                        np.nan_to_num(online_q, nan=-9.0),
                    ):
                        raise ValueError("CV に使った特徴が online 経路と一致しません")
                    return {"users": len(initial_states), "ring_cap": 20}

                rec.run(
                    "serving_state_contract",
                    kind="invariant",
                    boundary="feature_build",
                    check=_check_state_and_features,
                    subject_hashes={"data_hash": data_hash},
                )
            scored = np.asarray(booster.predict(train_feats), dtype=np.float64)
            scored_cf = cross_fit_splits(
                n_q,
                splits,
                lambda _tr, va: FoldOutput(scored[va], np.zeros(0), {"rows": len(va)}),
            )

            def _write_state(out: Path) -> None:
                if drop_container_key:
                    np.savez(out / "initial.npz", state_0=initial_states, rings_0=initial_rings)
                else:
                    np.savez(
                        out / "initial.npz",
                        state_0=initial_states,
                        rings_0=initial_rings,
                        container_0=np.array([22, 3], dtype=np.uint16),
                    )

            return publish_cv_run(
                store,
                res,
                evaluation,
                Trial("P4", "offline/online replay parity", "full_replay", "riiid-pilot"),
                y_q,
                splits,
                scored_cf,
                0.02,
                _write_state,
                save_query=False,
                gate=(full_source, start, (n_q,)),
                artifact_contract=cv_contract,
            )

    # C5-CV 正常対照 -> 正式公開 + verify_cv_run PASS
    _run_c5_cv("E00")
    assert (
        verify_cv_run(
            store, "E00", assess, artifact_contract=cv_contract, require_level="semantic_reverified"
        ).run_id
        == "E00"
    )

    # C5-異常2: コンテナ内ラベルリーク (leaked_offline_q vs online_q) -> execution_path_parity が拒否
    with pytest.raises(ValueError, match="パリティ違反"):
        _run_c5_cv("E01", left_feats=leaked_offline_q)
    assert all(r.run_id != "E01" for r in store.records())

    # C5-異常3: 保存状態の項目欠落 (container_0 欠落) -> ValidatorContract (実 Replay.restore) が拒否
    with pytest.raises(ValueError, match="container_0"):
        _run_c5_cv("E02", drop_container_key=True)
    assert all(r.run_id != "E02" for r in store.records())

    # C5-v3追加効果1: execution_path_parity 未実行 -> v3 publish_cv_run が拒否
    with pytest.raises(ValueError, match="execution_path_parity"):
        _run_c5_cv("E03", record_parity=False)
    assert all(r.run_id != "E03" for r in store.records())
    # 同じパリティ未実行は v2 正式経路では公開される
    _publish_v2_formal_cv(
        tmp_path,
        "c5_v2",
        RIIID_DIR,
        ("prepare.py", "replay.py", "serving.py", "experiment.py"),
        (
            "src/prepare.py",
            "src/replay.py",
            "src/serving.py",
            "src/experiment.py",
            "notebooks/predict.py",
        ),
        {"pilot": "C5"},
        exec_contract,
        evaluation,
        y_q,
        splits,
        cf_result,
        lambda out: np.savez(
            out / "initial.npz",
            state_0=initial_states,
            rings_0=initial_rings,
            container_0=np.array([22, 3], dtype=np.uint16),
        ),
        (n_q,),
        assess,
        extra_rel_files=("notebooks/predict.py",),
    )
    with pytest.raises(ValueError, match="online 経路"):
        _run_c5_cv("E05", feature_override=leaked_offline_q)
    assert all(r.run_id != "E05" for r in store.records())

    # C5-v3追加効果2: 状態契約 (serving_state_contract) 欠落 -> v3 publish_cv_run が拒否
    with pytest.raises(ValueError, match="serving_state_contract"):
        _run_c5_cv("E04", record_state_inv=False)
    assert all(r.run_id != "E04" for r in store.records())

    # --- Export: external_evaluation="unavailable" での隔離ホールドアウト必須化・再構築照合・serving.Predictor 再生 ---
    selection = select_runs(store, plan, assess)
    receipt = comp / "selection.json"
    write_selection(receipt, selection)
    selection_sha = file_sha256(receipt)

    ref_dir = tmp_path / "c5_holdout_refs"
    ref_dir.mkdir()
    hold_y_path = ref_dir / "holdout_y.npy"
    hold_counts_path = ref_dir / "holdout_counts.npy"
    hold_ids_path = ref_dir / "holdout_row_ids.npy"
    hold_counts = np.nan_to_num(online_q[:, idx_answered], nan=0.0).astype(np.int64)
    np.save(hold_y_path, y_q)
    np.save(hold_counts_path, hold_counts)
    np.save(hold_ids_path, online_ids)

    hold_reconciler = riiid_holdout_reconciler_contract(
        selection_sha=selection_sha,
        holdout_y_path=hold_y_path,
        holdout_counts_path=hold_counts_path,
        holdout_row_ids_path=hold_ids_path,
    )
    expected_holdout: dict[str, object] = {
        "rows_sha256": array_sha256(online_ids),
        "selection_sha256": selection_sha,
        "holdout_auc": float(exp_mod.score(y_q, oof_preds)),
        "audit": exp_mod.audit(y_q, oof_preds, hold_counts),
    }

    # 実 serving.Predictor 用の 4-role initial.npz (空 role は 0 行配列で保存)
    empty_s = np.empty((0, 22), dtype=np.int64)
    empty_r = np.empty((0, 20), dtype=np.int8)
    empty_c = np.empty((0,), dtype=np.uint16)

    export_contract_ok = ArtifactContract(
        rules={
            "columns.json": JsonSchema(root_type="array"),
            "questions.npz": NpzSchema(
                members={
                    "parts": ArraySchema(dtype="int8", shape=(len(parts),)),
                    "tags": ArraySchema(dtype="int8", shape=(len(tags),)),
                }
            ),
            "initial.npz": riiid_state_validator_contract(
                roles=[-1, 0, 1, 2], n_questions=len(parts)
            ),
            "holdout_pred.npy": ArraySchema(
                dtype="float64", shape=(n_q,), min_value=0.0, max_value=1.0
            ),
            "holdout.json": JsonSchema(
                required_keys=("rows_sha256", "selection_sha256", "holdout_auc", "audit")
            ),
        },
        roles={
            "holdout_pred.npy": "holdout_prediction",
            "holdout.json": "holdout_evidence",
        },
        allow_extra=False,
    )
    export_contract_no_holdout = ArtifactContract(
        rules={
            "columns.json": JsonSchema(root_type="array"),
            "questions.npz": NpzSchema(
                members={
                    "parts": ArraySchema(dtype="int8", shape=(len(parts),)),
                    "tags": ArraySchema(dtype="int8", shape=(len(tags),)),
                }
            ),
            "initial.npz": riiid_state_validator_contract(
                roles=[-1, 0, 1, 2], n_questions=len(parts)
            ),
        },
        allow_extra=False,
    )

    # 次のコンテナ batch を実 serving.Predictor で再ロード推論して parity 検証に使う
    next_batch_df = pd.DataFrame(
        {
            "row_id": [1000],
            "timestamp": [25_000],
            "user_id": [100],
            "content_id": [3],
            "content_type_id": [0],
            "task_container_id": [23],
            "prior_question_elapsed_time": [1200.0],
            "prior_question_had_explanation": [1.0],
            "prior_group_answers_correct": ["[]"],
        }
    )

    savez_fn: Any = np.savez

    def _run_c5_export(
        export_id: str,
        *,
        holdout_doc: dict[str, object] = expected_holdout,
        omit_holdout: bool = False,
    ) -> Path:
        def _write(out: Path, _selected: Any) -> None:
            (out / "columns.json").write_text(json.dumps(cols), encoding="utf-8")
            np.savez(out / "questions.npz", parts=parts, tags=tags)
            savez_fn(
                out / "initial.npz",
                **{
                    "state_-1": empty_s,
                    "rings_-1": empty_r,
                    "container_-1": empty_c,
                    "state_0": initial_states,
                    "rings_0": initial_rings,
                    "container_0": np.array([22, 3], dtype=np.uint16),
                    "state_1": empty_s,
                    "rings_1": empty_r,
                    "container_1": empty_c,
                    "state_2": empty_s,
                    "rings_2": empty_r,
                    "container_2": empty_c,
                },
            )
            if not omit_holdout:
                np.save(out / "holdout_pred.npy", oof_preds)
                (out / "holdout.json").write_text(json.dumps(holdout_doc), encoding="utf-8")

        def _check(out: Path, rec: Any) -> None:
            rec.verify_parity(
                "execution_path_parity",
                boundary="feature_build",
                left_label="offline_numba",
                left=offline_q,
                right_label="online_replay_step",
                right=online_q,
                subject_hashes={"data_hash": data_hash},
                equal_nan=True,
            )

            def _check_serving_state() -> dict[str, int]:
                if not (out / "initial.npz").is_file():
                    raise ValueError("export に serving 状態がありません")
                return {"users": len(initial_states), "ring_cap": 20}

            rec.run(
                "serving_state_contract",
                kind="invariant",
                boundary="feature_build",
                check=_check_serving_state,
                subject_hashes={"data_hash": data_hash},
            )
            # 実 serving.Predictor で保存状態から再ロード推論し、一貫性を確認
            pred_a = serving_mod.Predictor(out, booster).predict(
                next_batch_df, np.array([1000], dtype=np.int64)
            )
            pred_b = serving_mod.Predictor(out, booster).predict(
                next_batch_df, np.array([1000], dtype=np.int64)
            )
            if not omit_holdout:
                reloaded_hold = np.load(out / "holdout_pred.npy", allow_pickle=False)
                rec.verify_parity(
                    "export_reload",
                    boundary="export_reload",
                    left_label="saved_holdout_and_serving",
                    left=np.concatenate([reloaded_hold, pred_a["answered_correctly"].to_numpy()]),
                    right_label="recomputed_holdout_and_serving",
                    right=np.concatenate([oof_preds, pred_b["answered_correctly"].to_numpy()]),
                    subject_paths={"holdout_pred": out / "holdout_pred.npy"},
                )

        req_out = (
            ("columns.json", "questions.npz", "initial.npz")
            if omit_holdout
            else (
                "columns.json",
                "questions.npz",
                "initial.npz",
                "holdout_pred.npy",
                "holdout.json",
            )
        )
        return publish_export(
            store,
            export_id,
            plan=plan,
            receipt=receipt,
            assess=assess,
            source=full_source,
            write=_write,
            required_outputs=req_out,
            validate_outputs=lambda _out: None,
            check_outputs=_check,
            artifact_contract=export_contract_no_holdout if omit_holdout else export_contract_ok,
            reconcilers=None if omit_holdout else {"holdout.json": hold_reconciler},
        )

    export_store = RunStore(comp / "outputs" / "exports")

    # C5-export 正常対照 -> 正式公開 + verify_export (semantic_reverified) PASS
    _run_c5_export("F00")
    assert (
        verify_export(
            export_store,
            "F00",
            artifact_contract=export_contract_ok,
            reconcilers={"holdout.json": hold_reconciler},
            require_level="semantic_reverified",
        ).run_id
        == "F00"
    )

    # C5-export 異常: ホールドアウト証跡改ざん -> 拒否
    tampered_hold = json.loads(json.dumps(expected_holdout))
    tampered_hold["holdout_auc"] = 0.999999
    with pytest.raises(ValueError, match="不一致"):
        _run_c5_export("F01", holdout_doc=tampered_hold)
    assert all(r.run_id != "F01" for r in export_store.records())

    # C5-v3追加効果3: external_evaluation="unavailable" でホールドアウト成果物を欠落 -> v3 publish_export が拒否
    with pytest.raises(ValueError, match=r"ホールドアウト|holdout"):
        _run_c5_export("F02", omit_holdout=True)
    assert all(r.run_id != "F02" for r in export_store.records())


def test_b3_callable_contract_cross_process_determinism(tmp_path: Path) -> None:
    """§6 検証: 正式契約 (ValidatorContract / ReconcilerContract) が別プロセス・別ディレクトリでも決定的な指紋になる。"""
    import os

    dir_a = tmp_path / "proc_a"
    dir_b = tmp_path / "proc_b"
    dir_a.mkdir()
    dir_b.mkdir()
    unk_a = dir_a / "expected_unknown.npy"
    unk_b = dir_b / "expected_unknown.npy"
    mask = np.array([True, False, True, False], dtype=np.bool_)
    np.save(unk_a, mask)
    np.save(unk_b, mask)

    local_contract = malware_unknown_validator_contract(rows=4, expected_unknown_path=unk_a)
    local_digest = canonical_sha256(local_contract.snapshot())

    script = (
        "from pathlib import Path\n"
        "from kumite.contracts import canonical_sha256\n"
        "from pilot_adapters_v3 import malware_unknown_validator_contract\n"
        f"c = malware_unknown_validator_contract(rows=4, expected_unknown_path=Path({str(unk_b)!r}))\n"
        "print(canonical_sha256(c.snapshot()))\n"
    )
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    parts_pp = [str(REPO_ROOT / "tests"), str(REPO_ROOT / "src")]
    if existing_pp:
        parts_pp.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts_pp)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=dir_b,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    remote_digest = proc.stdout.strip()
    assert remote_digest == local_digest
