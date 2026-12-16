"""#097 Stanford Ribonanza RNA Folding の正常対照・異常対照・本番入口 E2E テスト。"""

from __future__ import annotations

import json
import shutil
import uuid
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn as nn
from analyze import verify_length_ood_diagnostics
from artifacts import EXPORT_SUMMARY, OOF_EVAL, SUBMISSION_CSV, validate_submission_zip
from cache import (
    TEST_CACHE,
    TRAIN_CACHE,
    load_or_build_cache,
    validate_test_cache_npz,
    validate_train_cache_npz,
)
from experiment import (
    RECIPES,
    create_attempt_selection_plan,
    make_assessor,
    run_cv_experiment,
    run_length_ood_diagnostic,
    run_selection,
    verify_run,
)
from export import (
    export_baseline_submission,
    run_export,
    verify_published_export,
    write_submission_zip_streaming,
)
from final_selection import (
    FINAL_SELECTION_FILE,
    FinalAdoptionRule,
    decide_final_adoption,
    resolve_final_selection,
    verify_final_selection,
    write_final_selection,
)
from folds import (
    check_sequence_group_disjoint,
    compute_sequence_clusters,
    compute_split_hash,
    make_cluster_splits,
    make_length_ood_split,
)
from inputs import REPO, ROOT, audit_input
from metric import (
    check_raw_predictions_pre_postprocess,
    clipped_mae,
    compute_eval_mask,
    group_paired_bootstrap_diff,
)
from models import (
    TrainConfig,
    build_model,
    predict_padded_tokens,
    train_single_fold,
    verify_target_weighting_train_only,
)


def _setup_isolated_workdir(tmp_path: Path) -> tuple[Path, Path, Path]:
    """出力・データ・キャッシュだけを tmp_path に隔離し、ソースと共通基盤は本物の REPO/ROOT を検証する。"""
    work_root = tmp_path / "comp097"
    data_dir = work_root / "data"
    cache_dir = work_root / "outputs" / "derived_cache" / "seq_v2"
    work_root.mkdir(parents=True)
    shutil.copy2(ROOT / "quality-gates.toml", work_root / "quality-gates.toml")
    (work_root / "selection-p3.toml").write_text(
        'candidates = ["E00-p3"]\ntolerance = 0.0\n', encoding="utf-8"
    )
    return work_root, data_dir, cache_dir


def _make_synthetic_dataset(
    data_dir: Path,
    *,
    n_sequences: int = 24,
    max_len: int = 32,
    n_test: int = 9,
    seed: int = 7,
) -> None:
    """重複計測・SN=0/1 混在・長さ外挿 test (3 バケット) を含む合成 CSV を生成する。"""
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGU"))
    data_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    react_cols = [f"reactivity_{i:04d}" for i in range(1, max_len + 1)]
    for i in range(n_sequences):
        sid = f"seq_{i:04d}"
        # 長さを 28 と 32 の 2 種類にし、Length-OOD 分割もテスト可能にする
        seq_len = max_len if i % 4 == 0 else max_len - 4
        seq = "".join(rng.choice(bases, size=seq_len).tolist())
        # 非 OOD ペアの一部で前半を共有する近縁クラスタを作る
        if i % 4 == 2 and i > 1:
            prev_seq = str(rows[-1]["sequence"])
            half = min(len(prev_seq), seq_len) // 2
            seq = prev_seq[:half] + seq[half:]

        for exp in ("DMS_MaP", "2A3_MaP"):
            sn_flag = 1 if (i % 4 != 1 or exp == "DMS_MaP") else 0
            snr = float(rng.uniform(1.5, 5.0) if sn_flag == 1 else rng.uniform(-0.5, 0.8))
            row: dict[str, object] = {
                "sequence_id": sid,
                "sequence": seq,
                "experiment_type": exp,
                "reads": int(rng.integers(50, 2000)),
                "signal_to_noise": snr,
                "SN_filter": sn_flag,
            }
            for pos, col in enumerate(react_cols):
                if 2 <= pos < seq_len - 2:
                    base_val = 0.6 if seq[pos] in ("A", "C") and exp == "DMS_MaP" else 0.25
                    row[col] = float(base_val + rng.normal(0.0, 0.15))
                else:
                    row[col] = None
            rows.append(row)

        if i == 0:
            dup = dict(rows[-1])
            dup["signal_to_noise"] = -1.0
            dup["SN_filter"] = 0
            dup["reads"] = 10
            rows.append(dup)

    pl.DataFrame(rows).write_csv(data_dir / "train_data.csv")

    # テストは (future=0, len=32), (future=1, len=40), (future=1, len=52) の 3 バケットを持たせる
    test_rows: list[dict[str, object]] = []
    cur = 0
    buckets = [(0, max_len), (1, max_len + 8), (1, max_len + 20)]
    for i in range(n_test):
        future, t_len = buckets[i % len(buckets)]
        seq = "".join(rng.choice(bases, size=t_len).tolist())
        test_rows.append(
            {
                "id_min": cur,
                "id_max": cur + t_len - 1,
                "sequence_id": f"test_{i:04d}",
                "sequence": seq,
                "future": future,
            }
        )
        cur += t_len
    pl.DataFrame(test_rows).write_csv(data_dir / "test_sequences.csv")


def test_clipped_mae_normal_and_mutations() -> None:
    """Clipped MAE の正常対照（[0,1] クリップ・SN/NaN マスク）と異常対照。"""
    y_true = np.array([[[1.5, -0.4], [np.nan, 0.5]], [[0.2, 0.8], [0.4, 0.6]]], dtype=np.float32)
    y_pred = np.array([[[1.2, -0.1], [0.9, 0.5]], [[0.3, 0.7], [0.4, 0.6]]], dtype=np.float32)
    sn_filter = np.array([[1, 1], [1, 0]], dtype=np.int8)
    mask = compute_eval_mask(y_true, sn_filter)

    score = clipped_mae(y_true, y_pred, mask)
    assert score == pytest.approx(0.02, abs=1e-6)

    bad_pred = y_pred.copy()
    bad_pred[1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        clipped_mae(y_true, bad_pred, mask)

    with pytest.raises(ValueError, match="有効位置"):
        clipped_mae(y_true, y_pred, np.zeros_like(mask))


def test_cluster_group_disjoint_normal_and_leak_mutation() -> None:
    """近縁配列クラスタリングと GroupKFold の非重複保証、および跨ぎリーク拒否の異常対照。"""
    prefix_a = "A" * 26 + "GCUUUUGCCUCAACUUCAAC" + "U" * 14 + "GAUGAAACCCGGCAGCCAGA" + "C" * 10
    prefix_b = "A" * 26 + "UUUUAAAACCCCGGGGAAAA" + "U" * 14 + "CCCCGGGGUUUUAAAACCCC" + "C" * 10
    seqs = [
        prefix_a,
        prefix_a[:-1] + "G",
        prefix_b,
        prefix_b[:26] + "C" * 20 + "U" * 14 + "A" * 20 + "G" * 10,
        prefix_b[:26] + "G" * 20 + "U" * 14 + "U" * 20 + "A" * 10,
        prefix_b[:26] + "U" * 20 + "U" * 14 + "G" * 20 + "U" * 10,
    ]
    cids = compute_sequence_clusters(seqs)
    assert cids[0] == cids[1]
    assert len(set(cids.tolist())) == 5

    splits = make_cluster_splits(cids, np.ones(len(seqs), dtype=np.bool_), n_splits=3)
    res = check_sequence_group_disjoint(cids, splits)
    assert res["n_rows"] == len(seqs)

    bad_splits = [
        (np.array([1, 2, 3, 4, 5]), np.array([0])),
        (np.array([0, 3, 4, 5]), np.array([1, 2])),
        (np.array([0, 1, 2]), np.array([3, 4, 5])),
    ]
    with pytest.raises(ValueError, match="同一配列クラスタ"):
        check_sequence_group_disjoint(cids, bad_splits)


def test_length_ood_split_and_diagnostic(tmp_path: Path) -> None:
    """P1-1: Length-OOD 分割が検証クラスタ共有行を除外し、補助診断 CLI 経路が動作することを検証する。"""
    # クラスタ 0 が長さ 177 と 206 に跨るケースで、学習側から確実に除外されることを検証
    seq_len = np.array([177, 177, 177, 177, 206, 206], dtype=np.int16)
    cids = np.array([0, 1, 2, 3, 0, 4], dtype=np.int32)
    has_sn1 = np.ones(6, dtype=np.bool_)
    ood = make_length_ood_split(
        seq_len, cids, has_sn1, train_max_len=177, val_len=206, name="ood_a"
    )
    assert ood.dropped_by_cluster == 1
    assert 0 not in ood.train_indices.tolist()
    assert np.intersect1d(cids[ood.train_indices], cids[ood.val_indices]).size == 0

    work_root, data_dir, cache_dir = _setup_isolated_workdir(tmp_path)
    _make_synthetic_dataset(data_dir, n_sequences=24, max_len=32, n_test=9)
    manifest = audit_input(data_dir)
    load_or_build_cache(
        manifest=manifest,
        cache_dir=cache_dir,
        max_train_len=32,
        probe_per_bucket=2,
        read_only=False,
    )
    out_json = run_length_ood_diagnostic(
        recipe_name="E00",
        diag_name="ood_a",
        root=work_root,
        repo=REPO,
        data_dir=data_dir,
        cache_dir=cache_dir,
        max_train_len=32,
        probe_per_bucket=2,
        train_max_len_override=28,
        val_len_override=32,
        epochs_override=1,
        device_str="cpu",
    )
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["train_max_len"] == 28
    assert doc["val_len"] == 32
    assert np.isfinite(float(doc["val_clipped_mae"]))
    for req_key in (
        "train_indices_sha256",
        "val_indices_sha256",
        "effective_config",
        "code_version",
        "device",
        "n_eval_positions",
        "by_cluster",
    ):
        assert req_key in doc


def test_padding_invariance_all_architectures_nonzero_bias_and_trained() -> None:
    """P1-3/P1-4: 非ゼロ LayerNorm bias および 1 step 学習後の全アーキテクチャでパディング不変を検証する。"""
    torch.manual_seed(11)
    seq_24 = torch.randint(1, 5, (3, 24), dtype=torch.long)
    pad_32 = torch.cat([seq_24, torch.zeros((3, 8), dtype=torch.long)], dim=1)
    pad_48 = torch.cat([seq_24, torch.zeros((3, 24), dtype=torch.long)], dim=1)
    target_32 = torch.rand((3, 32, 2))

    for recipe_name in ("E00", "E02", "E03", "E04", "S01", "S02"):
        r = RECIPES[recipe_name]
        kw = dict(r.model_kwargs())
        kw["d_model"] = 32
        kw["n_layers"] = 2
        if "n_heads" in kw:
            kw["n_heads"] = 4
        kw["dropout"] = 0.0
        model = build_model(r.arch, kw)

        # LayerNorm bias を明示的に非ゼロ化し、さらに 1 step 学習して学習済み状態を再現
        for mod in model.modules():
            if isinstance(mod, nn.LayerNorm):
                nn.init.uniform_(mod.bias, -0.5, 0.5)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        model.train()
        opt.zero_grad()
        loss = (model(pad_32)[:, :24] - target_32[:, :24]).abs().mean()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            y24 = model(seq_24)
            y32 = model(pad_32)[:, :24]
            y48 = model(pad_48)[:, :24]
        assert float((y24 - y32).abs().max()) < 1e-5, (
            f"{recipe_name} failed 24 vs 32 padding invariance"
        )
        assert float((y24 - y48).abs().max()) < 1e-5, (
            f"{recipe_name} failed 24 vs 48 padding invariance"
        )


def test_outer_validation_label_independence_on_full_data_mutation() -> None:
    """P1-6: 分割固定で外側検証行のラベル・SN_filter・SNR を極端値に改変しても学習・予測が不変であることを検証する。"""
    rng = np.random.default_rng(123)
    n_all, seq_len = 32, 24
    tokens = rng.integers(1, 5, size=(n_all, seq_len), dtype=np.uint8)
    react_a = rng.uniform(0.0, 1.0, size=(n_all, seq_len, 2)).astype(np.float32)
    sn_a = np.ones((n_all, 2), dtype=np.int8)
    snr_a = np.full((n_all, 2), 2.0, dtype=np.float32)
    cids = np.arange(n_all, dtype=np.int32)

    splits = make_cluster_splits(cids, np.ones(n_all, dtype=np.bool_), n_splits=4)
    tr_idx, va_idx = splits[0]

    # 外側検証行の reactivity / SN_filter / signal_to_noise を極端値に改変
    react_b = react_a.copy()
    sn_b = sn_a.copy()
    snr_b = snr_a.copy()
    react_b[va_idx] = 999.0
    sn_b[va_idx] = 0
    snr_b[va_idx] = -50.0

    cfg = TrainConfig(
        arch="dilated_cnn",
        model_kwargs={"d_model": 16, "n_layers": 2, "dropout": 0.0},
        sample_mode="all_snr_weighted",
        epochs=2,
        batch_size=8,
        lr=1e-2,
        weight_decay=0.0,
        seed=42,
        inner_val_fraction=0.25,
    )
    dev = torch.device("cpu")

    m1, ev1 = train_single_fold(
        outer_train_indices=tr_idx,
        train_tokens=tokens[tr_idx],
        train_reactivity=react_a[tr_idx],
        train_sn_filter=sn_a[tr_idx],
        train_signal_to_noise=snr_a[tr_idx],
        train_cluster_id=cids[tr_idx],
        cfg=cfg,
        fold_idx=0,
        device=dev,
    )
    m2, ev2 = train_single_fold(
        outer_train_indices=tr_idx,
        train_tokens=tokens[tr_idx],
        train_reactivity=react_b[tr_idx],
        train_sn_filter=sn_b[tr_idx],
        train_signal_to_noise=snr_b[tr_idx],
        train_cluster_id=cids[tr_idx],
        cfg=cfg,
        fold_idx=0,
        device=dev,
    )
    pred1 = predict_padded_tokens(m1, tokens[va_idx], batch_size=8, device=dev)
    pred2 = predict_padded_tokens(m2, tokens[va_idx], batch_size=8, device=dev)
    assert ev1.inner_val_mae == ev2.inner_val_mae
    assert ev1.sample_weights_hash == ev2.sample_weights_hash
    assert float(np.max(np.abs(pred1 - pred2))) == 0.0

    # 実質検査関数が正常対照を通過し、異常対照をすべて拒否することを検証
    verify_target_weighting_train_only(
        fold_evidences=[ev1],
        splits=[(tr_idx, va_idx)],
        reactivity=react_a,
        sn_filter=sn_a,
        signal_to_noise=snr_a,
        cluster_id=cids,
        cfg=cfg,
    )
    # 異常対照 1: 内部 train/val の重複
    with pytest.raises(ValueError, match="重複"):
        verify_target_weighting_train_only(
            fold_evidences=[replace(ev1, inner_val_indices=ev1.inner_train_indices[:2])],
            splits=[(tr_idx, va_idx)],
            reactivity=react_a,
            sn_filter=sn_a,
            signal_to_noise=snr_a,
            cluster_id=cids,
            cfg=cfg,
        )
    # 異常対照 2: 外側検証行の混入
    with pytest.raises(ValueError, match="外側検証行"):
        verify_target_weighting_train_only(
            fold_evidences=[
                replace(ev1, inner_train_indices=np.append(ev1.inner_train_indices, va_idx[0]))
            ],
            splits=[(tr_idx, va_idx)],
            reactivity=react_a,
            sn_filter=sn_a,
            signal_to_noise=snr_a,
            cluster_id=cids,
            cfg=cfg,
        )
    # 異常対照 3: 内部 train/val 間のクラスタ跨ぎ
    bad_cids = cids.copy()
    bad_cids[ev1.inner_val_indices[0]] = bad_cids[ev1.inner_train_indices[0]]
    with pytest.raises(ValueError, match="クラスタが跨っています"):
        verify_target_weighting_train_only(
            fold_evidences=[ev1],
            splits=[(tr_idx, va_idx)],
            reactivity=react_a,
            sn_filter=sn_a,
            signal_to_noise=snr_a,
            cluster_id=bad_cids,
            cfg=cfg,
        )
    # 異常対照 4: sample_weights ハッシュ改ざん
    with pytest.raises(ValueError, match="再計算ハッシュ"):
        verify_target_weighting_train_only(
            fold_evidences=[replace(ev1, sample_weights_hash="0" * 64)],
            splits=[(tr_idx, va_idx)],
            reactivity=react_a,
            sn_filter=sn_a,
            signal_to_noise=snr_a,
            cluster_id=cids,
            cfg=cfg,
        )
    # 異常対照 5: best_epoch 範囲外
    with pytest.raises(ValueError, match="best_epoch"):
        verify_target_weighting_train_only(
            fold_evidences=[replace(ev1, best_epoch=cfg.epochs + 1)],
            splits=[(tr_idx, va_idx)],
            reactivity=react_a,
            sn_filter=sn_a,
            signal_to_noise=snr_a,
            cluster_id=cids,
            cfg=cfg,
        )
    # 異常対照 6: active_fit_indices の 1 件欠落（P2-1）
    with pytest.raises(ValueError, match="active_fit_indices"):
        verify_target_weighting_train_only(
            fold_evidences=[replace(ev1, active_fit_indices=ev1.active_fit_indices[:-1])],
            splits=[(tr_idx, va_idx)],
            reactivity=react_a,
            sn_filter=sn_a,
            signal_to_noise=snr_a,
            cluster_id=cids,
            cfg=cfg,
        )
    # 異常対照 7: n_fit_sequences 不一致（P2-1）
    with pytest.raises(ValueError, match="n_fit_sequences"):
        verify_target_weighting_train_only(
            fold_evidences=[replace(ev1, n_fit_sequences=ev1.n_fit_sequences + 1)],
            splits=[(tr_idx, va_idx)],
            reactivity=react_a,
            sn_filter=sn_a,
            signal_to_noise=snr_a,
            cluster_id=cids,
            cfg=cfg,
        )
    # 異常対照 8: fold_idx 不一致（P2-1）
    with pytest.raises(ValueError, match="fold_idx"):
        verify_target_weighting_train_only(
            fold_evidences=[replace(ev1, fold_idx=1)],
            splits=[(tr_idx, va_idx)],
            reactivity=react_a,
            sn_filter=sn_a,
            signal_to_noise=snr_a,
            cluster_id=cids,
            cfg=cfg,
        )


def test_validate_submission_zip_full_row_mutations(tmp_path: Path) -> None:
    """P1-2: 任意の中間行 (1000 行目付近) に注入した異常を全行 Validator が漏れなく拒否することを検証する。"""
    n_rows = 1_500
    base_lines = ["id,reactivity_DMS_MaP,reactivity_2A3_MaP\n"] + [
        f"{i},0.25000,0.35000\n" for i in range(n_rows)
    ]

    def _write_zip(name: str, lines: list[str]) -> Path:
        p = tmp_path / name
        with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(SUBMISSION_CSV, "".join(lines))
        return p

    ok_zip = _write_zip("ok.zip", base_lines)
    validate_submission_zip(ok_zip, {"n_test_positions": n_rows})

    mutations = [
        ("nan.zip", 1001, "1000,nan,0.50000\n"),
        ("inf.zip", 1001, "1000,0.50000,inf\n"),
        ("range.zip", 1002, "1001,1.50000,-0.10000\n"),
        ("cols.zip", 1003, "1002,0.50000\n"),
        ("text.zip", 1004, "1003,invalid,invalid\n"),
        ("id_jump.zip", 1005, "9999,0.25000,0.35000\n"),
    ]
    for fname, line_idx, bad_line in mutations:
        mutated = list(base_lines)
        mutated[line_idx] = bad_line
        bad_zip = _write_zip(fname, mutated)
        with pytest.raises(ValueError):
            validate_submission_zip(bad_zip, {"n_test_positions": n_rows})


def test_streaming_export_rejects_inf_before_clip(tmp_path: Path) -> None:
    """P1-5: 固定プローブ以外の配列で +Inf を返すモデルがクリップで隠蔽されず拒否されることを検証する。"""
    _work_root, data_dir, cache_dir = _setup_isolated_workdir(tmp_path)
    _make_synthetic_dataset(data_dir, n_sequences=12, max_len=32, n_test=9)
    manifest = audit_input(data_dir)
    cached = load_or_build_cache(
        manifest=manifest,
        cache_dir=cache_dir,
        max_train_len=32,
        probe_per_bucket=1,
        read_only=False,
    )

    class _InfOnLongModel(nn.Module):
        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            out = torch.full((tokens.shape[0], tokens.shape[1], 2), 0.3, dtype=torch.float32)
            if tokens.shape[1] > 40:
                out[0, 0, 0] = float("inf")
            return out

    with pytest.raises(ValueError, match="NaN または Inf"):
        write_submission_zip_streaming(
            tmp_path / "out.zip",
            models=[_InfOnLongModel()],
            cached=cached,
            batch_size=4,
            device=torch.device("cpu"),
            seq_chunk_size=3,
        )


def test_cache_semantic_invariants_reject_mutations(tmp_path: Path) -> None:
    """P2-5/P2-7: キャッシュ構築時の 1 対 1 検査と train/test キャッシュの意味的不変条件違反拒否を検証する。"""
    _work_root, data_dir, cache_dir = _setup_isolated_workdir(tmp_path)
    _make_synthetic_dataset(data_dir, n_sequences=16, max_len=32, n_test=9)
    manifest = audit_input(data_dir)
    loaded = load_or_build_cache(
        manifest=manifest,
        cache_dir=cache_dir,
        max_train_len=32,
        probe_per_bucket=2,
        read_only=False,
    )

    # train_cache.npz 異常対照 4 種
    with np.load(loaded.generation_dir / TRAIN_CACHE) as d:
        base_train = {k: d[k].copy() for k in d.files}

    def _save_and_check_train(mut: dict[str, Any], match: str) -> None:
        p = tmp_path / "mut_train.npz"
        with p.open("wb") as fh:
            np.savez(fh, **mut)
        with pytest.raises(ValueError, match=match):
            validate_train_cache_npz(p, {"max_train_len": 32})

    m1 = {k: v.copy() for k, v in base_train.items()}
    m1["tokens"][0, 0] = 0  # 有効長内に PAD
    _save_and_check_train(m1, "PAD")

    short_idx = int(np.flatnonzero(base_train["seq_len"] < 32)[0])
    m2 = {k: v.copy() for k, v in base_train.items()}
    m2["tokens"][short_idx, 31] = 1  # パディング領域に非ゼロ
    _save_and_check_train(m2, "パディング領域に非ゼロ")

    m3 = {k: v.copy() for k, v in base_train.items()}
    m3["reactivity"][short_idx, 31, 0] = 0.5  # パディング領域に有限ラベル
    _save_and_check_train(m3, "パディング領域に有限ラベル")

    m4 = {k: v.copy() for k, v in base_train.items()}
    m4["eval_seq_indices"] = m4["eval_seq_indices"][:-1]  # eval_seq_indices 不一致
    _save_and_check_train(m4, "eval_seq_indices")

    # test_cache.npz 異常対照 2 種
    with np.load(loaded.generation_dir / TEST_CACHE) as d:
        base_test = {k: d[k].copy() for k in d.files}

    def _save_and_check_test(mut: dict[str, Any], match: str) -> None:
        p = tmp_path / "mut_test.npz"
        with p.open("wb") as fh:
            np.savez(fh, **mut)
        with pytest.raises(ValueError, match=match):
            validate_test_cache_npz(p, {})

    t1 = {k: v.copy() for k, v in base_test.items()}
    t1["future"][0] = 2
    _save_and_check_test(t1, "0/1 以外")

    t2 = {k: v.copy() for k, v in base_test.items()}
    t2["probe_seq_indices"] = np.array([0], dtype=np.int32)  # バケット未網羅
    _save_and_check_test(t2, "バケットを網羅")

    # 重複排除前の sequence_id -> 複数 sequence 違反を検出
    bad_data = tmp_path / "bad_data"
    shutil.copytree(data_dir, bad_data)
    df_bad = pl.read_csv(bad_data / "train_data.csv")
    first_sid = str(df_bad["sequence_id"][0])
    bad_row = df_bad.head(1).with_columns(
        pl.lit("A" * len(str(df_bad["sequence"][0]))).alias("sequence")
    )
    assert str(bad_row["sequence_id"][0]) == first_sid
    pl.concat([df_bad, bad_row]).write_csv(bad_data / "train_data.csv")
    bad_manifest = audit_input(bad_data)
    with pytest.raises(ValueError, match="同一 sequence_id に異なる sequence"):
        load_or_build_cache(
            manifest=bad_manifest,
            cache_dir=tmp_path / "bad_cache",
            max_train_len=32,
            probe_per_bucket=2,
            read_only=False,
        )


def test_pre_postprocess_rejects_nan_and_inf() -> None:
    """pre_postprocess 境界がクリップ前に NaN/Inf・形状不一致を拒否することを検証する。"""
    ok = np.array([[[1.5, -0.3]]], dtype=np.float32)
    stats = check_raw_predictions_pre_postprocess(ok, (1, 1, 2))
    assert stats["below_zero_rate"] == pytest.approx(0.5)

    bad = ok.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        check_raw_predictions_pre_postprocess(bad, (1, 1, 2))

    with pytest.raises(ValueError, match="形状"):
        check_raw_predictions_pre_postprocess(ok, (2, 1, 2))


def test_group_paired_bootstrap_diff() -> None:
    """クラスタ単位ペア bootstrap が優位モデルの負の差分と妥当な区間を返すことを検証する。"""
    rng = np.random.default_rng(42)
    y = rng.uniform(0.1, 0.9, size=(20, 10, 2)).astype(np.float32)
    pred_a = np.clip(y + 0.15, 0.0, 1.0)
    pred_b = np.clip(y + 0.05, 0.0, 1.0)
    mask = np.ones_like(y, dtype=np.bool_)
    cids = np.repeat(np.arange(10, dtype=np.int32), 2)
    res = group_paired_bootstrap_diff(
        y_true=y, pred_a=pred_a, pred_b=pred_b, eval_mask=mask, cluster_ids=cids, n_boot=100
    )
    assert res["diff"] < -0.05
    assert res["ci_high"] < 0.0


def test_end_to_end_v3_cv_selection_export_and_tamper_mutations() -> None:
    """本番と同一の共通基盤依存追跡付き SourceSpec で CV -> verify -> select -> export -> verify(semantic_reverified) を検証する。"""
    work_root = ROOT / "outputs" / f"_pytest_e2e_{uuid.uuid4().hex[:8]}"
    data_dir = work_root / "data"
    cache_dir = work_root / "outputs" / "derived_cache" / "seq_v2"
    work_root.mkdir(parents=True)
    try:
        shutil.copy2(ROOT / "quality-gates.toml", work_root / "quality-gates.toml")
        (work_root / "selection-p3.toml").write_text(
            'candidates = ["E00-p3"]\ntolerance = 0.0\n', encoding="utf-8"
        )
        _make_synthetic_dataset(data_dir, n_sequences=24, max_len=32, n_test=9)

        manifest = audit_input(data_dir)
        loaded = load_or_build_cache(
            manifest=manifest,
            cache_dir=cache_dir,
            max_train_len=32,
            probe_per_bucket=2,
            read_only=False,
        )
        assert loaded.tokens.shape == (24, 32)
        # 3 バケット × 2 配列 = 6 プローブ配列すべて網羅
        assert loaded.probe_seq_indices.size == 6

        reloaded = load_or_build_cache(
            manifest=manifest,
            cache_dir=cache_dir,
            max_train_len=32,
            probe_per_bucket=2,
            read_only=True,
        )
        assert reloaded.generation_id == loaded.generation_id

        rec = run_cv_experiment(
            recipe_name="E00",
            run_id="E00-p3",
            phase="p3",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
            epochs_override=1,
            device_str="cpu",
            read_only_cache=True,
        )
        assert rec.run_id == "E00-p3"
        assert np.isfinite(rec.oof_score)

        cv_audit = verify_run(
            run_id="E00-p3",
            recipe_name="E00",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
        )
        assert cv_audit["level"] == "semantic_reverified"

        receipt = run_selection(
            phase="p3",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
        )
        assert receipt.is_file()

        sub_zip = run_export(
            export_id="EXP-P3",
            phase="p3",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
            epochs_override=1,
            device_str="cpu",
        )
        assert sub_zip.is_file()

        exp_audit = verify_published_export(
            export_id="EXP-P3",
            phase="p3",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
        )
        assert exp_audit["level"] == "semantic_reverified"
        assert exp_audit["winner"] == "E00-p3"

        # 異常対照: キャッシュ改ざんを read_only 検証が拒否する
        train_npz = loaded.generation_dir / TRAIN_CACHE
        raw_bytes = bytearray(train_npz.read_bytes())
        raw_bytes[-1] ^= 0xFF
        train_npz.write_bytes(bytes(raw_bytes))
        with pytest.raises(ValueError):
            load_or_build_cache(
                manifest=manifest,
                cache_dir=cache_dir,
                max_train_len=32,
                probe_per_bucket=2,
                read_only=True,
            )
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


def test_final_adoption_rule_decisions_and_tamper_rejection(tmp_path: Path) -> None:
    """P1-1/P2-5: P6 悪化・閾値未満・閾値以上改善の 3 分岐と、P4 選定記録改変の拒否を検証する。"""
    from kumite.quality_gates import Selection, SelectionPlan

    p4_sel = Selection(
        plan=SelectionPlan(candidates=("E00", "E04"), tolerance=0.0005),
        winner="E04",
        scores={"E00": 0.1791, "E04": 0.1755},
        evidence={"E00": "a" * 64, "E04": "b" * 64},
    )
    # 1. P6 が P4 より悪化 -> P4 勝者を維持
    p6_worse = Selection(
        plan=SelectionPlan(candidates=("S01", "S02"), tolerance=0.0005),
        winner="S02",
        scores={"S01": 0.1800, "S02": 0.1780},
        evidence={"S01": "c" * 64, "S02": "d" * 64},
    )
    d_worse = decide_final_adoption(
        p4_selection=p4_sel,
        p6_selection=p6_worse,
        p4_receipt_sha256="1" * 64,
        p6_receipt_sha256="2" * 64,
        required_improvement=0.0005,
    )
    assert d_worse.final_winner == "E04"
    assert d_worse.adopted_phase == "p4"

    # 2. P6 の改善が採用閾値 (0.0005) 未満 -> P4 勝者を維持
    p6_small = Selection(
        plan=SelectionPlan(candidates=("S01", "S02"), tolerance=0.0005),
        winner="S02",
        scores={"S01": 0.1754, "S02": 0.1752},
        evidence={"S01": "c" * 64, "S02": "d" * 64},
    )
    d_small = decide_final_adoption(
        p4_selection=p4_sel,
        p6_selection=p6_small,
        p4_receipt_sha256="1" * 64,
        p6_receipt_sha256="2" * 64,
        required_improvement=0.0005,
    )
    assert d_small.final_winner == "E04"
    assert d_small.adopted_phase == "p4"

    # 3. P6 が採用閾値以上改善 -> P6 勝者を採用
    p6_better = Selection(
        plan=SelectionPlan(candidates=("S01", "S02"), tolerance=0.0005),
        winner="S02",
        scores={"S01": 0.1729, "S02": 0.1628},
        evidence={"S01": "c" * 64, "S02": "d" * 64},
    )
    d_better = decide_final_adoption(
        p4_selection=p4_sel,
        p6_selection=p6_better,
        p4_receipt_sha256="1" * 64,
        p6_receipt_sha256="2" * 64,
        required_improvement=0.0005,
    )
    assert d_better.final_winner == "S02"
    assert d_better.adopted_phase == "p6"

    # 保存と上書き拒否
    out_path = tmp_path / "final_selection.json"
    write_final_selection(out_path, d_better)
    with pytest.raises(FileExistsError):
        write_final_selection(out_path, d_better)


def test_p4_selection_tamper_and_p3_baseline_atomicity_and_analysis_tamper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-1/P1-2/P2-1/P2-5: P4 選定改変拒否・P3 再公開拒否・途中例外原子性・OOF/Length-OOD 改変拒否を検証する。"""
    import export as export_mod

    from kumite.contracts import AnalysisManifest, audit_analysis_bundle, write_analysis_bundle
    from kumite.provenance import file_sha256
    from kumite.runs import RunStore

    work_root = ROOT / "outputs" / f"_pytest_neg_{uuid.uuid4().hex[:8]}"
    data_dir = work_root / "data"
    cache_dir = work_root / "outputs" / "derived_cache" / "seq_v2"
    work_root.mkdir(parents=True)
    try:
        shutil.copy2(ROOT / "quality-gates.toml", work_root / "quality-gates.toml")
        (work_root / "selection.toml").write_text(
            'candidates = ["E00"]\ntolerance = 0.0005\n', encoding="utf-8"
        )
        (work_root / "selection-p6.toml").write_text(
            'candidates = ["S01"]\ntolerance = 0.0005\n', encoding="utf-8"
        )
        _make_synthetic_dataset(data_dir, n_sequences=24, max_len=32, n_test=9)
        manifest = audit_input(data_dir)
        cached = load_or_build_cache(
            manifest=manifest,
            cache_dir=cache_dir,
            max_train_len=32,
            probe_per_bucket=2,
            read_only=False,
        )

        run_cv_experiment(
            recipe_name="E00",
            run_id="E00",
            phase="p4",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
            epochs_override=1,
            device_str="cpu",
            read_only_cache=True,
        )
        run_cv_experiment(
            recipe_name="S01",
            run_id="S01",
            phase="p6",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
            epochs_override=1,
            device_str="cpu",
            read_only_cache=True,
        )
        p4_receipt = run_selection(
            phase="p4",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
        )
        run_selection(
            phase="p6",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
        )

        # 1. P4 選定記録の改変 -> verify_final_selection が拒否
        from experiment import make_assessor
        from folds import compute_split_hash

        has_sn1 = (cached.sn_filter[:, 0] == 1) | (cached.sn_filter[:, 1] == 1)
        splits = make_cluster_splits(cached.cluster_id, has_sn1, n_splits=3)
        split_hash = compute_split_hash(len(cached.tokens), splits)
        assess = make_assessor(
            cached,
            splits,
            expected_data_hash=manifest.data_hash,
            expected_split_hash=split_hash,
        )
        cv_store = RunStore(work_root)
        from final_selection import resolve_final_selection

        dec = resolve_final_selection(
            cv_store=cv_store, assess=assess, root=work_root, rule=FinalAdoptionRule()
        )
        fs_path = work_root / "final_selection.json"
        write_final_selection(fs_path, dec)
        verify_final_selection(
            cv_store=cv_store, assess=assess, receipt_path=fs_path, root=work_root
        )

        p4_orig = p4_receipt.read_text(encoding="utf-8")
        p4_doc = json.loads(p4_orig)
        p4_doc["scores"]["E00"] = 0.0001
        p4_receipt.write_text(json.dumps(p4_doc), encoding="utf-8")
        with pytest.raises(ValueError):
            verify_final_selection(
                cv_store=cv_store, assess=assess, receipt_path=fs_path, root=work_root
            )
        p4_receipt.write_text(p4_orig, encoding="utf-8")

        # 2. P3 Export 途中の例外 -> 正式パスに不完全な成果物を残さない
        p3_dir = work_root / "outputs" / "p3_baseline"
        orig_stream = export_mod.write_submission_zip_streaming

        def _boom(*args: object, **kwargs: object) -> dict[str, object]:
            _ = (args, kwargs)
            raise RuntimeError("simulated mid-export crash")

        monkeypatch.setattr(export_mod, "write_submission_zip_streaming", _boom)
        with pytest.raises(RuntimeError, match="simulated mid-export crash"):
            export_baseline_submission(
                run_id="E00",
                recipe_name="E00",
                out_dir=p3_dir,
                root=work_root,
                data_dir=data_dir,
                cache_dir=cache_dir,
                n_splits=3,
                max_train_len=32,
                probe_per_bucket=2,
                epochs_override=1,
                device_str="cpu",
            )
        assert not (p3_dir / "e00_submission.csv.zip").exists()
        assert not (p3_dir / "e00_p3_export_evidence.json").exists()
        monkeypatch.setattr(export_mod, "write_submission_zip_streaming", orig_stream)

        # 3. P3 Baseline 正常公開 -> 再公開（上書き）とレシピ不一致を拒否
        out_zip = export_baseline_submission(
            run_id="E00",
            recipe_name="E00",
            out_dir=p3_dir,
            root=work_root,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
            epochs_override=1,
            device_str="cpu",
        )
        assert out_zip.is_file()
        with pytest.raises(FileExistsError):
            export_baseline_submission(
                run_id="E00",
                recipe_name="E00",
                out_dir=p3_dir,
                root=work_root,
                data_dir=data_dir,
                cache_dir=cache_dir,
                n_splits=3,
                max_train_len=32,
                probe_per_bucket=2,
                epochs_override=1,
                device_str="cpu",
            )
        with pytest.raises(ValueError, match="レシピ"):
            export_baseline_submission(
                run_id="E00",
                recipe_name="S01",
                out_dir=work_root / "outputs" / "p3_other",
                root=work_root,
                data_dir=data_dir,
                cache_dir=cache_dir,
                n_splits=3,
                max_train_len=32,
                probe_per_bucket=2,
                epochs_override=1,
                device_str="cpu",
            )

        # 4. Length-OOD 証跡 JSON の改変 -> verify_length_ood_diagnostics が失敗
        diag_path = run_length_ood_diagnostic(
            recipe_name="E00",
            diag_name="ood_a",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            max_train_len=32,
            probe_per_bucket=2,
            train_max_len_override=28,
            val_len_override=32,
            epochs_override=1,
            device_str="cpu",
        )
        diag_doc = json.loads(diag_path.read_text(encoding="utf-8"))
        diag_doc["data_hash"] = "0" * 64
        diag_path.write_text(json.dumps(diag_doc), encoding="utf-8")
        # 合成データ長に合わせて LENGTH_OOD_SPECS を一時差し替えて検証
        import analyze as analyze_mod

        monkeypatch.setattr(analyze_mod, "LENGTH_OOD_SPECS", {"ood_a": (28, 32)})
        with pytest.raises(ValueError, match="data_hash"):
            verify_length_ood_diagnostics(
                outputs_root=work_root / "outputs",
                cached=cached,
                expected_data_hash=manifest.data_hash,
                rel_paths=("diagnostics/length_ood_a_E00.json",),
            )

        # 5. 分析用 OOF の改変 -> audit_analysis_bundle が失敗
        oof_path = cv_store.artifact_path("E00", OOF_EVAL)
        an_path = work_root / "analysis" / "test_an.json"
        rel_analyze = (ROOT / "src" / "analyze.py").relative_to(REPO).as_posix()
        an_manifest = AnalysisManifest(
            analysis_id="test_an",
            competition_id="097-stanford-ribonanza-rna-folding",
            input_runs={"E00": {OOF_EVAL: file_sha256(oof_path)}},
            code_files={rel_analyze: file_sha256(ROOT / "src" / "analyze.py")},
            parameters={"data_hash": manifest.data_hash},
            results={"oof_mean": float(np.load(oof_path).mean())},
            external_outputs={},
        )
        write_analysis_bundle(an_path, an_manifest)
        # OOF を 1 要素改変すると監査失敗
        oof_arr = np.load(oof_path)
        oof_arr[0, 0, 0] = 0.9999 if oof_arr[0, 0, 0] < 0.5 else 0.0001
        np.save(oof_path, oof_arr)
        with pytest.raises(ValueError):
            audit_analysis_bundle(
                an_path,
                cv_store=cv_store,
                repo_root=REPO,
                external_root=work_root / "outputs",
                recompute=lambda _: {"oof_mean": float(np.load(oof_path).mean())},
                require_level="analysis_reproduced",
            )
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


def test_retry_attempt_plan_and_ood_immutability_and_final_export_adoption_gate() -> None:
    """PR レビュー指摘3件の検証: 再実行用別計画登録・Length-OOD 上書き拒否・最終 export の P4→P6 採用規則強制。"""
    from kumite.provenance import file_sha256
    from kumite.runs import RunStore

    work_root = ROOT / "outputs" / f"_pytest_pr94_{uuid.uuid4().hex[:8]}"
    data_dir = work_root / "data"
    cache_dir = work_root / "outputs" / "derived_cache" / "seq_v2"
    work_root.mkdir(parents=True)
    try:
        shutil.copy2(ROOT / "quality-gates.toml", work_root / "quality-gates.toml")
        p4_plan_path = work_root / "selection.toml"
        p4_plan_path.write_text('candidates = ["E00"]\ntolerance = 0.0005\n', encoding="utf-8")
        (work_root / "selection-p6.toml").write_text(
            'candidates = ["E00-p6"]\ntolerance = 0.0005\n', encoding="utf-8"
        )
        p4_plan_sha_before = file_sha256(p4_plan_path)
        _make_synthetic_dataset(data_dir, n_sequences=24, max_len=32, n_test=9)
        manifest = audit_input(data_dir)
        cached = load_or_build_cache(
            manifest=manifest,
            cache_dir=cache_dir,
            max_train_len=32,
            probe_per_bucket=2,
            read_only=False,
        )

        # 1. 初回 E00 を公開したあと、既存計画のまま E00-r2 を学習すると候補外で拒否される
        run_cv_experiment(
            recipe_name="E00",
            run_id="E00",
            phase="p4",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
            epochs_override=1,
            device_str="cpu",
            read_only_cache=True,
        )
        with pytest.raises(ValueError, match="候補外"):
            run_cv_experiment(
                recipe_name="E00",
                run_id="E00-r2",
                phase="p4",
                root=work_root,
                repo=REPO,
                data_dir=data_dir,
                cache_dir=cache_dir,
                n_splits=3,
                max_train_len=32,
                probe_per_bucket=2,
                epochs_override=1,
                device_str="cpu",
                read_only_cache=True,
            )

        # 既存計画を書き換えずに別計画を作成して E00-r2 を学習・選定できる
        retry_plan = create_attempt_selection_plan(
            base_phase="p4",
            attempt="r2",
            candidates=("E00-r2",),
            root=work_root,
        )
        assert file_sha256(p4_plan_path) == p4_plan_sha_before
        with pytest.raises(FileExistsError):
            create_attempt_selection_plan(
                base_phase="p4",
                attempt="r2",
                candidates=("E00-r2",),
                root=work_root,
            )
        run_cv_experiment(
            recipe_name="E00",
            run_id="E00-r2",
            phase="p4",
            plan_path=retry_plan,
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
            epochs_override=1,
            device_str="cpu",
            read_only_cache=True,
        )
        retry_receipt = run_selection(
            phase="p4",
            plan_path=retry_plan,
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
        )
        assert retry_receipt.name == "selection-p4-r2.json"
        assert (
            verify_run(
                run_id="E00",
                recipe_name="E00",
                root=work_root,
                repo=REPO,
                data_dir=data_dir,
                cache_dir=cache_dir,
                n_splits=3,
                max_train_len=32,
                probe_per_bucket=2,
            )["level"]
            == "semantic_reverified"
        )

        # 2. Length-OOD 診断: 既存証跡への上書きを拒否し、attempt 指定で別ファイルへ保存できる
        ood_orig = run_length_ood_diagnostic(
            recipe_name="E00",
            diag_name="ood_a",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            max_train_len=32,
            probe_per_bucket=2,
            train_max_len_override=28,
            val_len_override=32,
            epochs_override=1,
            device_str="cpu",
        )
        ood_orig_sha = file_sha256(ood_orig)
        with pytest.raises(FileExistsError):
            run_length_ood_diagnostic(
                recipe_name="E00",
                diag_name="ood_a",
                root=work_root,
                repo=REPO,
                data_dir=data_dir,
                cache_dir=cache_dir,
                max_train_len=32,
                probe_per_bucket=2,
                train_max_len_override=28,
                val_len_override=32,
                epochs_override=1,
                device_str="cpu",
            )
        assert file_sha256(ood_orig) == ood_orig_sha

        ood_r2 = run_length_ood_diagnostic(
            recipe_name="E00",
            diag_name="ood_a",
            attempt="r2",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            max_train_len=32,
            probe_per_bucket=2,
            train_max_len_override=28,
            val_len_override=32,
            epochs_override=1,
            device_str="cpu",
        )
        assert ood_r2.name == "length_ood_a_E00-r2.json"
        assert file_sha256(ood_orig) == ood_orig_sha

        # 3. 最終 export (phase="p6") 生成時の P4→P6 採用規則強制
        # 同一レシピ E00 を P6 候補 E00-p6 として学習すると改善幅 0.0 < 0.0005 のため P4 維持となる
        run_cv_experiment(
            recipe_name="E00",
            run_id="E00-p6",
            phase="p6",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
            epochs_override=1,
            device_str="cpu",
            read_only_cache=True,
        )
        run_selection(
            phase="p4",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
        )
        run_selection(
            phase="p6",
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
        )

        # final_selection.json 未作成では phase="p6" export を拒否
        with pytest.raises(FileNotFoundError, match="最終採用証跡"):
            run_export(
                export_id="EXP-MISSING-FS",
                phase="p6",
                root=work_root,
                repo=REPO,
                data_dir=data_dir,
                cache_dir=cache_dir,
                n_splits=3,
                max_train_len=32,
                probe_per_bucket=2,
                epochs_override=1,
                device_str="cpu",
            )

        has_sn1 = (cached.sn_filter[:, 0] == 1) | (cached.sn_filter[:, 1] == 1)
        splits = make_cluster_splits(cached.cluster_id, has_sn1, n_splits=3)
        split_hash = compute_split_hash(len(cached.tokens), splits)
        assess = make_assessor(
            cached,
            splits,
            expected_data_hash=manifest.data_hash,
            expected_split_hash=split_hash,
        )
        cv_store = RunStore(work_root)
        decision = resolve_final_selection(cv_store=cv_store, assess=assess, root=work_root)
        assert decision.adopted_phase == "p4"
        assert decision.final_winner == "E00"
        fs_path = write_final_selection(work_root / FINAL_SELECTION_FILE, decision)

        # P6 が閾値未満のため、phase="p6" の最終 export でも P6 勝者 E00-p6 ではなく P4 勝者 E00 から生成される
        sub_zip = run_export(
            export_id="EXP-FINAL-P4-KEEP",
            phase="p6",
            final_selection_path=fs_path,
            root=work_root,
            repo=REPO,
            data_dir=data_dir,
            cache_dir=cache_dir,
            n_splits=3,
            max_train_len=32,
            probe_per_bucket=2,
            epochs_override=1,
            device_str="cpu",
        )
        assert sub_zip.is_file()
        exp_store = RunStore(work_root / "outputs" / "exports")
        summary = json.loads(
            exp_store.artifact_path("EXP-FINAL-P4-KEEP", EXPORT_SUMMARY).read_text(encoding="utf-8")
        )
        assert summary["winner_id"] == "E00"
        assert summary["adopted_phase"] == "p4"
        assert summary["final_selection_sha256"] == file_sha256(fs_path)
    finally:
        shutil.rmtree(work_root, ignore_errors=True)
