"""#078 HuBMAP + HPA の正常対照・異常対照（targeted mutation）および Quality Gate v3 統合テスト。"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
COMP_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import CacheConfig, load_or_build_dataset  # noqa: E402
from experiment import (  # noqa: E402
    run_cv_recipe,
    run_export,
    run_select,
    run_verify_cv,
    run_verify_export,
)
from metric import (  # noqa: E402
    ORGAN_NAMES,
    decode_mask_rle,
    dice_coefficient,
    encode_mask_rle,
    fit_organ_thresholds,
    verify_rle_roundtrip_and_metric,
)
from models import assert_finite_logits  # noqa: E402
from split import (  # noqa: E402
    DatasetSplit,
    build_donor_group_splits,
    verify_donor_group_disjoint,
)

from kumite.checks import check_label_independence  # noqa: E402
from kumite.rle import encode as raw_rle_encode  # noqa: E402


def _make_synthetic_comp_dir(tmp_path: Path) -> Path:
    """本番入口を通すための小規模合成コンペディレクトリ（64x64 TIFF, 5臓器×6ドナーグループ）を作成する。"""
    comp = tmp_path / "078-synth"
    (comp / "src").mkdir(parents=True)
    (comp / "data" / "train_images").mkdir(parents=True)
    (comp / "data" / "test_images").mkdir(parents=True)

    # ソースファイルと quality-gates.toml をコピー
    shutil.copy2(COMP_DIR / "quality-gates.toml", comp / "quality-gates.toml")
    for fname in ("data.py", "experiment.py", "metric.py", "models.py", "split.py"):
        shutil.copy2(SRC_DIR / fname, comp / "src" / fname)

    rng = np.random.default_rng(78)
    rows: list[dict[str, object]] = []
    img_id = 1000
    for organ_idx, organ in enumerate(ORGAN_NAMES):
        for donor_idx in range(6):
            age = 30 + donor_idx * 8
            sex = "Male" if donor_idx % 2 == 0 else "Female"
            for rep in range(2):
                img_id += 1
                img = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
                mask = np.zeros((64, 64), dtype=bool)
                r0 = 8 + (organ_idx * 5 + rep * 3) % 32
                c0 = 10 + (donor_idx * 4) % 30
                mask[r0 : r0 + 14, c0 : c0 + 14] = True
                # 前景領域を少し明るくして学習可能にする
                img[mask] = np.clip(img[mask].astype(np.int32) + 40, 0, 255).astype(np.uint8)
                Image.fromarray(img, mode="RGB").save(
                    comp / "data" / "train_images" / f"{img_id}.tiff"
                )
                rows.append(
                    {
                        "id": img_id,
                        "organ": organ,
                        "data_source": "HPA",
                        "img_height": 64,
                        "img_width": 64,
                        "pixel_size": 0.4,
                        "tissue_thickness": 4,
                        "rle": encode_mask_rle(mask),
                        "age": float(age),
                        "sex": sex,
                    }
                )

    pd.DataFrame(rows).to_csv(comp / "data" / "train.csv", index=False)

    test_img = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
    Image.fromarray(test_img, mode="RGB").save(comp / "data" / "test_images" / "9001.tiff")
    pd.DataFrame(
        [
            {
                "id": 9001,
                "organ": "spleen",
                "data_source": "Hubmap",
                "img_height": 64,
                "img_width": 64,
                "pixel_size": 0.4945,
                "tissue_thickness": 4,
            }
        ]
    ).to_csv(comp / "data" / "test.csv", index=False)
    pd.DataFrame([{"id": 9001, "rle": "1 2"}]).to_csv(
        comp / "data" / "sample_submission.csv", index=False
    )

    plan_toml = """
split_version = "donor-group-holdout20-cv5-v1"
metric = "mean_dice"
higher_is_better = true
score_basis = "pooled"
tolerance = 0.002
candidates = ["E00", "E03", "E05"]

[common]
seed = 42
n_folds = 5
eval_size = 64

[recipes.E00]
family = "encoder_unet"
encoder_name = "resnet34"
image_size = 64
cache_name = "synth_cache_64_v1"
description = "Synth baseline"
[recipes.E00.params]
pretrained = false
epochs = 1
batch_size = 8
lr = 0.001
weight_decay = 0.0001
stain_aug = false
tta_mode = "none"
threshold_mode = "fixed"

[recipes.E03]
family = "organ_threshold"
encoder_name = "resnet34"
image_size = 64
cache_name = "synth_cache_64_v1"
description = "Synth organ threshold"
parents = ["E00"]
[recipes.E03.params]
threshold_mode = "organ_train_fit"

[recipes.E05]
family = "blend"
encoder_name = "blend"
image_size = 64
cache_name = "synth_cache_64_v1"
description = "Synth self blend"
parents = ["E00", "E03"]
weights = [0.5, 0.5]
[recipes.E05.params]
space = "logit"
threshold_mode = "fixed"
"""
    (comp / "selection.toml").write_text(plan_toml.strip() + "\n", encoding="utf-8")
    return comp


def test_rle_and_dice_normal_and_mutation() -> None:
    """RLE 列優先ラウンドトリップと Dice 計算の正常対照・異常対照（order='C' 混入）。"""
    res = verify_rle_roundtrip_and_metric()
    assert res["dice_exact"] == 1.0
    assert res["dice_empty"] == 1.0

    # 異常対照: 非対称マスクを行優先 (order='C') で符号化して列優先デコードすると一致しない
    mask = np.zeros((7, 9), dtype=bool)
    mask[5, 0] = True
    mask[1:4, 2:5] = True
    wrong_rle = raw_rle_encode(mask, order="C")
    decoded = decode_mask_rle(wrong_rle, mask.shape)
    assert not np.array_equal(mask, decoded)
    assert dice_coefficient(decoded, mask) < 1.0


def test_donor_group_split_normal_and_leak_mutation(tmp_path: Path) -> None:
    """ドナーグループ分割の正常対照と、グループリーク注入時の異常対照。"""
    comp = _make_synthetic_comp_dir(tmp_path)
    df = pd.read_csv(comp / "data" / "train.csv")
    ds = build_donor_group_splits(df, n_folds=5, seed=42)
    info = verify_donor_group_disjoint(df, ds)
    assert info["n_total"] == len(df)
    assert isinstance(info["n_holdout"], int) and info["n_holdout"] > 0

    # 異常対照: CV の 1 行をホールドアウトへ移し、同一ドナーグループが CV とホールドアウトに跨る状態を作る
    leaked_cv = ds.cv_indices[1:]
    leaked_ho = np.sort(np.append(ds.holdout_indices, ds.cv_indices[0]))
    broken = DatasetSplit(
        split_version=ds.split_version,
        cv_indices=leaked_cv,
        holdout_indices=leaked_ho,
        cv_splits=ds.cv_splits,
        cv_split_hash=ds.cv_split_hash,
        holdout_hash=ds.holdout_hash,
        donor_groups=ds.donor_groups,
    )
    with pytest.raises(ValueError, match="重複"):
        verify_donor_group_disjoint(df, broken)


def test_threshold_label_independence_normal_and_leak_mutation() -> None:
    """臓器別閾値決定の外側検証ラベル非依存（正常対照）と検証ラベル参照リーク（異常対照）。"""
    rng = np.random.default_rng(78)
    n = 20
    probs = rng.uniform(0.1, 0.9, size=(n, 8, 8)).astype(np.float32)
    targets = (rng.random(size=(n, 8, 8)) > 0.7).astype(np.uint8)
    organs = [ORGAN_NAMES[i % len(ORGAN_NAMES)] for i in range(n)]
    splits = (
        (np.arange(0, 10, dtype=np.int64), np.arange(10, 20, dtype=np.int64)),
        (np.arange(10, 20, dtype=np.int64), np.arange(0, 10, dtype=np.int64)),
    )

    tr, va = splits[0]
    perturbed = targets.copy()
    perturbed[va] = (1 - perturbed[va]).astype(perturbed.dtype)

    def clean_build(y_all: np.ndarray) -> list[np.ndarray]:
        tr_org = [organs[int(i)] for i in tr.tolist()]
        fitted = fit_organ_thresholds(probs[tr], y_all[tr], tr_org)
        return [np.asarray([fitted[o] for o in ORGAN_NAMES], dtype=np.float64)]

    # 正常対照: 外側学習ラベルのみ使うため通過
    check_label_independence(clean_build, targets, perturbed)

    # 異常対照: 全行のターゲット（検証行を含む）を使って閾値を決めると検知される
    def leaky_build(y_all: np.ndarray) -> list[np.ndarray]:
        fitted = fit_organ_thresholds(probs, y_all, organs)
        return [np.asarray([fitted[o] for o in ORGAN_NAMES], dtype=np.float64)]

    with pytest.raises(AssertionError):
        check_label_independence(leaky_build, targets, perturbed)


def test_pre_postprocess_rejects_nonfinite() -> None:
    """後処理前境界検査が NaN/Inf を確実に拒否する異常対照。"""
    ok = np.zeros((2, 4, 4), dtype=np.float32)
    assert assert_finite_logits(ok, label="ok")["mean"] == 0.0

    bad = ok.copy()
    bad[0, 1, 2] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        assert_finite_logits(bad, label="bad")


def test_quality_gate_v3_end_to_end_and_tamper_detection(tmp_path: Path) -> None:
    """CV (E00/E03/E05) -> Select -> Export -> semantic_reverified と改ざん検知の一気通貫テスト。"""
    comp = _make_synthetic_comp_dir(tmp_path)

    # 1. CV 公開（encoder_unet / organ_threshold / blend）
    rec0 = run_cv_recipe(comp, "E00")
    rec3 = run_cv_recipe(comp, "E03")
    rec5 = run_cv_recipe(comp, "E05")
    assert 0.0 <= rec0.oof_score <= 1.0
    assert 0.0 <= rec3.oof_score <= 1.0
    assert 0.0 <= rec5.oof_score <= 1.0

    # 2. CV semantic_reverified
    v0 = run_verify_cv(comp, "E00")
    assert v0["level"] == "semantic_reverified"
    v3 = run_verify_cv(comp, "E03")
    assert v3["level"] == "semantic_reverified"

    # 3. 選定・export・semantic_reverified
    receipt = comp / "outputs" / "selection-test.json"
    sel = run_select(comp, receipt_path=receipt)
    assert sel.winner in ("E00", "E03", "E05")

    export_dir = run_export(comp, "F00", receipt_path=receipt)
    assert (export_dir / "submission.csv").is_file()
    assert (export_dir / "holdout_evidence.json").is_file()

    ve = run_verify_export(comp, "F00", receipt_path=receipt)
    assert ve["level"] == "semantic_reverified"

    # 4. 異常対照: holdout_evidence.json の数値を改ざんすると verify_export が失敗する
    ev_path = export_dir / "holdout_evidence.json"
    ev_data = json.loads(ev_path.read_text(encoding="utf-8"))
    ev_data["holdout_mean_dice"] = 0.999999
    ev_path.write_text(json.dumps(ev_data, indent=2), encoding="utf-8")
    with pytest.raises(ValueError):
        run_verify_export(comp, "F00", receipt_path=receipt)

    # 5. 異常対照: DerivedAssetStore のキャッシュ破損を検知して拒否する
    cfg = CacheConfig(name="synth_cache_64_v1", image_size=64, eval_size=64)
    ds = load_or_build_dataset(comp, cfg)
    arr_path = ds.cache_files_dir / "train_masks.npy"
    arr = np.load(arr_path)
    arr[0, 0, 0] = 1 - arr[0, 0, 0]
    np.save(arr_path, arr)
    with pytest.raises(ValueError):
        load_or_build_dataset(comp, cfg)
