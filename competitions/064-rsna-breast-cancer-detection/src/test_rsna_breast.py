"""#064 RSNA Breast Cancer Detection の単体・不変条件テスト（正常対照・異常対照）。"""

from __future__ import annotations

import io
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from cache import (
    derive_expected_remote_metadata,
    register_shard_cache,
    verify_registered_shard_cache,
    verify_same_image_key_set,
)
from dicom_prep import (
    DicomPrepSpec,
    crop_breast_region,
    dicom_to_jpeg_bytes,
    normalize_mammogram_array,
)
from folds import make_patient_folds, validate_patient_folds
from inputs import build_p4_selection_plan
from metric import (
    aggregate_by_prediction_id,
    compute_metrics,
    find_best_pf1_threshold,
    fit_fold_threshold_train_only,
    paired_group_bootstrap_pf1_diff,
    probabilistic_f1,
    verify_threshold_fit_evidence,
)
from PIL import Image
from preprocess_kernel import (
    PINNED_KUMITE_WHEEL,
    write_preprocess_notebook,
)
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.errors import InvalidDicomError
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from kumite.image_prep import ImagePrepSpec, decode_rgb_bytes
from kumite.kaggle_assets import (
    ShardRecord,
    shard_index,
    write_deterministic_tar,
    write_shard_manifest,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import load_gate_policy
from kumite.runs import RunStore


def _synthetic_train(n_patients: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    img_id = 1
    for p in range(1, n_patients + 1):
        pos_patient = p % 4 == 0
        for lat in ("L", "R"):
            cancer = int(pos_patient and lat == "L")
            for view in ("CC", "MLO"):
                rows.append(
                    {
                        "patient_id": p,
                        "image_id": img_id,
                        "laterality": lat,
                        "view": view,
                        "cancer": cancer,
                        "site_id": int(rng.integers(1, 3)),
                        "prediction_id": f"{p}_{lat}",
                    }
                )
                img_id += 1
    return pd.DataFrame(rows)


def _write_synthetic_dicom(
    path: Path,
    pixels: np.ndarray,
    *,
    bits_stored: int = 12,
    photometric: str = "MONOCHROME2",
    window_center: float | None = None,
    window_width: float | None = None,
) -> Path:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = generate_uid()
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.PixelRepresentation = 0
    ds.BitsAllocated = 16
    ds.BitsStored = bits_stored
    ds.HighBit = bits_stored - 1
    ds.PixelData = np.asarray(pixels, dtype=np.uint16).tobytes()
    if window_center is not None and window_width is not None:
        ds.WindowCenter = window_center
        ds.WindowWidth = window_width
    ds.save_as(str(path), enforce_file_format=True)
    return path


def _sample_jpeg(color: int = 128, size: int = 16) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), color=(color, color, color)).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _sample_png(color: int = 128, size: int = 16) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), color=(color, color, color)).save(buf, format="PNG")
    return buf.getvalue()


def test_pf1_known_values_and_edges() -> None:
    y = np.array([1, 1, 0, 0, 0])
    assert probabilistic_f1(y, np.array([1, 1, 0, 0, 0], dtype=float)) == pytest.approx(1.0)
    assert probabilistic_f1(y, np.zeros(5)) == 0.0
    assert probabilistic_f1(np.zeros(5, dtype=int), np.full(5, 0.5)) == 0.0
    assert probabilistic_f1(y, np.ones(5)) == pytest.approx(4.0 / 7.0)
    assert probabilistic_f1(y, np.full(5, 0.2)) == pytest.approx(0.16 / 0.6)


def test_pf1_changes_under_monotone_transform_while_auc_is_invariant() -> None:
    y = np.array([1, 0, 1, 0, 0, 0])
    p_raw = np.array([0.8, 0.6, 0.4, 0.2, 0.1, 0.05])
    p_scaled = p_raw * 0.1
    m_raw = compute_metrics(y, p_raw)
    m_scaled = compute_metrics(y, p_scaled)
    assert m_raw.roc_auc == pytest.approx(m_scaled.roc_auc)
    assert m_raw.pf1 != pytest.approx(m_scaled.pf1)


@pytest.mark.parametrize(
    "bad_pred",
    [
        np.array([np.nan, 0.5]),
        np.array([np.inf, 0.5]),
        np.array([-0.01, 0.5]),
        np.array([0.5, 1.01]),
    ],
)
def test_pf1_rejects_invalid_probabilities(bad_pred: np.ndarray) -> None:
    with pytest.raises(ValueError):
        probabilistic_f1(np.array([1, 0]), bad_pred)


def test_pf1_rejects_non_binary_target() -> None:
    with pytest.raises(ValueError):
        probabilistic_f1(np.array([0, 2]), np.array([0.1, 0.9]))


def test_aggregate_rejects_out_of_range_and_missing_view() -> None:
    # P1-4: [-0.2, 1.2] の平均は 0.5 だが集約前に必ず拒否
    with pytest.raises(ValueError, match="範囲外"):
        aggregate_by_prediction_id(np.array(["1_L", "1_L"]), np.array([-0.2, 1.2]))

    meta = pd.DataFrame(
        {
            "patient_id": [1, 1, 1, 1],
            "image_id": [10, 11, 12, 13],
            "prediction_id": ["1_L", "1_L", "1_R", "1_R"],
        }
    )
    ids, vals = aggregate_by_prediction_id(
        np.array(["1_L", "1_L", "1_R", "1_R"]),
        np.array([0.2, 0.8, 0.1, 0.3]),
        method="mean",
        patient_ids=np.array([1, 1, 1, 1]),
        image_ids=np.array([10, 11, 12, 13]),
        expected_metadata=meta,
    )
    assert ids.tolist() == ["1_L", "1_R"]
    assert vals.tolist() == pytest.approx([0.5, 0.2])

    _, vals_max = aggregate_by_prediction_id(
        np.array(["1_L", "1_L", "1_R", "1_R"]),
        np.array([0.2, 0.8, 0.1, 0.3]),
        method="max",
        patient_ids=np.array([1, 1, 1, 1]),
        image_ids=np.array([10, 11, 12, 13]),
        expected_metadata=meta,
    )
    assert vals_max.tolist() == pytest.approx([0.8, 0.3])

    # ビュー欠損（image_id=11 が欠落）を拒否
    with pytest.raises(ValueError, match="メタデータ対応"):
        aggregate_by_prediction_id(
            np.array(["1_L", "1_R", "1_R"]),
            np.array([0.2, 0.1, 0.3]),
            patient_ids=np.array([1, 1, 1]),
            image_ids=np.array([10, 12, 13]),
            expected_metadata=meta,
        )

    # (patient_id, image_id) 重複を拒否
    with pytest.raises(ValueError, match="重複"):
        aggregate_by_prediction_id(
            np.array(["1_L", "1_L", "1_R", "1_R"]),
            np.array([0.2, 0.8, 0.1, 0.3]),
            patient_ids=np.array([1, 1, 1, 1]),
            image_ids=np.array([10, 10, 12, 13]),
            expected_metadata=meta,
        )


def test_patient_folds_rejects_duplicate_and_negative_indices() -> None:
    df = _synthetic_train(40)
    splits, fold_ids, _ = make_patient_folds(df, n_splits=5, seed=42)
    validate_patient_folds(df, splits, fold_ids)

    # P1-3: 学習行の重複を拒否
    bad_dup = list(splits)
    tr0 = bad_dup[0][0].copy()
    tr0[1] = tr0[0]
    bad_dup[0] = (tr0, bad_dup[0][1])
    with pytest.raises(ValueError, match="train index"):
        validate_patient_folds(df, bad_dup, fold_ids)

    # P1-3: 負の index (-1) を拒否
    bad_neg = list(splits)
    tr_neg = bad_neg[0][0].copy()
    tr_neg[0] = -1
    bad_neg[0] = (tr_neg, bad_neg[0][1])
    with pytest.raises(ValueError, match="負の index"):
        validate_patient_folds(df, bad_neg, fold_ids)

    # 同一患者リークを拒否
    bad_fold_ids = fold_ids.copy()
    bad_fold_ids[0] = (bad_fold_ids[0] + 1) % 5
    with pytest.raises(ValueError):
        validate_patient_folds(df, splits, bad_fold_ids)


def test_exact_pf1_threshold_search_and_tie_break() -> None:
    # P2-2: 0.005 グリッドより細かい低確率領域での厳密分離
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([0.0021, 0.0019, 0.0012, 0.0008, 0.0005, 0.0001])
    th, score = find_best_pf1_threshold(y, p)
    assert th == pytest.approx(0.0019)
    assert score == pytest.approx(1.0)

    # 全陰性（陽性 0 件）
    th_zero, score_zero = find_best_pf1_threshold(
        np.zeros(4, dtype=int), np.array([0.1, 0.5, 0.9, 1.0])
    )
    assert th_zero > 1.0
    assert score_zero == 0.0

    # 全陽性予測が最適になるケース
    th_all, score_all = find_best_pf1_threshold(
        np.ones(3, dtype=int), np.array([0.001, 0.002, 0.003])
    )
    assert th_all == pytest.approx(0.001)
    assert score_all == pytest.approx(1.0)


def test_threshold_fit_train_only_binds_metadata_and_breast_oof() -> None:
    # P1-1: 正本 train_df・外側 split・内側 fold・乳房単位 OOF の一体照合
    df = _synthetic_train(30, seed=1)
    outer_splits, outer_fold_ids, _ = make_patient_folds(df, n_splits=5, seed=42)
    tr_idx, va_idx = outer_splits[0]
    outer_tr = df.iloc[tr_idx].copy().reset_index(drop=True)
    _, inner_fold_ids, _ = make_patient_folds(outer_tr, n_splits=3, seed=7)

    rng = np.random.default_rng(123)
    raw_prob = np.where(
        outer_tr["cancer"].to_numpy() == 1,
        rng.uniform(0.6, 0.95, size=len(outer_tr)),
        rng.uniform(0.01, 0.4, size=len(outer_tr)),
    )
    inner_oof = pd.DataFrame(
        {
            "patient_id": outer_tr["patient_id"],
            "image_id": outer_tr["image_id"],
            "prediction_id": outer_tr["prediction_id"],
            "inner_fold": inner_fold_ids,
            "raw_prob": raw_prob,
        }
    )

    ev = fit_fold_threshold_train_only(
        fold=0,
        train_df=df,
        outer_splits=outer_splits,
        outer_fold_ids=outer_fold_ids,
        inner_oof_df=inner_oof,
        aggregation="mean",
    )
    assert ev.n_train_images == len(outer_tr)
    assert ev.n_train_breasts == outer_tr["prediction_id"].nunique()
    assert ev.n_train_patients == outer_tr["patient_id"].nunique()
    assert ev.inner_pf1 > 0.9

    verify_threshold_fit_evidence(
        ev,
        train_df=df,
        outer_splits=outer_splits,
        outer_fold_ids=outer_fold_ids,
        inner_oof_df=inner_oof,
    )

    # 異常対照 1: 1 行欠落（OOF 行数不一致）を拒否
    with pytest.raises(ValueError, match="行数"):
        fit_fold_threshold_train_only(
            fold=0,
            train_df=df,
            outer_splits=outer_splits,
            outer_fold_ids=outer_fold_ids,
            inner_oof_df=inner_oof.iloc[:-1],
        )

    # 異常対照 2: 外側検証患者を混入させると拒否
    bad_oof = inner_oof.copy()
    bad_oof.loc[0, "patient_id"] = int(df.iloc[va_idx[0]]["patient_id"])
    with pytest.raises(ValueError, match="混入"):
        fit_fold_threshold_train_only(
            fold=0,
            train_df=df,
            outer_splits=outer_splits,
            outer_fold_ids=outer_fold_ids,
            inner_oof_df=bad_oof,
        )

    # 異常対照 3: 内側 fold で同一患者を複数 fold に跨らせると拒否
    bad_inner = inner_oof.copy()
    first_pid = bad_inner.loc[0, "patient_id"]
    same_p = bad_inner.index[bad_inner["patient_id"] == first_pid].tolist()
    bad_inner.loc[same_p[0], "inner_fold"] = (
        int(str(bad_inner.at[same_p[1], "inner_fold"])) + 1
    ) % 3
    with pytest.raises(ValueError, match="患者"):
        fit_fold_threshold_train_only(
            fold=0,
            train_df=df,
            outer_splits=outer_splits,
            outer_fold_ids=outer_fold_ids,
            inner_oof_df=bad_inner,
        )

    # 異常対照 4: 証跡の閾値改ざんを拒否
    with pytest.raises(ValueError, match="一致しません"):
        verify_threshold_fit_evidence(
            replace(ev, threshold=0.5),
            train_df=df,
            outer_splits=outer_splits,
            outer_fold_ids=outer_fold_ids,
            inner_oof_df=inner_oof,
        )


def test_paired_group_bootstrap_detects_improvement() -> None:
    groups = np.repeat(np.arange(50), 2)
    y = np.tile([1, 0], 50)
    base = np.full(100, 0.1)
    cand = np.where(y == 1, 0.9, 0.05)
    res = paired_group_bootstrap_pf1_diff(groups, y, base, cand, n_resamples=500, seed=7)
    assert res["observed_diff"] > 0.4
    assert res["ci_low"] > 0.3
    assert res["p_improved"] == 1.0


def test_real_dicom_file_decode_monochrome_voi_lut_roi_and_invalid(tmp_path: Path) -> None:
    # P2-5: 実 DICOM ファイル（12bit / 16bit / MONOCHROME1・2 / VOI LUT / 定数画像 / ROI / 不正ファイル）
    grad = np.zeros((120, 100), dtype=np.uint16)
    grad[20:100, 30:80] = np.linspace(100, 4000, 80 * 50, dtype=np.uint16).reshape(80, 50)
    dcm_m2 = _write_synthetic_dicom(
        tmp_path / "m2.dcm", grad, bits_stored=12, photometric="MONOCHROME2"
    )
    dcm_m1 = _write_synthetic_dicom(
        tmp_path / "m1.dcm", grad, bits_stored=12, photometric="MONOCHROME1"
    )
    dcm_voi = _write_synthetic_dicom(
        tmp_path / "voi.dcm", grad, bits_stored=12, window_center=2000, window_width=1000
    )
    dcm_16 = _write_synthetic_dicom(
        tmp_path / "b16.dcm", (grad * 16).astype(np.uint16), bits_stored=16
    )
    dcm_const = _write_synthetic_dicom(
        tmp_path / "const.dcm", np.full((64, 64), 500, dtype=np.uint16)
    )

    spec_full = DicomPrepSpec(image=ImagePrepSpec(size=64, mode="square", jpeg_quality=90))
    spec_roi = DicomPrepSpec(
        image=ImagePrepSpec(size=64, mode="square", jpeg_quality=90),
        crop_breast_roi=True,
        roi_threshold_frac=0.05,
        roi_margin_frac=0.0,
    )
    assert spec_full.cache_id() != spec_roi.cache_id()

    img_m2 = np.asarray(decode_rgb_bytes(dicom_to_jpeg_bytes(dcm_m2, spec_full)))
    img_m1 = np.asarray(decode_rgb_bytes(dicom_to_jpeg_bytes(dcm_m1, spec_full)))
    img_voi = np.asarray(decode_rgb_bytes(dicom_to_jpeg_bytes(dcm_voi, spec_full)))
    img_roi = np.asarray(decode_rgb_bytes(dicom_to_jpeg_bytes(dcm_m2, spec_roi)))
    img_16 = np.asarray(decode_rgb_bytes(dicom_to_jpeg_bytes(dcm_16, spec_full)))
    img_const = np.asarray(decode_rgb_bytes(dicom_to_jpeg_bytes(dcm_const, spec_full)))

    assert img_m2.shape == (64, 64, 3)
    assert img_roi.shape == (64, 64, 3)
    assert img_16.shape == (64, 64, 3)
    # MONOCHROME1 は背景（左上）が明るく、MONOCHROME2 は暗い
    assert img_m2[2, 2, 0] < 30 and img_m1[2, 2, 0] > 225
    # VOI LUT ありはなしとコントラストが異なる
    assert not np.array_equal(img_m2, img_voi)
    # ROI クロップ後は背景黒が減り平均輝度が上がる
    assert float(img_roi.mean()) > float(img_m2.mean())
    # 定数画像（全て 0 に正規化）でも ROI クロップ含め壊れない
    assert img_const.max() <= 5
    assert crop_breast_region(np.zeros((32, 32), dtype=np.uint8)).shape == (32, 32)

    # 不正 DICOM は黙ってスキップせず例外
    bad_dcm = tmp_path / "bad.dcm"
    bad_dcm.write_bytes(b"not a dicom file")
    with pytest.raises((InvalidDicomError, ValueError, OSError)):
        dicom_to_jpeg_bytes(bad_dcm, spec_full)

    # NaN 配列は拒否
    with pytest.raises(ValueError):
        normalize_mammogram_array(np.array([[np.nan, 1.0]], dtype=np.float32))


def test_preprocess_notebook_generation_pins_wheels_and_roi(tmp_path: Path) -> None:
    spec_roi = DicomPrepSpec(crop_breast_roi=True)
    src = write_preprocess_notebook(
        tmp_path / "nb",
        kernel_id="shion5/test-prep-roi",
        title="Test Prep ROI",
        shard_start=0,
        shard_end=2,
        spec=spec_roi,
    )
    assert PINNED_KUMITE_WHEEL["sha256"] in src
    assert spec_roi.cache_id() in src
    assert 'kind="partial"' in src
    assert "runtime_versions" in src


def test_derived_asset_store_register_verify_and_spec_checks(tmp_path: Path) -> None:
    # P1-2: 正本単一導出 + JPEG 形式/解像度厳密検証 + DerivedAssetStore 正式登録・照合
    train_df = pd.DataFrame(
        {
            "patient_id": [1, 2, 3, 4],
            "image_id": [10, 20, 30, 40],
            "laterality": ["L", "L", "R", "R"],
            "cancer": [0, 1, 0, 0],
        }
    )
    test_df = pd.DataFrame(
        {
            "site_id": [2],
            "patient_id": [99],
            "image_id": [999],
            "laterality": ["L"],
            "view": ["CC"],
            "age": [60],
            "implant": [0],
            "machine_id": [21],
            "prediction_id": ["99_L"],
        }
    )
    sub_df = pd.DataFrame({"prediction_id": ["99_L"], "cancer": [0.02]})
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train_df.to_csv(data_dir / "train.csv", index=False)
    test_df.to_csv(data_dir / "test.csv", index=False)
    sub_df.to_csv(data_dir / "sample_submission.csv", index=False)
    csv_hashes = {
        name: file_sha256(data_dir / name)
        for name in ("train.csv", "test.csv", "sample_submission.csv")
    }
    runtime = {"python": "3.13.18", "numpy": "2.0.0"}
    store_root = tmp_path / "store"

    def _stage(tag: str, spec: DicomPrepSpec, payload_fn, drop_last: bool = False) -> Path:
        stage = tmp_path / f"stage_{tag}"
        stage.mkdir()
        rows = train_df.iloc[:-1] if drop_last else train_df
        buckets: dict[int, dict[str, bytes]] = {0: {}, 1: {}}
        for r in rows.itertuples():
            key = f"{r.patient_id}_{r.image_id}.jpg"
            buckets[shard_index(f"{r.patient_id}_{r.image_id}", 2)][key] = payload_fn()
        meta, _ = derive_expected_remote_metadata(
            spec=spec, train_csv_sha256=csv_hashes["train.csv"], remote_runtime=runtime
        )
        for s in (0, 1):
            sp = stage / f"shard_{s:03d}.tar"
            sha = write_deterministic_tar(sp, buckets[s])
            write_shard_manifest(
                stage,
                {f"shard_{s:03d}.tar": ShardRecord(sha, sp.stat().st_size, len(buckets[s]))},
                num_shards=2,
                kind="partial",
                metadata=meta,
                file_name=f"manifest_{s:03d}_{s:03d}.json",
            )
        return stage

    spec_16 = DicomPrepSpec(image=ImagePrepSpec(size=16, mode="square", jpeg_quality=90))
    spec_32 = DicomPrepSpec(image=ImagePrepSpec(size=32, mode="square", jpeg_quality=90))
    spec_16_roi = DicomPrepSpec(
        image=ImagePrepSpec(size=16, mode="square", jpeg_quality=90), crop_breast_roi=True
    )

    # P2-2: interpolation / subsampling 変更で cache_id が変わること
    spec_16_bilin = DicomPrepSpec(
        image=ImagePrepSpec(size=16, mode="square", interpolation="bilinear", jpeg_quality=90)
    )
    assert spec_16.cache_id() != spec_16_bilin.cache_id()
    with pytest.raises(ValueError):
        DicomPrepSpec(roi_threshold_frac=0.0)

    # 異常対照: PNG を .jpg として登録しようとすると拒否
    st_png = _stage("png", spec_16, lambda: _sample_png(100, size=16))
    with pytest.raises(ValueError, match="JPEG"):
        register_shard_cache(
            staging_dir=st_png,
            store_root=store_root,
            partial_manifest_names=["manifest_000_000.json", "manifest_001_001.json"],
            num_shards=2,
            spec=spec_16,
            remote_runtime=runtime,
            data_dir=data_dir,
            expected_csv_hashes=csv_hashes,
        )

    # 異常対照: 16x16 JPEG を 32x32 契約で登録しようとすると拒否
    st_small = _stage("small", spec_32, lambda: _sample_jpeg(100, size=16))
    with pytest.raises(ValueError, match="解像度"):
        register_shard_cache(
            staging_dir=st_small,
            store_root=store_root,
            partial_manifest_names=["manifest_000_000.json", "manifest_001_001.json"],
            num_shards=2,
            spec=spec_32,
            remote_runtime=runtime,
            data_dir=data_dir,
            expected_csv_hashes=csv_hashes,
        )

    # 異常対照: 1 件欠損は拒否
    st_drop = _stage("drop", spec_16, lambda: _sample_jpeg(100, size=16), drop_last=True)
    with pytest.raises(ValueError, match="画像キー集合"):
        register_shard_cache(
            staging_dir=st_drop,
            store_root=store_root,
            partial_manifest_names=["manifest_000_000.json", "manifest_001_001.json"],
            num_shards=2,
            spec=spec_16,
            remote_runtime=runtime,
            data_dir=data_dir,
            expected_csv_hashes=csv_hashes,
        )

    # 正常登録・照合（16x16 契約に 16x16 JPEG）
    st_ok = _stage("ok", spec_16, lambda: _sample_jpeg(100, size=16))
    cache_full = register_shard_cache(
        staging_dir=st_ok,
        store_root=store_root,
        partial_manifest_names=["manifest_000_000.json", "manifest_001_001.json"],
        num_shards=2,
        spec=spec_16,
        remote_runtime=runtime,
        data_dir=data_dir,
        expected_csv_hashes=csv_hashes,
    )
    verified = verify_registered_shard_cache(
        store_root=store_root,
        num_shards=2,
        spec=spec_16,
        remote_runtime=runtime,
        data_dir=data_dir,
        expected_csv_hashes=csv_hashes,
        verify_jpeg_decode=True,
    )
    assert verified.files_dir == cache_full.files_dir

    # ROI 版との同一画像キー集合照合
    st_roi = _stage("roi", spec_16_roi, lambda: _sample_jpeg(150, size=16))
    cache_roi = register_shard_cache(
        staging_dir=st_roi,
        store_root=store_root,
        partial_manifest_names=["manifest_000_000.json", "manifest_001_001.json"],
        num_shards=2,
        spec=spec_16_roi,
        remote_runtime=runtime,
        data_dir=data_dir,
        expected_csv_hashes=csv_hashes,
    )
    verify_same_image_key_set(cache_full, cache_roi)
    with pytest.raises(ValueError, match="異なる cache_id"):
        verify_same_image_key_set(cache_full, cache_full)


def test_selection_plan_and_quality_gates_v3() -> None:
    plan = build_p4_selection_plan({"note": "test"})
    assert plan.score_basis == "pooled"

    comp_dir = Path(__file__).resolve().parent.parent
    policy = load_gate_policy(RunStore(comp_dir))
    assert policy is not None
    assert policy.version == 3
    assert policy.task_family == "vision_binary_imbalanced"
    assert "derived_image_coverage_complete" in policy.required_invariants
    assert "threshold_fit_train_only" in policy.required_invariants


def test_single_class_metrics_json_has_no_nan() -> None:
    """P2-4: 単一クラススライスで NaN ではなく null + reason='single_class' を出力する。"""
    import json

    from metric import compute_metrics

    y = np.array([0, 0, 0, 0], dtype=np.int64)
    p = np.array([0.01, 0.02, 0.03, 0.04], dtype=np.float64)
    d = compute_metrics(y, p).to_dict()
    assert d["roc_auc"] is None
    assert d["pr_auc"] is None
    assert d["reason"] == "single_class"
    assert d["n_positives"] == 0
    raw = json.dumps(d, allow_nan=False)
    assert "NaN" not in raw


def test_inner_oof_csv_roundtrip_and_audit_negative_controls(tmp_path: Path) -> None:
    """P1-3: 内側 OOF CSV の往復精度と独立再監査（改ざん検出）。"""
    from metric import (
        aggregate_strict_prediction_id,
        audit_threshold_inner_oof,
        fit_fold_threshold_train_only,
        write_inner_oof_table,
    )

    train_df = _synthetic_train(n_patients=30, seed=7)
    splits, fold_ids, _ = make_patient_folds(train_df, n_splits=5, seed=7)
    tr_idx, _ = splits[0]
    outer_tr = train_df.iloc[tr_idx].copy().reset_index(drop=True)
    _, inner_fold_ids, _ = make_patient_folds(outer_tr, n_splits=3, seed=107)
    rng = np.random.default_rng(7)
    inner_probs = np.clip(rng.uniform(0.0, 0.2, size=len(outer_tr)), 0.0, 1.0)
    inner_df = pd.DataFrame(
        {
            "patient_id": outer_tr["patient_id"],
            "image_id": outer_tr["image_id"],
            "prediction_id": outer_tr["prediction_id"],
            "inner_fold": inner_fold_ids,
            "raw_prob": inner_probs,
        }
    )
    ev = fit_fold_threshold_train_only(
        fold=0,
        train_df=train_df,
        outer_splits=splits,
        outer_fold_ids=fold_ids,
        inner_oof_df=inner_df,
        aggregation="mean",
    )
    csv_path = write_inner_oof_table(tmp_path / "threshold" / "fold_0_inner_oof.csv", inner_df)

    img_oof = rng.uniform(0.0, 0.2, size=len(train_df)).astype(np.float64)
    _, raw_b = aggregate_strict_prediction_id(
        train_df["prediction_id"].astype(str).to_numpy(),
        img_oof,
        patient_ids=train_df["patient_id"].to_numpy(),
        image_ids=train_df["image_id"].to_numpy(),
        expected_metadata=train_df,
        method="mean",
    )
    b_folds = (
        pd.DataFrame({"prediction_id": train_df["prediction_id"].astype(str), "fold": fold_ids})
        .groupby("prediction_id", sort=True)["fold"]
        .first()
        .to_numpy(dtype=np.int32)
    )
    oof_b = raw_b.copy()
    oof_b[b_folds == 0] = (raw_b[b_folds == 0] >= ev.threshold).astype(np.float64)

    # 正常対照
    audit_threshold_inner_oof(
        ev,
        train_df=train_df,
        outer_splits=splits,
        outer_fold_ids=fold_ids,
        inner_oof_path=csv_path,
        raw_oof_breast=raw_b,
        oof_breast=oof_b,
        breast_fold_ids=b_folds,
    )

    # 異常対照 1: 外側 OOF を 1 件改ざん
    bad_oof = oof_b.copy()
    first_va = int(np.flatnonzero(b_folds == 0)[0])
    bad_oof[first_va] = 1.0 - bad_oof[first_va]
    with pytest.raises(ValueError, match="外側 OOF 二値化結果"):
        audit_threshold_inner_oof(
            ev,
            train_df=train_df,
            outer_splits=splits,
            outer_fold_ids=fold_ids,
            inner_oof_path=csv_path,
            raw_oof_breast=raw_b,
            oof_breast=bad_oof,
            breast_fold_ids=b_folds,
        )

    # 異常対照 2: 内側 OOF CSV の 1 行を改ざん
    tampered_df = inner_df.copy()
    tampered_df.loc[0, "raw_prob"] = 0.999
    bad_csv = write_inner_oof_table(tmp_path / "threshold" / "bad.csv", tampered_df)
    with pytest.raises(ValueError, match="閾値証跡が再計算結果と一致しません"):
        audit_threshold_inner_oof(
            ev,
            train_df=train_df,
            outer_splits=splits,
            outer_fold_ids=fold_ids,
            inner_oof_path=bad_csv,
            raw_oof_breast=raw_b,
            oof_breast=oof_b,
            breast_fold_ids=b_folds,
        )


def test_checkpoint_provenance_and_pretrained_pinning(tmp_path: Path) -> None:
    """P1-4: 事前学習重みピン留めとチェックポイント出所サイドカーの正常・異常対照。"""
    import torch
    from models import (
        PinnedPretrainedModel,
        provenance_path_for,
        resolve_and_verify_pretrained_weights,
        verify_checkpoint_provenance,
        write_checkpoint_with_provenance,
    )

    # 事前学習重みピン留め
    snap = tmp_path / "hub" / "models--timm--dummy_net" / "snapshots" / "rev123"
    snap.mkdir(parents=True)
    w_file = snap / "model.safetensors"
    w_file.write_bytes(b"fake-weights-payload")
    w_sha = file_sha256(w_file)
    registry = {
        "dummy_net": PinnedPretrainedModel(
            backbone="dummy_net",
            repo_id="timm/dummy_net",
            revision="rev123",
            filename="model.safetensors",
            sha256=w_sha,
            hash_origin="local_observed",
        )
    }
    resolved, spec = resolve_and_verify_pretrained_weights(
        "dummy_net", hf_cache_dir=tmp_path / "hub", pinned_registry=registry
    )
    assert resolved == w_file and spec.sha256 == w_sha

    with pytest.raises(KeyError, match="ピン留めされていない"):
        resolve_and_verify_pretrained_weights(
            "unknown_net", hf_cache_dir=tmp_path / "hub", pinned_registry=registry
        )
    w_file.write_bytes(b"tampered-weights")
    with pytest.raises(ValueError, match="SHA-256 が一致しません"):
        resolve_and_verify_pretrained_weights(
            "dummy_net", hf_cache_dir=tmp_path / "hub", pinned_registry=registry
        )

    # チェックポイント出所
    ckpt = tmp_path / "fold_0.pt"
    state = {"w": torch.zeros(2, 2)}
    cfg = {"recipe": "E00", "epochs": 1, "lr": 1e-4}
    write_checkpoint_with_provenance(
        checkpoint_path=ckpt,
        state_dict=state,
        fold_id=0,
        train_patient_ids=np.array([10, 20, 30]),
        recipe="E00",
        backbone="dummy_net",
        config=cfg,
        cache_id="cache_x",
        cache_generation="gen_1",
        pretrained_sha256=w_sha,
    )
    # 正常対照（患者順序が違っても集合同一なら通過）
    verify_checkpoint_provenance(
        checkpoint_path=ckpt,
        expected_fold_id=0,
        expected_train_patient_ids=np.array([30, 10, 20]),
        expected_recipe="E00",
        expected_backbone="dummy_net",
        expected_config=cfg,
        expected_cache_id="cache_x",
        expected_cache_generation="gen_1",
        expected_pretrained_sha256=w_sha,
    )
    # 異常対照: 学習患者集合が異なる
    with pytest.raises(ValueError, match="train_patient_ids_sha256"):
        verify_checkpoint_provenance(
            checkpoint_path=ckpt,
            expected_fold_id=0,
            expected_train_patient_ids=np.array([10, 20, 99]),
            expected_recipe="E00",
            expected_backbone="dummy_net",
            expected_config=cfg,
            expected_cache_id="cache_x",
            expected_cache_generation="gen_1",
            expected_pretrained_sha256=w_sha,
        )
    # 異常対照: fold_id 不一致
    with pytest.raises(ValueError, match="fold_id"):
        verify_checkpoint_provenance(
            checkpoint_path=ckpt,
            expected_fold_id=1,
            expected_train_patient_ids=np.array([10, 20, 30]),
            expected_recipe="E00",
            expected_backbone="dummy_net",
            expected_config=cfg,
            expected_cache_id="cache_x",
            expected_cache_generation="gen_1",
            expected_pretrained_sha256=w_sha,
        )
    # 異常対照: 重み改ざん
    ckpt.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="本体 SHA-256 不一致"):
        verify_checkpoint_provenance(
            checkpoint_path=ckpt,
            expected_fold_id=0,
            expected_train_patient_ids=np.array([10, 20, 30]),
            expected_recipe="E00",
            expected_backbone="dummy_net",
            expected_config=cfg,
            expected_cache_id="cache_x",
            expected_cache_generation="gen_1",
            expected_pretrained_sha256=w_sha,
        )
    # 異常対照: サイドカー欠落
    provenance_path_for(ckpt).unlink()
    with pytest.raises(FileNotFoundError, match="出所証跡がありません"):
        verify_checkpoint_provenance(
            checkpoint_path=ckpt,
            expected_fold_id=0,
            expected_train_patient_ids=np.array([10, 20, 30]),
            expected_recipe="E00",
            expected_backbone="dummy_net",
            expected_config=cfg,
            expected_cache_id="cache_x",
            expected_cache_generation="gen_1",
            expected_pretrained_sha256=w_sha,
        )


def test_export_dicom_parity_and_notebook_guards(tmp_path: Path) -> None:
    """P1-2: 実際の生成済み submit.ipynb を実行して共通 DICOM プローブのパリティを検証する。"""
    import json

    import torch
    from export import AGGREGATION_ORDER, build_inference_source, verify_dicom_export_parity
    from torch import nn

    from kumite.kaggle_notebook import NotebookSpec, write_notebook

    spec = DicomPrepSpec(image=ImagePrepSpec(size=16, mode="square", jpeg_quality=90))
    dcm_dir = tmp_path / "data"
    arr = np.full((16, 16), 1200, dtype=np.uint16)
    for pid, iid, photo in ((1, 10, "MONOCHROME2"), (1, 11, "MONOCHROME1"), (2, 20, "MONOCHROME2")):
        dcm_p = dcm_dir / "test_images" / str(pid) / f"{iid}.dcm"
        dcm_p.parent.mkdir(parents=True, exist_ok=True)
        _write_synthetic_dicom(dcm_p, arr + iid * 50, photometric=photo)
    test_df = pd.DataFrame(
        {
            "patient_id": [1, 1, 2],
            "image_id": [10, 11, 20],
            "laterality": ["L", "L", "R"],
            "prediction_id": ["1_L", "1_L", "2_R"],
        }
    )
    # 故意に逆順の sample_submission で行順序保存を検証
    sub_df = pd.DataFrame({"prediction_id": ["2_R", "1_L"], "cancer": [0.0, 0.0]})

    src = build_inference_source(
        backbone="convnext_tiny.fb_in22k_ft_in1k",
        spec=spec,
        aggregation="max",
        threshold=None,
        model_dataset="shion5/dummy-models",
        model_sha256s={"fold_0.pt": "0" * 64},
    )
    nb_dir = tmp_path / "nb"
    write_notebook(
        nb_dir,
        src,
        NotebookSpec(
            kernel_id="shion5/dummy-submit",
            title="Dummy Submit",
            competition_sources=("rsna-breast-cancer-detection",),
            dataset_sources=("shion5/kumite-wheel", "shion5/dummy-models"),
            kernel_sources=("shion5/kumite-dicom-wheels-cp313",),
            code_file="submit.ipynb",
        ),
    )
    nb_path = nb_dir / "submit.ipynb"

    class _TinyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(3, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.pool(x).flatten(1))

    torch.manual_seed(0)
    models = [_TinyNet().eval(), _TinyNet().eval()]
    report = verify_dicom_export_parity(
        notebook_path=nb_path,
        dicom_dir=dcm_dir,
        test_df=test_df,
        sub_df=sub_df,
        models=models,
        spec=spec,
        aggregation="max",
    )
    assert report["aggregation_order"] == AGGREGATION_ORDER
    assert float(str(report["max_logit_diff"])) == 0.0
    assert float(str(report["max_sub_diff"])) < 1e-6

    # 異常対照 1: Notebook 内の AGGREGATION を改ざんすると拒否
    nb_doc = json.loads(nb_path.read_text(encoding="utf-8"))
    bad_src = src.replace("AGGREGATION = 'max'", "AGGREGATION = 'mean'")
    nb_doc["cells"][0]["source"] = bad_src.splitlines(keepends=True)
    bad_nb = tmp_path / "bad_agg.ipynb"
    bad_nb.write_text(json.dumps(nb_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="AGGREGATION 不一致"):
        verify_dicom_export_parity(
            notebook_path=bad_nb,
            dicom_dir=dcm_dir,
            test_df=test_df,
            sub_df=sub_df,
            models=models,
            spec=spec,
            aggregation="max",
        )

    # 異常対照 2: Notebook 内の正規化定数を改ざんすると Tensor パリティで拒否
    bad_src2 = src.replace("mean=(0.485, 0.456, 0.406)", "mean=(0.5, 0.5, 0.5)")
    nb_doc["cells"][0]["source"] = bad_src2.splitlines(keepends=True)
    bad_nb2 = tmp_path / "bad_norm.ipynb"
    bad_nb2.write_text(json.dumps(nb_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="正規化 Tensor パリティ不一致"):
        verify_dicom_export_parity(
            notebook_path=bad_nb2,
            dicom_dir=dcm_dir,
            test_df=test_df,
            sub_df=sub_df,
            models=models,
            spec=spec,
            aggregation="max",
        )

    # 異常対照 4: Notebook にコンペ固有のローカルモジュール import を混入すると隔離ロードで拒否
    from export import load_notebook_inference_module

    assert "from models import" not in src
    bad_src4 = src.replace(
        "from PIL import Image",
        "from models import build_classifier\nfrom PIL import Image",
    )
    nb_doc["cells"][0]["source"] = bad_src4.splitlines(keepends=True)
    bad_nb4 = tmp_path / "bad_import.ipynb"
    bad_nb4.write_text(json.dumps(nb_doc), encoding="utf-8")
    with pytest.raises(ModuleNotFoundError, match="models"):
        load_notebook_inference_module(bad_nb4)
    # 異常対照 3: Notebook 内の提出行順序を壊すと拒否
    bad_src3 = src.replace("return out", "return out.iloc[::-1].reset_index(drop=True)")
    nb_doc["cells"][0]["source"] = bad_src3.splitlines(keepends=True)
    bad_nb3 = tmp_path / "bad_order.ipynb"
    bad_nb3.write_text(json.dumps(nb_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="prediction_id 順序/集合がローカルと不一致"):
        verify_dicom_export_parity(
            notebook_path=bad_nb3,
            dicom_dir=dcm_dir,
            test_df=test_df,
            sub_df=sub_df,
            models=models,
            spec=spec,
            aggregation="max",
        )


def test_final_selection_overwrite_refused_and_export_derives_parent(tmp_path: Path) -> None:
    """P1-1: 最終選定の上書き拒否・親重み導出と正本ハッシュ不一致の拒否。"""
    import json

    from export import derive_weights_run
    from final_selection import decide_final_adoption, write_final_selection

    from kumite.quality_gates import Selection, SelectionPlan

    p4_plan = SelectionPlan(candidates=("E00", "E01"), tolerance=0.002, score_basis="pooled")
    p4_sel = Selection(
        plan=p4_plan,
        winner="E01",
        scores={"E00": 0.02, "E01": 0.05},
        evidence={"E00": "a" * 64, "E01": "b" * 64},
    )
    dec = decide_final_adoption(
        p4_selection=p4_sel,
        p4_receipt_sha256="c" * 64,
        p6_winner="P6B",
        p6_scores={"P6A": 0.08, "P6B": 0.10},
        p6_selection_mode="verify_selection",
        p6_plan_hash="d" * 64,
        p6_receipt_sha256="e" * 64,
        p6_evidence_sha256={"P6A": "f" * 64, "P6B": "1" * 64},
        p6_deviation_reason=None,
        p6_selection=None,
        required_improvement=0.002,
    )
    assert dec.final_winner == "P6B" and dec.adopted_phase == "p6"
    out = tmp_path / "final_selection.json"
    write_final_selection(out, dec)
    with pytest.raises(FileExistsError, match="上書きしません"):
        write_final_selection(out, dec)

    # 親重み SHA-256 不一致を derive_weights_run が拒否すること
    store = RunStore(tmp_path)
    p6a_dir = store.runs_dir / "P6A"
    p6b_dir = store.runs_dir / "P6B"
    p6a_dir.mkdir(parents=True)
    p6b_dir.mkdir(parents=True)
    oof_p = p6a_dir / "oof_image.npy"
    oof_p.write_bytes(b"oof")
    oof_sha = file_sha256(oof_p)
    p6a_artifacts = {"oof_image.npy": oof_sha}
    for f in range(5):
        fp = p6a_dir / f"fold_{f}.pt"
        fp.write_bytes(f"w{f}".encode())
        p6a_artifacts[f"fold_{f}.pt"] = file_sha256(fp)
    (p6a_dir / "cv_evidence.json").write_text(
        json.dumps({"record": {"run_id": "P6A", "inputs": {}}, "artifacts": p6a_artifacts}),
        encoding="utf-8",
    )
    (p6b_dir / "cv_evidence.json").write_text(
        json.dumps(
            {
                "record": {"run_id": "P6B", "inputs": {"P6A/oof_image.npy": oof_sha}},
                "artifacts": {"oof_image.npy": oof_sha},
            }
        ),
        encoding="utf-8",
    )
    w_run, shas, _, _ = derive_weights_run(store, "P6B")
    assert w_run == "P6A" and len(shas) == 5

    # fold_0.pt を改ざんすると拒否
    (p6a_dir / "fold_0.pt").write_bytes(b"evil")
    with pytest.raises(ValueError, match="正本 CV 証跡と一致しません"):
        derive_weights_run(store, "P6B")


def test_inner_oof_csv_bit_exact_float64_roundtrip(tmp_path: Path) -> None:
    """P1-3: 乱数 float64 および float32→float64 の CSV 往復で 1 ULP もずれないこと。"""
    from metric import load_inner_oof_table, write_inner_oof_table

    rng = np.random.default_rng(123)
    n = 1000
    f64 = rng.random(n, dtype=np.float64)
    f32_as_f64 = rng.random(n, dtype=np.float32).astype(np.float64)
    for label, vals in (("f64", f64), ("f32_as_f64", f32_as_f64)):
        ref = pd.DataFrame(
            {
                "patient_id": np.arange(n, dtype=np.int64),
                "image_id": np.arange(n, dtype=np.int64),
                "prediction_id": [f"{i}_L" for i in range(n)],
                "inner_fold": np.zeros(n, dtype=np.int32),
                "raw_prob": vals,
            }
        )
        p = write_inner_oof_table(tmp_path / f"{label}.csv", ref)
        loaded = load_inner_oof_table(p, reference_df=ref)
        assert np.array_equal(loaded["raw_prob"].to_numpy(dtype=np.float64), vals)


def test_verify_final_selection_dict_negative_controls() -> None:
    """P2-1: final_selection.json の全スコア・rule・キー集合・NaN・型の厳密拒否。"""
    from final_selection import verify_final_selection_dict

    base: dict[str, object] = {
        "schema_version": 1,
        "score_basis": "pooled",
        "metric": "pf1",
        "greater_is_better": True,
        "rule": "P6 > P4 + 0.002",
        "p4_candidates": ["E00", "E01"],
        "p4_winner": "E01",
        "p4_score": 0.05,
        "p4_scores": {"E00": 0.02, "E01": 0.05},
        "p4_receipt_sha256": "a" * 64,
        "p4_evidence_sha256": {"E00": "b" * 64, "E01": "c" * 64},
        "p6_candidates": ["P6A", "P6B"],
        "p6_winner": "P6B",
        "p6_score": 0.10,
        "p6_scores": {"P6A": 0.08, "P6B": 0.10},
        "p6_selection_mode": "verify_selection",
        "p6_plan_hash": "d" * 64,
        "p6_receipt_sha256": "e" * 64,
        "p6_evidence_sha256": {"P6A": "f" * 64, "P6B": "1" * 64},
        "p6_deviation_reason": None,
        "required_improvement": 0.002,
        "observed_improvement": 0.05,
        "final_winner": "P6B",
        "adopted_phase": "p6",
    }
    verify_final_selection_dict(dict(base), base)

    # rule 改ざん
    d = dict(base, rule="tampered")
    with pytest.raises(ValueError, match="rule"):
        verify_final_selection_dict(d, base)

    # 非採用候補スコア改ざん
    d = dict(base, p4_scores={"E00": 0.021, "E01": 0.05})
    with pytest.raises(ValueError, match="p4_scores"):
        verify_final_selection_dict(d, base)

    # NaN スコア
    d = dict(base, p6_score=float("nan"))
    with pytest.raises(ValueError, match="非有限値"):
        verify_final_selection_dict(d, base)

    # 余剰キー / 欠損キー
    d = dict(base, extra_key=123)
    with pytest.raises(ValueError, match="キー集合"):
        verify_final_selection_dict(d, base)

    # bool を float として渡す
    d = dict(base, p4_score=True)
    with pytest.raises(ValueError, match="数値ではありません"):
        verify_final_selection_dict(d, base)


def test_audit_staged_export_rejects_empty_missing_and_tampered(tmp_path: Path) -> None:
    """P1-1: files={}・モデル欠損・重み差し替え（ハッシュ更新含む）・Notebook 改ざんを拒否。"""
    import json

    from export import (
        STAGED_EXPORT_EVIDENCE,
        audit_staged_export,
        extract_notebook_source,
        write_staged_export,
    )
    from final_selection import decide_final_adoption, write_final_selection

    from kumite.experiments import ExperimentRecord, append_record
    from kumite.quality_gates import Selection, SelectionPlan

    store = RunStore(tmp_path)
    p6a_dir = store.runs_dir / "P6A"
    p6b_dir = store.runs_dir / "P6B"
    p6a_dir.mkdir(parents=True)
    p6b_dir.mkdir(parents=True)
    oof_p = p6a_dir / "oof_image.npy"
    oof_p.write_bytes(b"oof-bytes")
    oof_sha = file_sha256(oof_p)
    p6a_artifacts: dict[str, str] = {"oof_image.npy": oof_sha}
    for f in range(5):
        fp = p6a_dir / f"fold_{f}.pt"
        fp.write_bytes(f"weights-fold-{f}".encode())
        p6a_artifacts[f"fold_{f}.pt"] = file_sha256(fp)
    p6a_ev_p = p6a_dir / "cv_evidence.json"
    p6a_ev_p.write_text(
        json.dumps({"record": {"run_id": "P6A", "inputs": {}}, "artifacts": p6a_artifacts}),
        encoding="utf-8",
    )
    p6b_metrics_p = p6b_dir / "metrics.json"
    p6b_metrics_p.write_text(json.dumps({"recipe": "P6B"}), encoding="utf-8")
    p6b_artifacts = {
        "oof_image.npy": oof_sha,
        "metrics.json": file_sha256(p6b_metrics_p),
    }
    p6b_ev_p = p6b_dir / "cv_evidence.json"
    p6b_ev_p.write_text(
        json.dumps(
            {
                "record": {"run_id": "P6B", "inputs": {"P6A/oof_image.npy": oof_sha}},
                "artifacts": p6b_artifacts,
            }
        ),
        encoding="utf-8",
    )
    for rid, arts, inps in (
        ("P6A", {**p6a_artifacts, "cv_evidence.json": file_sha256(p6a_ev_p)}, {}),
        (
            "P6B",
            {**p6b_artifacts, "cv_evidence.json": file_sha256(p6b_ev_p)},
            {"P6A/oof_image.npy": oof_sha},
        ),
    ):
        append_record(
            store.log_path,
            ExperimentRecord(
                competition_id="rsna-breast-cancer-detection",
                run_id=rid,
                metric="pf1",
                greater_is_better=True,
                data_version="v1",
                data_hash="d" * 64,
                split_version="s1",
                split_hash="s" * 64,
                seed=42,
                hypothesis="h",
                changed_one_thing="c",
                model="tf_efficientnetv2_s.in21k_ft_in1k",
                params={},
                fold_scores=[0.1] * 5,
                oof_score=0.1,
                inputs=inps,
                artifacts=arts,
                code_version="test",
            ),
        )

    p4_sel = Selection(
        plan=SelectionPlan(candidates=("E00", "E01"), tolerance=0.002, score_basis="pooled"),
        winner="E01",
        scores={"E00": 0.02, "E01": 0.05},
        evidence={"E00": "a" * 64, "E01": "b" * 64},
    )
    dec = decide_final_adoption(
        p4_selection=p4_sel,
        p4_receipt_sha256="c" * 64,
        p6_winner="P6B",
        p6_scores={"P6A": 0.08, "P6B": 0.10},
        p6_selection_mode="verify_selection",
        p6_plan_hash="d" * 64,
        p6_receipt_sha256="e" * 64,
        p6_evidence_sha256={"P6A": file_sha256(p6a_ev_p), "P6B": file_sha256(p6b_ev_p)},
        p6_deviation_reason=None,
        p6_selection=None,
    )
    fs_path = tmp_path / "final_selection.json"
    write_final_selection(fs_path, dec)

    exp_dir = write_staged_export(
        export_id="exp_ok",
        decision=dec,
        final_selection_path=fs_path,
        cv_store=store,
        exports_root=tmp_path / "exports",
    )
    # 正常対照（パリティ省略時は artifact_integrity_only を返す）
    res = audit_staged_export(
        export_dir=exp_dir,
        decision=dec,
        final_selection_path=fs_path,
        cv_store=store,
        require_parity=False,
    )
    assert res["n_files_verified"] == 8
    assert res["verification_level"] == "artifact_integrity_only"

    # P1-2: 既定 require_parity=True で parity_report=None は拒否
    with pytest.raises(ValueError, match="parity_report がありません"):
        audit_staged_export(
            export_dir=exp_dir, decision=dec, final_selection_path=fs_path, cv_store=store
        )

    ev_path = exp_dir / STAGED_EXPORT_EVIDENCE
    orig_ev = json.loads(ev_path.read_text(encoding="utf-8"))

    # P1-2: notebook_sha256 だけの不完全な parity_report は拒否
    ev_path.write_text(
        json.dumps(
            dict(
                orig_ev,
                parity_report={"notebook_sha256": orig_ev["files"]["notebook/submit.ipynb"]},
            )
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="必須キーが不足"):
        audit_staged_export(
            export_dir=exp_dir, decision=dec, final_selection_path=fs_path, cv_store=store
        )

    # P1-2: 許容誤差超過の parity_report は拒否
    from export import PARITY_TOLERANCE_SPEC

    bad_parity = {
        "notebook_sha256": orig_ev["files"]["notebook/submit.ipynb"],
        "model_sha256": orig_ev["canonical_model_sha256"],
        "probe_kind": "synthetic_uncompressed_monochrome1_2",
        "probe_note": "note",
        "used_notebook_model_loader": True,
        "tolerance_profile": "cpu_fp32",
        "tolerance_spec": PARITY_TOLERANCE_SPEC,
        "n_images": 3,
        "n_breasts": 2,
        "n_models": 5,
        "aggregation": "max",
        "aggregation_order": "model_mean_then_breast_agg",
        "threshold": None,
        "device": "cpu",
        "local_amp_dtype": "torch.float32",
        "export_amp_dtype": "torch.float32",
        "max_logit_diff": 0.0,
        "max_logit_error_ratio": 0.0,
        "max_prob_diff": 0.5,
        "max_prob_error_ratio": 2.5,
        "max_avg_img_diff": 0.0,
        "max_avg_img_error_ratio": 0.0,
        "max_sub_diff": 0.0,
        "max_sub_error_ratio": 0.0,
    }
    ev_path.write_text(json.dumps(dict(orig_ev, parity_report=bad_parity)), encoding="utf-8")
    with pytest.raises(ValueError, match="許容誤差"):
        audit_staged_export(
            export_dir=exp_dir, decision=dec, final_selection_path=fs_path, cv_store=store
        )

    # P1-2: 有効な parity_report なら fully_verified_with_parity
    ok_parity = dict(bad_parity, max_prob_diff=0.0, max_prob_error_ratio=0.0)
    ev_path.write_text(json.dumps(dict(orig_ev, parity_report=ok_parity)), encoding="utf-8")
    res_full = audit_staged_export(
        export_dir=exp_dir, decision=dec, final_selection_path=fs_path, cv_store=store
    )
    assert res_full["verification_level"] == "fully_verified_with_parity"

    # P2-2: 実ディレクトリに余剰ファイル（models/fold_5.pt）があると拒否
    ev_path.write_text(json.dumps(orig_ev), encoding="utf-8")
    extra_f = exp_dir / "models" / "fold_5.pt"
    extra_f.write_bytes(b"rogue")
    with pytest.raises(ValueError, match="実ファイル集合が一致しません"):
        audit_staged_export(
            export_dir=exp_dir,
            decision=dec,
            final_selection_path=fs_path,
            cv_store=store,
            require_parity=False,
        )
    extra_f.unlink()

    # 異常対照 1: files={}
    bad_ev = dict(orig_ev, files={})
    ev_path.write_text(json.dumps(bad_ev), encoding="utf-8")
    with pytest.raises(ValueError, match="必須ファイル集合"):
        audit_staged_export(
            export_dir=exp_dir, decision=dec, final_selection_path=fs_path, cv_store=store
        )

    # 異常対照 2: fold_4.pt を files から削除
    bad_files = dict(orig_ev["files"])
    bad_files.pop("models/fold_4.pt")
    ev_path.write_text(json.dumps(dict(orig_ev, files=bad_files)), encoding="utf-8")
    with pytest.raises(ValueError, match="必須ファイル集合"):
        audit_staged_export(
            export_dir=exp_dir, decision=dec, final_selection_path=fs_path, cv_store=store
        )

    # 異常対照 3: 別の重みを配置し、ev["files"] のハッシュも更新
    ev_path.write_text(json.dumps(orig_ev), encoding="utf-8")
    f0 = exp_dir / "models" / "fold_0.pt"
    orig_f0 = f0.read_bytes()
    f0.write_bytes(b"rogue-weights")
    bad_files = dict(orig_ev["files"])
    bad_files["models/fold_0.pt"] = file_sha256(f0)
    ev_path.write_text(json.dumps(dict(orig_ev, files=bad_files)), encoding="utf-8")
    with pytest.raises(ValueError, match="正本 CV 証跡の SHA-256 と一致しません"):
        audit_staged_export(
            export_dir=exp_dir, decision=dec, final_selection_path=fs_path, cv_store=store
        )
    f0.write_bytes(orig_f0)

    # 異常対照 4: Notebook の集約方式を改ざんし、ev["files"] のハッシュも更新
    nb_p = exp_dir / "notebook" / "submit.ipynb"
    orig_nb = nb_p.read_bytes()
    nb_doc = json.loads(orig_nb.decode("utf-8"))
    nb_src = extract_notebook_source(nb_p).replace("AGGREGATION = 'max'", "AGGREGATION = 'mean'")
    nb_doc["cells"][0]["source"] = nb_src.splitlines(keepends=True)
    nb_p.write_text(json.dumps(nb_doc), encoding="utf-8")
    bad_files = dict(orig_ev["files"])
    bad_files["notebook/submit.ipynb"] = file_sha256(nb_p)
    ev_path.write_text(json.dumps(dict(orig_ev, files=bad_files)), encoding="utf-8")
    with pytest.raises(ValueError, match="再生成結果と一致しません"):
        audit_staged_export(
            export_dir=exp_dir, decision=dec, final_selection_path=fs_path, cv_store=store
        )
    nb_p.write_bytes(orig_nb)


def test_make_assess_oof_inner_oof_allowlist_and_partial_rejection(tmp_path: Path) -> None:
    """P2-2: 非 allowlist の新規 E01-r2 や一部 fold のみ存在する内側 OOF CSV を拒否。"""
    import json

    from experiment import make_assess_oof
    from inputs import LoadedTables
    from metric import (
        aggregate_strict_prediction_id,
        fit_fold_threshold_train_only,
        inner_oof_relpath,
    )

    from kumite.contracts import PinnedAsset
    from kumite.experiments import ExperimentRecord
    from kumite.provenance import array_sha256

    train_df = _synthetic_train(n_patients=30, seed=11)
    splits, fold_ids, _ = make_patient_folds(train_df, n_splits=5, seed=11)
    rng = np.random.default_rng(11)
    img_oof = rng.uniform(0.0, 0.2, size=len(train_df)).astype(np.float64)
    _, raw_b = aggregate_strict_prediction_id(
        train_df["prediction_id"].astype(str).to_numpy(),
        img_oof,
        patient_ids=train_df["patient_id"].to_numpy(),
        image_ids=train_df["image_id"].to_numpy(),
        expected_metadata=train_df,
        method="mean",
    )
    b_folds = (
        pd.DataFrame({"prediction_id": train_df["prediction_id"].astype(str), "fold": fold_ids})
        .groupby("prediction_id", sort=True)["fold"]
        .first()
        .to_numpy(dtype=np.int32)
    )
    oof_b = raw_b.copy()
    evs = []
    for f, (tr_idx, _) in enumerate(splits):
        otr = train_df.iloc[tr_idx].copy().reset_index(drop=True)
        _, inf_ids, _ = make_patient_folds(otr, n_splits=3, seed=111 + f)
        idf = pd.DataFrame(
            {
                "patient_id": otr["patient_id"],
                "image_id": otr["image_id"],
                "prediction_id": otr["prediction_id"],
                "inner_fold": inf_ids,
                "raw_prob": rng.uniform(0.0, 0.2, size=len(otr)),
            }
        )
        ev = fit_fold_threshold_train_only(
            fold=f,
            train_df=train_df,
            outer_splits=splits,
            outer_fold_ids=fold_ids,
            inner_oof_df=idf,
            aggregation="mean",
        )
        evs.append(ev.to_dict())
        oof_b[b_folds == f] = (raw_b[b_folds == f] >= ev.threshold).astype(np.float64)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    np.save(run_dir / "oof_image.npy", img_oof)
    np.save(run_dir / "raw_oof_breast.npy", raw_b)
    np.save(run_dir / "oof_breast.npy", oof_b)
    (run_dir / "metrics.json").write_text(
        json.dumps({"recipe": "E01", "threshold_evidences": evs}), encoding="utf-8"
    )

    data_hash = "x" * 64
    tables = LoadedTables(
        train=train_df,
        test=pd.DataFrame(),
        sample_submission=pd.DataFrame({"prediction_id": ["1_L"], "cancer": [0.0]}),
        data_hash=data_hash,
        pinned_assets=PinnedAsset(
            "t", "u", "v", {"train.csv": "0" * 64}, hash_origin="local_observed"
        ),
    )
    allow = frozenset({("E01", "e" * 64)})
    assess = make_assess_oof(tables, fold_ids, legacy_missing_inner_oof_allowlist=allow)

    def _rec(rid: str, ev_sha: str, extra_arts: dict[str, str]) -> ExperimentRecord:
        return ExperimentRecord(
            competition_id="rsna-breast-cancer-detection",
            run_id=rid,
            metric="pf1",
            greater_is_better=True,
            data_version="v1",
            data_hash=data_hash,
            split_version="s1",
            split_hash=array_sha256(fold_ids),
            seed=42,
            hypothesis="h",
            changed_one_thing="c",
            model="m",
            params={},
            fold_scores=[0.0] * 5,
            oof_score=0.0,
            artifacts={"cv_evidence.json": ev_sha, **extra_arts},
            code_version="test",
        )

    # allowlist 完全一致（0/5 CSV）は通過
    assess(lambda name: run_dir / name, _rec("E01", "e" * 64, {}))

    # 新規 run E01-r2（allowlist 外）は拒否
    with pytest.raises(FileNotFoundError, match="新規 run では必須"):
        assess(lambda name: run_dir / name, _rec("E01-r2", "e" * 64, {}))

    # allowlist 内の E01 でも 2/5 だけ存在する一部欠損は拒否
    partial = {inner_oof_relpath(0): "0" * 64, inner_oof_relpath(1): "1" * 64}
    with pytest.raises(ValueError, match="一部 fold のみ存在"):
        assess(lambda name: run_dir / name, _rec("E01", "e" * 64, partial))


def test_parity_error_ratio_and_cross_field_consistency() -> None:
    """相対誤差込みの正規化誤差判定（P1）と parity_report 項目間整合性（P2）の回帰テスト。"""
    import math

    from export import PARITY_TOLERANCE_SPEC, compute_parity_error, verify_parity_report

    # P1: |0.80 - 0.81| = 0.01 > atol (0.005) だが、0.005 + 0.02 * 0.81 = 0.0212 以内
    diff, ratio = compute_parity_error(np.array([0.80]), np.array([0.81]), rtol=0.02, atol=0.005)
    assert math.isclose(diff, 0.01, rel_tol=1e-12)
    assert ratio < 1.0

    # P1: 相対誤差込みでも超過
    _, bad_ratio = compute_parity_error(np.array([0.80]), np.array([0.85]), rtol=0.02, atol=0.005)
    assert bad_ratio > 1.0

    # P1: 0 付近・atol=0 の境界
    d0, r0 = compute_parity_error(np.array([0.0]), np.array([0.0]), rtol=0.02, atol=0.0)
    assert d0 == 0.0 and r0 == 0.0
    _, r_inf = compute_parity_error(np.array([1e-9]), np.array([0.0]), rtol=0.02, atol=0.0)
    assert math.isinf(r_inf)

    model_shas = {f"fold_{f}.pt": f"{f}" * 64 for f in range(5)}
    base: dict[str, object] = {
        "notebook_sha256": "a" * 64,
        "model_sha256": model_shas,
        "probe_kind": "synthetic_uncompressed_monochrome1_2",
        "probe_note": "note",
        "used_notebook_model_loader": True,
        "tolerance_profile": "cuda_bf16_vs_fp16",
        "tolerance_spec": PARITY_TOLERANCE_SPEC,
        "n_images": 3,
        "n_breasts": 2,
        "n_models": 5,
        "aggregation": "max",
        "aggregation_order": "model_mean_then_breast_agg",
        "threshold": None,
        "device": "cuda",
        "local_amp_dtype": "torch.bfloat16",
        "export_amp_dtype": "torch.float16",
        "max_logit_diff": 0.03,
        "max_logit_error_ratio": 0.5,
        "max_prob_diff": diff,
        "max_prob_error_ratio": ratio,
        "max_avg_img_diff": 0.001,
        "max_avg_img_error_ratio": 0.2,
        "max_sub_diff": 0.001,
        "max_sub_error_ratio": 0.2,
    }
    # atol 超えでも ratio <= 1.0 なら承認
    verify_parity_report(
        dict(base),
        expected_notebook_sha256="a" * 64,
        expected_model_sha256=model_shas,
        expected_aggregation="max",
        expected_threshold=None,
    )
    # ratio > 1.0 は拒否
    with pytest.raises(ValueError, match="許容誤差"):
        verify_parity_report(
            dict(base, max_prob_error_ratio=1.01),
            expected_notebook_sha256="a" * 64,
            expected_model_sha256=model_shas,
            expected_aggregation="max",
            expected_threshold=None,
        )
    # P2: CPU に CUDA プロファイルは拒否
    with pytest.raises(ValueError, match="矛盾"):
        verify_parity_report(
            dict(
                base,
                device="cpu",
                local_amp_dtype="torch.float32",
                export_amp_dtype="torch.float32",
                tolerance_profile="cuda_bf16_vs_fp16",
            ),
            expected_notebook_sha256="a" * 64,
            expected_model_sha256=model_shas,
            expected_aggregation="max",
            expected_threshold=None,
        )
    # P2: n_breasts > n_images は拒否
    with pytest.raises(ValueError, match="n_breasts が n_images を超えています"):
        verify_parity_report(
            dict(base, probe_kind="real_dicom", n_images=1, n_breasts=99),
            expected_notebook_sha256="a" * 64,
            expected_model_sha256=model_shas,
            expected_aggregation="max",
            expected_threshold=None,
        )
    # P2: 合成プローブの固定件数不一致は拒否
    with pytest.raises(ValueError, match="固定契約と一致しません"):
        verify_parity_report(
            dict(base, n_images=4, n_breasts=2),
            expected_notebook_sha256="a" * 64,
            expected_model_sha256=model_shas,
            expected_aggregation="max",
            expected_threshold=None,
        )
    # P2: 未知の probe_kind は拒否
    with pytest.raises(ValueError, match="未知の probe_kind"):
        verify_parity_report(
            dict(base, probe_kind="unknown_probe"),
            expected_notebook_sha256="a" * 64,
            expected_model_sha256=model_shas,
            expected_aggregation="max",
            expected_threshold=None,
        )


def test_codex_pr_fixes_flat_inner_oof_logits_attempt_parent_and_export_source(
    tmp_path: Path,
) -> None:
    """PR #95 Codex 指摘 5 件の回帰テスト。"""
    import json

    import torch
    from experiment import (
        RECIPES,
        build_cv_artifact_contract,
        build_expected_parent_contract,
        logits_to_probs_checked,
        plan_for_recipe,
    )
    from export import build_winner_cv_source_spec
    from metric import inner_oof_relpath, write_inner_oof_table

    from kumite.contracts import validate_artifact_dir
    from kumite.experiments import ExperimentRecord

    # 1. フラットな inner_oof_relpath が allow_nested=False の validate_artifact_dir を通過すること
    stage = tmp_path / "cv_stage"
    stage.mkdir()
    np.save(stage / "oof_image.npy", np.array([0.1, 0.2], dtype=np.float64))
    np.save(stage / "raw_oof_breast.npy", np.array([0.15], dtype=np.float64))
    np.save(stage / "oof_breast.npy", np.array([0.0], dtype=np.float64))
    (stage / "metrics.json").write_text(
        json.dumps(
            {
                "raw_pooled": {"pf1": 0.1},
                "final_pooled": {"pf1": 0.1},
                "fold_scores": [0.1] * 5,
                "recipe": "E01",
            }
        ),
        encoding="utf-8",
    )
    sample_inner = pd.DataFrame(
        {
            "patient_id": [1, 2],
            "image_id": [10, 20],
            "prediction_id": ["1_L", "2_R"],
            "inner_fold": [0, 1],
            "raw_prob": [0.1, 0.2],
        }
    )
    for f in range(5):
        rel = inner_oof_relpath(f)
        assert "/" not in rel
        write_inner_oof_table(stage / rel, sample_inner)
    contract = build_cv_artifact_contract(
        n_images=2, n_breasts=1, save_models=False, save_inner_oof=True
    )
    validated = validate_artifact_dir(stage, contract, allow_nested=False)
    assert inner_oof_relpath(0) in validated

    # 2. sigmoid 前の生ロジット有限性検査（±Inf / NaN を拒否）
    ok = logits_to_probs_checked(torch.tensor([0.0, 2.0, -2.0]), context="test")
    assert ok.shape == (3,) and np.isfinite(ok).all()
    for bad_val in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="sigmoid 前の生ロジット"):
            logits_to_probs_checked(torch.tensor([0.0, bad_val]), context="test")

    # 3. --attempt 付き実行の run_id が SelectionPlan に登録されること
    plan_r2 = plan_for_recipe("E01", run_id="E01-r2", effective_cfg=RECIPES["E01"])
    assert "E01-r2" in plan_r2.candidates
    assert plan_r2.configuration is not None and "E01-r2" in plan_r2.configuration

    # 4. 親 run の期待契約を利用側レシピから構築（E04 に E03 を渡すと拒否）
    def _dummy_rec(rid: str, recipe_key: str) -> ExperimentRecord:
        return ExperimentRecord(
            competition_id="rsna-breast-cancer-detection",
            run_id=rid,
            metric="pf1",
            greater_is_better=True,
            data_version="v1",
            data_hash="d" * 64,
            split_version="sgkf_patient_v1",
            split_hash="s" * 64,
            seed=42,
            hypothesis="h",
            changed_one_thing="c",
            model=RECIPES[recipe_key].backbone,
            params=RECIPES[recipe_key].to_dict(),
            fold_scores=[0.1] * 5,
            oof_score=0.1,
            code_version="test",
        )

    ec_ok = build_expected_parent_contract(
        consumer_recipe="E04",
        parent_record=_dummy_rec("E00", "E00"),
        expected_data_hash="d" * 64,
        expected_split_hash="s" * 64,
    )
    assert ec_ok.data_hash == "d" * 64
    with pytest.raises(ValueError, match="想定親"):
        build_expected_parent_contract(
            consumer_recipe="E04",
            parent_record=_dummy_rec("E03", "E03"),
            expected_data_hash="d" * 64,
            expected_split_hash="s" * 64,
        )

    # 5. build_winner_cv_source_spec が勝者 CV の source/execution をそのまま復元すること
    store = RunStore(tmp_path)
    w_dir = store.runs_dir / "E01"
    w_dir.mkdir(parents=True)
    src_doc = {
        "files": {"uv.lock": "0" * 64},
        "settings": {"recipe": {"recipe": "E01"}},
        "import_roots": ["src"],
        "execution": {"data_hash": "d" * 64, "training": {"recipe": {"recipe": "E01"}}},
    }
    (w_dir / "cv_evidence.json").write_text(
        json.dumps({"source": json.dumps(src_doc)}), encoding="utf-8"
    )
    rebuilt = build_winner_cv_source_spec(store, "E01", expected_data_hash="d" * 64)
    assert rebuilt.files == ("uv.lock",)
    assert rebuilt.execution is not None and rebuilt.execution.data_hash == "d" * 64
    with pytest.raises(ValueError, match="data_hash"):
        build_winner_cv_source_spec(store, "E01", expected_data_hash="e" * 64)
