"""`kumite.ct_volume` の決定論性と、#065 の既存実装との同値性を確かめる。

#065 の `src/ct_prep.py` は証跡（公開済み解析 manifest の `code_files`）のために
変更できないので、共通基盤へ移さず残している。両者が同じ結果を出すことをここで示し、
将来 #065 を移行するときの根拠にする。
"""

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kumite.ct_volume import (
    apply_ct_window_to_u8,
    count_duplicate_z,
    file_order_relation,
    parse_dicom_file_number,
    sample_slice_indices,
    validate_cranial_caudal_z,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CT_PREP_065 = (
    REPO_ROOT / "competitions" / "065-rsna-2022-cervical-spine-fracture-detection" / "src"
) / "ct_prep.py"


def _load_065_module() -> Any:
    """#065 の `ct_prep.py` を、そのコンペの src を import パスに足さずに読み込む。"""
    spec = importlib.util.spec_from_file_location("ct_prep_065_for_test", CT_PREP_065)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"#065 の ct_prep.py を読み込めません: {CT_PREP_065}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_sample_slice_indices_is_deterministic_and_bounded() -> None:
    for total in (1, 2, 7, 64, 129, 1065):
        for k in (1, 2, 16, 64):
            got = sample_slice_indices(total, k)
            assert len(got) == k
            assert all(0 <= i < total for i in got)
            assert got == sample_slice_indices(total, k)
            assert got == sorted(got)


@pytest.mark.parametrize(("total", "k"), [(0, 4), (-1, 4), (10, 0), (10, -3)])
def test_sample_slice_indices_rejects_bad_sizes(total: int, k: int) -> None:
    with pytest.raises(ValueError):
        sample_slice_indices(total, k)


def test_sample_slice_indices_matches_065() -> None:
    legacy = _load_065_module()
    for total in (1, 3, 31, 64, 200, 1065):
        for k in (1, 8, 32, 64, 96):
            assert sample_slice_indices(total, k) == legacy.sample_slice_indices(total, k)


def test_window_matches_065_for_the_bone_window() -> None:
    """#065 と同じウィンドウ設定なら、1 ビットも違わないこと。"""
    legacy = _load_065_module()
    rng = np.random.default_rng(0)
    pixels = rng.integers(-1200, 3000, size=(32, 48)).astype(np.int16)

    for slope, intercept, photometric in [
        (1.0, 0.0, "MONOCHROME2"),
        (1.0, -1024.0, "MONOCHROME2"),
        (2.0, -1000.0, "MONOCHROME1"),
    ]:
        mine = apply_ct_window_to_u8(
            pixels,
            rescale_slope=slope,
            rescale_intercept=intercept,
            window_center=500.0,
            window_width=2000.0,
            photometric_interpretation=photometric,
        )
        theirs = legacy.apply_ct_window_to_u8(
            pixels,
            rescale_slope=slope,
            rescale_intercept=intercept,
            window_center=500.0,
            window_width=2000.0,
            photometric_interpretation=photometric,
        )
        assert np.array_equal(mine, theirs)


def test_window_maps_the_range_to_the_full_u8_span() -> None:
    """ウィンドウの下端・中心・上端が 0 / 約 128 / 255 に写ること。"""
    center, width = 50.0, 400.0
    low, high = center - width / 2, center + width / 2
    pixels = np.array([[low, center, high], [low - 500, high + 500, center]], dtype=np.float32)
    got = apply_ct_window_to_u8(pixels, window_center=center, window_width=width)
    assert got[0, 0] == 0
    assert got[0, 2] == 255
    assert 126 <= got[0, 1] <= 129
    assert got[1, 0] == 0  # 窓の外は飽和する
    assert got[1, 1] == 255


def test_window_inverts_for_monochrome1() -> None:
    pixels = np.array([[0.0, 100.0]], dtype=np.float32)
    normal = apply_ct_window_to_u8(pixels, window_center=50.0, window_width=400.0)
    inverted = apply_ct_window_to_u8(
        pixels,
        window_center=50.0,
        window_width=400.0,
        photometric_interpretation="MONOCHROME1",
    )
    assert np.array_equal(inverted, 255 - normal)


@pytest.mark.parametrize(
    ("window_center", "window_width"),
    [
        (math.nan, 400.0),
        (50.0, 0.0),
        (50.0, -400.0),
        (50.0, math.inf),
    ],
)
def test_window_rejects_bad_settings(window_center: float, window_width: float) -> None:
    pixels = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="ウィンドウ設定が不正です"):
        apply_ct_window_to_u8(pixels, window_center=window_center, window_width=window_width)


def test_window_rejects_non_finite_pixels_and_rescale() -> None:
    with pytest.raises(ValueError, match="NaN/Inf"):
        apply_ct_window_to_u8(
            np.array([[0.0, math.nan]], dtype=np.float32), window_center=50.0, window_width=400.0
        )
    with pytest.raises(ValueError, match="2D CT 画素配列が必要です"):
        apply_ct_window_to_u8(np.zeros((2, 2, 2)), window_center=50.0, window_width=400.0)
    with pytest.raises(ValueError, match="非有限です"):
        apply_ct_window_to_u8(
            np.zeros((2, 2), dtype=np.float32),
            rescale_slope=math.nan,
            window_center=50.0,
            window_width=400.0,
        )


def test_cranial_caudal_validation() -> None:
    assert validate_cranial_caudal_z([10.0, 5.0, 5.0, -3.0], context="t") == [10.0, 5.0, 5.0, -3.0]
    with pytest.raises(ValueError, match="頭側->尾側"):
        validate_cranial_caudal_z([1.0, 2.0], context="t")
    with pytest.raises(ValueError, match="数値ではありません"):
        validate_cranial_caudal_z([True, 1.0], context="t")
    with pytest.raises(ValueError, match="非有限です"):
        validate_cranial_caudal_z([math.inf, 1.0], context="t")


def test_cranial_caudal_validation_matches_065() -> None:
    legacy = _load_065_module()
    good: list[object] = [10.0, 5.0, 5.0, -3.0]
    assert validate_cranial_caudal_z(good, context="t") == legacy.validate_cranial_caudal_z(
        good, context="t"
    )
    for bad in ([1.0, 2.0], [True, 1.0], [math.nan]):
        with pytest.raises(ValueError):
            validate_cranial_caudal_z(list(bad), context="t")
        with pytest.raises(ValueError):
            legacy.validate_cranial_caudal_z(list(bad), context="t")


def test_file_order_relation_and_duplicates() -> None:
    assert file_order_relation([1, 2, 3]) == "forward"
    assert file_order_relation([3, 2, 1]) == "reversed"
    assert file_order_relation([1, 3, 2]) == "non_monotone"
    assert count_duplicate_z([3.0, 3.0, 2.0, 2.0, 2.0]) == 3
    assert count_duplicate_z([3.0, 2.0, 1.0]) == 0


def test_parse_dicom_file_number() -> None:
    assert parse_dicom_file_number(Path("123.dcm")) == 123
    with pytest.raises(ValueError, match="整数ではありません"):
        parse_dicom_file_number(Path("slice-a.dcm"))
