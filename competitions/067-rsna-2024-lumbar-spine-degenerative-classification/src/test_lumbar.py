"""#067 の正解表・指標・分割のテスト。"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn.metrics
import torch
from analyze import verify_bundle
from cv import Result, check_validation, fallback_prior, hide_validation
from dicom_io import project, to_world
from experiment import BASE_CANDIDATES, BASE_RULE, check_base_document
from folds import assign_folds, check_study_disjoint
from infer import predict_raw
from labels import GROUP_MASKS, LOCATIONS, MISSING, SEVERITIES, Labels
from metric import SAMPLE_WEIGHTS, score, validate_predictions
from pipeline import (
    Tracking,
    boost_spinal,
    classifier_for,
    finalize,
    mirror,
    reweight,
    seeded_classifier,
    shared_pairs,
    transform,
    transform_points,
    window,
)
from routing import (
    AXIAL,
    SAG_T1,
    SAG_T2,
    check_coverage,
    check_series_routing,
    expected_writes,
)

from kumite.checks import check_label_independence, shift_labels
from kumite.contracts import AnalysisInputContract, AnalysisManifest, write_analysis_bundle


def official_score(labels: Labels, probs: np.ndarray) -> float:
    """公式 Notebook の採点手順を pandas と sklearn でそのままたどる参照実装（入力は float64 に揃える）。"""
    probs = np.asarray(probs, dtype=np.float64)
    rows = []
    preds = []
    for i, study in enumerate(labels.study_ids):
        for j, location in enumerate(LOCATIONS):
            grade = labels.grades[i, j]
            if grade == MISSING:
                continue
            row_id = f"{study}_{location}"
            one_hot = [0, 0, 0]
            one_hot[grade] = 1
            rows.append([row_id, *one_hot, SAMPLE_WEIGHTS[grade]])
            preds.append([row_id, *probs[i, j]])
    solution = pd.DataFrame(rows, columns=["row_id", *SEVERITIES, "sample_weight"])
    submission = pd.DataFrame(preds, columns=["row_id", *SEVERITIES])
    solution["study_id"] = solution["row_id"].str.split("_").str[0]
    solution["condition"] = [
        next(c for c in ("spinal", "foraminal", "subarticular") if c in row)
        for row in solution["row_id"]
    ]
    submission["study_id"] = solution["study_id"]
    submission["condition"] = solution["condition"]
    losses = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for condition in ("spinal", "foraminal", "subarticular"):
            index = solution.index[solution["condition"] == condition]
            losses.append(
                sklearn.metrics.log_loss(
                    solution.loc[index, list(SEVERITIES)].to_numpy(),
                    submission.loc[index, list(SEVERITIES)].to_numpy(),
                    sample_weight=solution.loc[index, "sample_weight"].to_numpy(),
                )
            )
        spinal = solution["condition"] == "spinal"
        labels_any = solution[spinal].groupby("study_id")["severe"].max()
        weights_any = solution[spinal].groupby("study_id")["sample_weight"].max()
        preds_any = submission[spinal].groupby("study_id")["severe"].max()
        losses.append(
            sklearn.metrics.log_loss(
                labels_any, preds_any, sample_weight=weights_any, labels=[0, 1]
            )
        )
    return float(np.average(losses, weights=[1, 1, 1, 1.0]))


def random_case(seed: int, n: int = 40, missing: float = 0.05) -> tuple[Labels, np.ndarray]:
    rng = np.random.default_rng(seed)
    grades = rng.choice(3, size=(n, len(LOCATIONS)), p=[0.7, 0.2, 0.1]).astype(np.int8)
    grades[rng.random(grades.shape) < missing] = MISSING
    probs = rng.dirichlet(np.ones(3), size=(n, len(LOCATIONS)))
    return Labels(tuple(range(1000, 1000 + n)), grades), probs


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_score_matches_official_notebook(seed: int) -> None:
    labels, probs = random_case(seed)
    assert score(labels.grades, probs).overall == pytest.approx(
        official_score(labels, probs), abs=1e-12
    )


def test_missing_rows_are_not_scored() -> None:
    labels, probs = random_case(3, missing=0.0)
    grades = labels.grades.copy()
    grades[0, 7] = MISSING
    changed = probs.copy()
    changed[0, 7] = [0.0, 0.0, 1.0] if labels.grades[0, 7] == 0 else [1.0, 0.0, 0.0]
    assert score(grades, probs).overall == score(grades, changed).overall
    assert score(labels.grades, probs).overall != score(labels.grades, changed).overall


def test_folds_are_study_disjoint_and_cover_every_study() -> None:
    labels, _ = random_case(5, n=200)
    folds = assign_folds(labels)
    sizes = check_study_disjoint(labels.study_ids, folds)
    assert sum(sizes["valid_sizes"]) == 200 and min(sizes["valid_sizes"]) > 0


def test_study_disjoint_check_rejects_duplicate_study() -> None:
    labels, _ = random_case(6, n=50)
    folds = assign_folds(labels)
    duplicated = (*labels.study_ids[:-1], labels.study_ids[0])
    with pytest.raises(ValueError, match="重複"):
        check_study_disjoint(duplicated, folds)


def test_fold_prior_does_not_read_validation_labels() -> None:
    labels, _ = random_case(7, n=200, missing=0.0)
    folds = assign_folds(labels)
    valid = folds == 0

    def build(flat: np.ndarray) -> list[np.ndarray]:
        return [fallback_prior(flat.reshape(labels.grades.shape), folds)[valid]]

    flat = labels.grades.ravel()
    hidden = np.repeat(valid, len(LOCATIONS))
    check_label_independence(build, flat, shift_labels(flat, hidden, 3))
    # 異常対照: 学習側のラベルを変えると、検証行の頻度予測は変わる
    with pytest.raises(AssertionError):
        check_label_independence(build, flat, shift_labels(flat, ~hidden, 3))


def test_hide_validation_removes_only_validation_coordinates() -> None:
    world = np.arange(4 * 5 * 3, dtype=float).reshape(4, 5, 3)
    folds = np.array([0, 1, 0, 1])
    hidden = hide_validation(world, folds, 1)
    assert np.isnan(hidden[folds == 1]).all()
    assert np.array_equal(hidden[folds == 0], world[folds == 0])
    assert not np.isnan(world).any()


# ---------------------------------------------------------------- 採点の数値精度


def extreme_case() -> tuple[Labels, np.ndarray]:
    labels, probs = random_case(8, missing=0.0)
    probs[: len(probs) // 2] = np.eye(3)[
        np.random.default_rng(8).integers(0, 3, size=(len(probs) // 2, len(LOCATIONS)))
    ]
    return labels, probs


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_score_rejects_low_precision(dtype: type) -> None:
    labels, probs = extreme_case()
    with pytest.raises(ValueError, match="float64"):
        score(labels.grades, probs.astype(dtype))


def test_score_with_zero_and_one_probabilities_is_finite_and_matches_reference() -> None:
    labels, probs = extreme_case()
    result = score(labels.grades, probs)
    assert np.isfinite(result.overall) and all(np.isfinite(v) for v in result.groups.values())
    assert result.overall == pytest.approx(official_score(labels, probs), abs=1e-9)
    # float32 から float64 に上げた予測は、参照実装と同じ値になる
    widened = probs.astype(np.float32).astype(np.float64)
    widened /= widened.sum(axis=2, keepdims=True)
    assert score(labels.grades, widened).overall == pytest.approx(
        official_score(labels, widened), abs=1e-9
    )


def test_row_sum_check_is_absolute() -> None:
    labels, probs = random_case(9)
    shifted = probs.copy()
    shifted[0, 0] *= 1 + 2e-6
    with pytest.raises(ValueError, match="行和"):
        score(labels.grades, shifted)


# ---------------------------------------------------------------- 重み補正


def expected_weighted_loss(q: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    return float(-(w * q * np.log(p)).sum())


def test_reweight_minimizes_expected_weighted_log_loss() -> None:
    q = np.array([0.80, 0.15, 0.05])
    corrected = reweight(q)
    assert corrected == pytest.approx([0.8 / 1.3, 0.3 / 1.3, 0.2 / 1.3])
    best = expected_weighted_loss(q, corrected, SAMPLE_WEIGHTS)
    rng = np.random.default_rng(0)
    for p in rng.dirichlet(np.ones(3), size=200):
        assert expected_weighted_loss(q, p, SAMPLE_WEIGHTS) >= best - 1e-12
    assert expected_weighted_loss(q, q, SAMPLE_WEIGHTS) > best
    # 異常対照: 重みの順を逆にした補正は、正しい重みの下で損失が増える
    wrong = q * SAMPLE_WEIGHTS[::-1]
    wrong /= wrong.sum()
    assert expected_weighted_loss(q, wrong, SAMPLE_WEIGHTS) > best


# ---------------------------------------------------------------- シリーズの割り当て


SERIES = {
    1: {SAG_T2: [10], SAG_T1: [11], AXIAL: [12, 13]},
    2: {SAG_T2: [20], AXIAL: [22]},  # Sagittal T1 が実データで欠ける
}
COUNTS = {(1, 10): 17, (1, 11): 17, (1, 12): 20, (1, 13): 30, (2, 20): 15, (2, 22): 25}


def routed_ok() -> dict[tuple[int, str, str], tuple[int, ...]]:
    return {
        (1, "spinal", "input"): (10,),
        (1, "foraminal", "input"): (11,),
        (1, "subarticular", "input"): (13,),  # スライス数が多い方
        (2, "spinal", "input"): (20,),
        (2, "subarticular", "input"): (22,),
    }


def test_routing_accepts_expected_assignment_and_counts_real_absence() -> None:
    report = check_series_routing("routed", SERIES, COUNTS, (1, 2), routed_ok())
    assert report["fallback"] == 1
    assert report["fallback_by_group"] == {"spinal": 0, "foraminal": 1, "subarticular": 0}


def test_routing_rejects_empty_assignment() -> None:
    with pytest.raises(ValueError, match="欠けています"):
        check_series_routing("routed", SERIES, COUNTS, (1, 2), {})


def test_routing_rejects_forgotten_axial() -> None:
    actual = routed_ok()
    del actual[(1, "subarticular", "input")]
    with pytest.raises(ValueError, match="欠けています"):
        check_series_routing("routed", SERIES, COUNTS, (1, 2), actual)


def test_routing_rejects_wrong_type_and_unknown_or_extra_series() -> None:
    with pytest.raises(ValueError, match="規則と異なります"):
        check_series_routing(
            "routed", SERIES, COUNTS, (1, 2), {**routed_ok(), (1, "spinal", "input"): (11,)}
        )
    with pytest.raises(ValueError, match="存在しない"):
        check_series_routing(
            "routed", SERIES, COUNTS, (1, 2), {**routed_ok(), (1, "spinal", "input"): (99,)}
        )
    with pytest.raises(ValueError, match="規則にない"):
        check_series_routing(
            "routed", SERIES, COUNTS, (1, 2), {**routed_ok(), (2, "foraminal", "input"): (20,)}
        )
    with pytest.raises(ValueError, match="規則と異なります"):
        check_series_routing(
            "routed", SERIES, COUNTS, (1, 2), {**routed_ok(), (1, "subarticular", "input"): (12,)}
        )


def test_crop_policies_use_locator_and_all_series() -> None:
    crop = {
        (1, "spinal", "locator"): (10,), (1, "spinal", "input"): (10,),
        (1, "foraminal", "locator"): (10,), (1, "foraminal", "input"): (11,),
        (1, "subarticular", "locator"): (10,), (1, "subarticular", "input"): (12, 13),
        (2, "spinal", "locator"): (20,), (2, "spinal", "input"): (20,),
        (2, "subarticular", "locator"): (20,), (2, "subarticular", "input"): (22,),
    }  # fmt: skip
    assert check_series_routing("crop", SERIES, COUNTS, (1, 2), crop)["fallback"] == 1
    every = {
        key: ((10, 11, 12, 13) if key[0] == 1 else (20, 22)) if key[2] == "input" else ids
        for key, ids in crop.items()
    }
    assert check_series_routing("crop_all", SERIES, COUNTS, (1, 2), every)["fallback"] == 1
    with pytest.raises(ValueError, match="規則と異なります"):
        check_series_routing("crop_all", SERIES, COUNTS, (1, 2), crop)


# ---------------------------------------------------------------- 幾何と切り出し


def test_world_projection_round_trip() -> None:
    geometry = np.array(
        [[1, 10.0, -5.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.5, 0.8, 320, 400],
         [2, 14.0, -5.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.5, 0.8, 320, 400]]
    )  # fmt: skip
    point = to_world(geometry, 1, 120.0, 75.0)
    distance, x, y = project(geometry, point)
    assert distance == pytest.approx([4.0, 0.0])
    assert (x[1], y[1]) == pytest.approx((120.0, 75.0))


def test_window_pads_outside_with_zeros() -> None:
    pixels = np.full((3, 384, 384), 7, dtype=np.uint8)
    out = window(pixels, np.array([0, 2]), 2.0, 383.0, 8)
    assert out.shape == (2, 8, 8)
    # 中心 (2, 383)・一辺 8 → 列 -2..5、行 379..386。画像内は列 0..5・行 379..383
    assert (out[:, :, :2] == 0).all() and (out[:, 5:, :] == 0).all() and (out[:, :5, 2:] == 7).all()


def test_rejects_unnormalized_or_invalid_predictions() -> None:
    labels, probs = random_case(4)
    with pytest.raises(ValueError, match="行和"):
        score(labels.grades, probs * 0.9)
    broken = probs.copy()
    broken[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        score(labels.grades, broken)
    with pytest.raises(ValueError, match="形状"):
        score(labels.grades, probs[:, :-1])


def test_localizer_targets_follow_augmentation() -> None:
    """拡張で画像を動かしたとき、目標点の写像が輝点の移動先と一致する（異常対照: 写像しない点はずれる）。"""
    pixels = np.zeros((4, 1, 384, 384), dtype=np.uint8)
    points = np.array([[100.0, 60.0], [300.0, 200.0], [192.0, 192.0], [50.0, 330.0]])
    for b, (x, y) in enumerate(points):
        pixels[b, 0, int(y) - 2 : int(y) + 3, int(x) - 2 : int(x) + 3] = 255
    generator = torch.Generator().manual_seed(3)
    images, theta = transform(pixels, 384, 1.0, True, generator)
    moved = transform_points(torch.from_numpy(points).float()[:, None], theta).cpu().numpy()[:, 0]
    for b in range(4):
        found = np.unravel_index(int(images[b, 0].argmax()), (384, 384))
        assert abs(found[1] - moved[b, 0]) < 4 and abs(found[0] - moved[b, 1]) < 4
    assert np.abs(moved - points).max() > 4


def test_mirror_swaps_sides_and_pairs_labels() -> None:
    """反転は左右の目印を入れ替え、2 回で元に戻る。左右共有の学習データは右のラベルを反転画像に付ける。"""
    x = np.zeros((1, 16, 8, 8), dtype=np.uint8)
    x[0, 0, 2, 1] = 255  # 先頭スライス（患者の右）・画像の左に目印
    for group, moved in (("foraminal", (15, 2, 1)), ("subarticular", (0, 2, 6))):
        flipped = mirror(group, x)
        assert flipped[(0, *moved)] == 255 and flipped[0, 0, 2, 1] == 0
        assert np.array_equal(mirror(group, flipped), x)
    y = np.array([[0, 2]])
    xs, ys = shared_pairs("subarticular", x, y)
    assert xs.shape[0] == 2 and ys.tolist() == [[0], [2]]
    assert np.array_equal(xs[1], mirror("subarticular", x)[0])
    with pytest.raises(ValueError):
        mirror("spinal", x)


def test_boost_spinal_changes_only_the_max_level() -> None:
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(3), size=(4, len(LOCATIONS)))
    boosted = boost_spinal(probs, 1.25)
    validate_predictions(boosted, 4)
    spinal = np.flatnonzero(GROUP_MASKS["spinal"])
    for i in range(4):
        top = spinal[probs[i, spinal, 2].argmax()]
        changed = np.flatnonzero(np.abs(boosted[i] - probs[i]).sum(-1) > 0)
        assert changed.tolist() == [top]
        assert boosted[i, top, 2] > probs[i, top, 2]
    assert np.array_equal(boost_spinal(probs, 1.0), probs)


# ---------------------------------------------------------------- 再現性・補正前検査・ベース選定・網羅性


def _same_state(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_seeded_classifier_does_not_depend_on_prior_random_state() -> None:
    first = seeded_classifier(7, "spinal", 5, None, crop=True)
    torch.rand(1000)
    np.random.rand(1000)
    seeded_classifier(8, "foraminal", 16, None, crop=True)  # 別のモデルを先に作っても
    again = seeded_classifier(7, "spinal", 5, None, crop=True)
    assert _same_state(first, again)
    assert not _same_state(first, seeded_classifier(8, "spinal", 5, None, crop=True))


def test_classifier_without_seed_depends_on_prior_random_state() -> None:
    """異常対照: seed を設定しないで作ると、直前の乱数消費で出力層の初期値が変わる（E00・E02 の旧順序）。"""
    torch.manual_seed(7)
    first = classifier_for("spinal", 5, None, crop=True)
    torch.manual_seed(7)
    torch.rand(1000)
    second = classifier_for("spinal", 5, None, crop=True)
    assert not torch.equal(first.head.weight, second.head.weight)


def test_finalize_checks_raw_before_reweighting() -> None:
    raw = np.full((2, len(LOCATIONS), 3), 1 / 3)
    raw[0, 0] = [0.4, 0.3, 0.1]  # 行和 0.8
    validate_predictions(reweight(raw), 2)  # 異常対照: 補正後は正常な確率に見える
    with pytest.raises(ValueError):
        finalize(raw, reweight_probs=True, spinal_boost=1.0)
    with pytest.raises(ValueError):
        finalize(raw, reweight_probs=False, spinal_boost=1.25)


def _base_document() -> tuple[dict[str, object], dict[str, float], dict[str, str]]:
    scores = {"E00": 0.74, "E01": 0.651, "E02": 0.6584}
    evidence = {r: f"{i}" * 64 for i, r in enumerate(BASE_CANDIDATES)}
    document: dict[str, object] = {
        "rule": BASE_RULE,
        "scores": dict(scores),
        "choice": "E01",
        "cv_evidence_sha256": dict(evidence),
    }
    return document, scores, evidence


def test_base_document_is_verified_from_rescored_oof() -> None:
    document, scores, evidence = _base_document()
    assert check_base_document(document, scores, evidence) == "E01"
    # 許容差 0.003 以内なら優先順の早い候補
    near = {"E00": 0.74, "E01": 0.6529, "E02": 0.6510}
    assert check_base_document({**document, "scores": near}, near, evidence) == "E01"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"choice": "E02"}, "規則の勝者"),
        ({"scores": {"E00": 0.74, "E01": 0.651}}, "候補"),
        ({"scores": {"E00": 0.74, "E01": 0.651, "E02": 0.6}}, "再採点"),
        ({"cv_evidence_sha256": {"E00": "f" * 64, "E01": "1" * 64, "E02": "2" * 64}}, "証跡"),
        ({"rule": "最小値"}, "規則"),
        ({"extra": 1}, "項目"),
    ],
)
def test_base_document_rejects_tampering(change: dict[str, object], message: str) -> None:
    document, scores, evidence = _base_document()
    with pytest.raises(ValueError, match=message):
        check_base_document({**document, **change}, scores, evidence)


def test_coverage_counts_writes_not_values() -> None:
    expected = expected_writes("routed", SERIES, COUNTS, [1, 2])
    assert expected.sum() == 25 + 15  # study 2 は Sagittal T1 が無く foraminal 10 部位が頻度予測
    writes = expected.astype(int)
    assert check_coverage(expected, writes, 1)["fallback"] == 10
    missed = writes.copy()
    missed[0, 0] = 0  # 書き込み忘れ（確率は頻度予測のまま残る）
    with pytest.raises(ValueError, match="1 回でない"):
        check_coverage(expected, missed, 1)
    twice = writes.copy()
    twice[1, 0] = 2
    with pytest.raises(ValueError, match="1 回でない"):
        check_coverage(expected, twice, 1)
    leaked = writes.copy()
    leaked[~expected] = 1
    with pytest.raises(ValueError, match="頻度予測"):
        check_coverage(expected, leaked, 1)
    assert check_coverage(expected, writes * 5, 5)["times"] == 5  # Kaggle 推論は fold 数ぶん


class _Volumes:
    def series(self, study: int, series: int) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros((1, 1, 1), np.uint8), np.zeros((1, 1))


def _read_crop(track: Tracking, study: int, skip: tuple[int, str, str] | None = None) -> None:
    for (s, group, role), ids in CROP_OK.items():
        if s != study or (s, group, role) == skip:
            continue
        for sid in ids:
            track.read((s, group, role), s, sid)


CROP_OK = {
    (1, "spinal", "locator"): (10,), (1, "spinal", "input"): (10,),
    (1, "foraminal", "locator"): (10,), (1, "foraminal", "input"): (11,),
    (1, "subarticular", "locator"): (10,), (1, "subarticular", "input"): (12, 13),
    (2, "spinal", "locator"): (20,), (2, "spinal", "input"): (20,),
    (2, "subarticular", "locator"): (20,), (2, "subarticular", "input"): (22,),
}  # fmt: skip


def _validation_case(skip: tuple[int, str, str] | None) -> tuple[Result, Tracking]:
    """study 1 は fold 0、study 2 は fold 1。fold 1 の学習では study 1 を全部読む。"""
    track = Tracking(_Volumes())
    track.scope = "f1/train"
    _read_crop(track, 1)
    track.scope = "f0/valid"
    _read_crop(track, 1, skip)
    track.scope = "f1/valid"
    _read_crop(track, 2)
    result = Result(np.zeros((2, len(LOCATIONS), 3)), {})
    result.valid_scopes = {0: "f0/valid", 1: "f1/valid"}
    result.writes = expected_writes("crop", SERIES, COUNTS, [1, 2]).astype(int)
    return result, track


def test_validation_check_accepts_complete_reads() -> None:
    result, track = _validation_case(None)
    report = check_validation(result, "crop", SERIES, COUNTS, [1, 2], np.array([0, 1]), track)
    assert report["coverage"] == {"predicted": 40, "fallback": 10, "times": 1}


def test_validation_check_rejects_read_skipped_only_in_validation() -> None:
    skip = (1, "subarticular", "input")
    result, track = _validation_case(skip)
    # 異常対照: 範囲を区別せず全工程の読み込みをまとめると、学習側の読み込みで欠落が隠れる
    merged: dict[tuple[int, str, str], tuple[int, ...]] = {}
    for (_, key), ids in track.reads.items():
        merged[key] = tuple(dict.fromkeys(merged.get(key, ()) + tuple(ids)))
    check_series_routing("crop", SERIES, COUNTS, (1, 2), merged)
    with pytest.raises(ValueError, match="欠けています"):
        check_validation(result, "crop", SERIES, COUNTS, [1, 2], np.array([0, 1]), track)


@pytest.mark.parametrize(
    ("recipe", "series", "states"),
    [
        # Sagittal T2 が全 study で欠ける: 局所化器の入力が 0 件（Axial T2 はあっても位置を決められない）
        (
            {"mode": "crop", "policy": "crop", "share_sides": False},
            {3: {AXIAL: [32]}, 4: {AXIAL: [42]}},
            ["f0/localizer", "f1/localizer"],
        ),
        # 全条件群で対象シリーズが無い: どの条件群も入力が 0 件
        ({"mode": "whole", "policy": "routed"}, {3: {}, 4: {}}, ["f0/spinal", "f1/spinal"]),
    ],
)
def test_inference_without_any_target_series_returns_prior(
    recipe: dict[str, object], series: dict[int, dict[str, list[int]]], states: list[str]
) -> None:
    counts = {(s, sid): 20 for s, kinds in series.items() for ids in kinds.values() for sid in ids}
    fallback = np.full((len(LOCATIONS), 3), 1 / 3)
    # 空の state はロードすると strict で失敗するので、推論を飛ばさなければここで落ちる
    raw, writes, n_folds = predict_raw(
        recipe, {key: {} for key in states}, [3, 4], series, counts, Tracking(_Volumes()), fallback
    )
    expected = expected_writes(str(recipe["policy"]), series, counts, [3, 4])
    assert not expected.any()
    assert check_coverage(expected, writes, n_folds) == {"predicted": 0, "fallback": 50, "times": 2}
    np.testing.assert_array_equal(raw, np.broadcast_to(fallback, raw.shape))


def _contract() -> AnalysisInputContract:
    digest = "0" * 64
    return {
        "analysis_id": "067-final",
        "competition_id": "067",
        "input_runs": {"cv:E00": {"oof.npy": digest}, "cv:E01": {"oof.npy": digest}},
        "code_files": {"src/analyze.py": digest, "src/metric.py": digest},
        "parameters": {"runs": ["E00", "E01"]},
        "external_outputs": {"outputs/late.csv": digest},
    }


@pytest.mark.parametrize(
    ("field", "key"),
    [
        ("code_files", "src/metric.py"),
        ("input_runs", "cv:E01"),
        ("external_outputs", "outputs/late.csv"),
    ],
)
def test_analysis_verify_rejects_manifest_missing_an_input(
    tmp_path: Path, field: str, key: str
) -> None:
    saved = _contract()
    entries = dict(saved[field])
    del entries[key]
    saved[field] = entries
    path = write_analysis_bundle(tmp_path / "a.json", AnalysisManifest(**saved, results={"x": 1}))
    recomputed: list[bool] = []

    def recompute(_: AnalysisManifest) -> dict[str, object]:
        recomputed.append(True)
        return {"x": 1}  # 結果は一致するので、欠落は入力契約の照合でしか見つからない

    with pytest.raises(ValueError, match="分析入力契約が期待値と一致しません"):
        verify_bundle(path, _contract(), recompute)
    assert not recomputed
