"""データ・指標・分割・描画・リーク検査の単体テスト（正常対照と異常対照）。"""

from __future__ import annotations

import json
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import analyze
import balance
import download
import models
import numpy as np
import pytest
import requests
from data import (
    Dataset,
    Drawings,
    content_digest,
    parse_drawings,
    read_submission,
    take,
    write_submission,
)
from metric import average, check_probabilities, map3, row_ap3, top_classes
from models import CommonConfig, FoldInputs, RecipeConfig, fit, make_inputs
from pipeline import (
    check_fold_inputs,
    check_input_label_independent,
    check_render_row_local,
    check_train_state_validation_independent,
    prepare_fold,
)
from render import RESAMPLED_POINTS, build_sequences, render_images, resample_strokes
from split import Repeat, build_repeats, training_rows, verify_drawing_groups_disjoint
from synthetic import N_CLASSES, make_texts

COMMON = CommonConfig(
    seed=0, samples_seen=192, batch_size=32, checkpoints=2, lr=1e-3, weight_decay=0.01,
    warmup_share=0.2, image_size=32, max_points=16,
)  # fmt: skip
IMAGE = RecipeConfig("I", "", "", "image", per_class=40)
ORDER = RecipeConfig("O", "", "", "image", per_class=40, image_mode="order")
SEQUENCE = RecipeConfig("S", "", "", "sequence", per_class=40)
RASTER = RecipeConfig("R", "", "", "raster", per_class=40)


@pytest.fixture(scope="module")
def data() -> Dataset:
    texts, label = make_texts(800, seed=1)
    test_texts, _ = make_texts(20, seed=2)
    test_texts[:3] = texts[:3]  # test と同じ絵を学習側に混ぜる
    train, test = parse_drawings(texts), parse_drawings(test_texts)
    rng = np.random.default_rng(0)
    n = len(texts)
    return Dataset(
        train=train,
        label=label.astype(np.int16),
        recognized=rng.random(n) < 0.9,
        country=np.zeros(n, np.int16),
        timestamp=np.arange(n, dtype=np.int64),
        key_id=np.arange(n, dtype=np.int64) + 1000,
        digest=content_digest(train),
        test=test,
        test_country=np.zeros(len(test), np.int16),
        test_key_id=np.arange(len(test), dtype=np.int64),
        test_digest=content_digest(test),
        classes=tuple(f"class {i}" for i in range(N_CLASSES)),
        countries=("JP",),
        data_hash="0" * 64,
        root=Path(),
        cache_files=Path(),
    )


@pytest.fixture(scope="module")
def repeats(data: Dataset) -> list[Repeat]:
    return build_repeats(
        data.label, data.digest, data.key_id, data.test_digest, N_CLASSES,
        valid_per_class=4, inner_per_class=1,
    )  # fmt: skip


# --- 解析 ---


def test_parser_matches_json(data: Dataset) -> None:
    texts, _ = make_texts(50, seed=3)
    texts += ["[[[0], [255]]]", "[[[1,2],[3,4]],[[5],[6]]]"]
    got = parse_drawings(texts)
    for i, text in enumerate(texts):
        expected = [
            (x, y, int(j == len(xs) - 1))
            for xs, ys in json.loads(text)
            for j, (x, y) in enumerate(zip(xs, ys, strict=True))
        ]
        assert got.points[got.offsets[i] : got.offsets[i + 1]].tolist() == [
            list(e) for e in expected
        ]


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        "[[]]",
        "[[[1, 2], [3]]]",
        "[[[1], [3, 4]]]",
        "[[[1, 2]]]",
        "[[[1], [2], [3]]]",
        "[[[256], [0]]]",
        "[[[-1], [0]]]",
        "[[[1.5], [0]]]",
        "[[[1], [2]]",
        "[[[1], [2]]]]",
        "[[[1,], [2]]]",
        "[[[], []]]",
        "",
    ],
)
def test_parser_rejects_malformed(text: str) -> None:
    good = "[[[1], [2]]]"
    with pytest.raises(ValueError, match="1 行目"):
        parse_drawings([good, text, good])


def test_digest_depends_only_on_content() -> None:
    a, b, c = "[[[1, 2], [3, 4]]]", "[[[1,2],[3,4]]]", "[[[1], [3]], [[2], [4]]]"
    digest = content_digest(parse_drawings([a, b, c]))
    assert digest[0] == digest[1]
    assert digest[0] != digest[2]  # 座標が同じでも、線の区切りが違えば別の絵


# --- 指標 ---


def test_map3_by_hand() -> None:
    label = np.array([0, 1, 2, 3])
    top = np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2]])
    assert row_ap3(label, top).tolist() == pytest.approx([1.0, 0.5, 1 / 3, 0.0])


def test_top_classes_breaks_ties_by_index() -> None:
    prob = np.array([[0.2, 0.4, 0.4, 0.0], [0.25, 0.25, 0.25, 0.25]], np.float32)
    assert top_classes(prob).tolist() == [[1, 2, 0], [0, 1, 2]]
    assert map3(np.array([2, 3]), prob) == pytest.approx(0.25)


def test_metric_rejects_repeated_candidate() -> None:
    with pytest.raises(ValueError, match="2 回以上"):
        row_ap3(np.array([0]), np.array([[0, 0, 1]]))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.1, 1.1, 0.9])
def test_probability_check_rejects_bad_values(bad: float) -> None:
    prob = np.full((3, 4), 0.25, np.float32)
    check_probabilities(prob, 3, 4)
    prob[1, 2] = bad
    with pytest.raises(ValueError):
        check_probabilities(prob, 3, 4)


def test_average_rejects_errors_that_cancel_out() -> None:
    """平均すると正しい確率に見える異常値を、平均の前に拒否する。"""
    parts = [
        np.array([row], np.float32)
        for row in ([1.2, -0.2, 0, 0], [-0.2, 1.2, 0, 0], [0.5, 0.5, 0, 0])
    ]
    check_probabilities(np.mean(parts, axis=0, dtype=np.float64).astype(np.float32), 1, 4)
    with pytest.raises(ValueError, match="範囲外"):
        average(parts)
    assert average([parts[2], parts[2]]).tolist() == [[0.5, 0.5, 0, 0]]


@pytest.mark.parametrize(
    "bad",
    [
        np.array([[1.00001, 0, 0, 0]], np.float32),  # クリップすると 1 に戻る大きさ
        np.array([[-0.00001, 1, 0, 0]], np.float32),
        np.array([[np.nan, 1, 0, 0]], np.float32),
        np.array([[0.5, 0.4, 0, 0]], np.float32),
        np.array([[0.5, 0.5, 0, 0]], np.float64),
        np.array([[0.5, 0.5, 0]], np.float32),
        np.array([[0.5, 0.5, 0, 0]] * 2, np.float32),
        np.array([0.5, 0.5, 0, 0], np.float32),  # そのまま足すと形が合ってしまう
    ],
    ids=["above1", "below0", "nan", "sum", "dtype", "classes", "rows", "ndim"],
)
def test_average_checks_every_part(bad: np.ndarray) -> None:
    good = np.array([[0.5, 0.5, 0, 0]], np.float32)
    with pytest.raises(ValueError):
        average([good, bad])


def test_map3_refuses_nan() -> None:
    prob = np.array([[np.nan, 0.5, 0.5, 0.0]], np.float32)
    assert top_classes(prob).shape == (1, 3)  # 順位だけなら作れてしまう
    with pytest.raises(ValueError, match="NaN"):
        map3(np.array([1]), prob)


# --- 分割 ---


def test_split_is_disjoint_and_nested(data: Dataset, repeats: list[Repeat]) -> None:
    verify_drawing_groups_disjoint(repeats, data.digest, data.test_digest)
    for r in repeats:
        assert np.bincount(data.label[r.valid]).tolist() == [4] * N_CLASSES
        small, large = (
            training_rows(r, data.label, data.recognized, N_CLASSES, n, False) for n in (20, 100)
        )
        assert set(small) < set(large)
        good = training_rows(r, data.label, data.recognized, N_CLASSES, 100, True)
        assert data.recognized[good].all()
        assert np.bincount(data.label[good]).tolist() == [100] * N_CLASSES


def test_same_drawing_in_two_classes_shares_a_zone(data: Dataset) -> None:
    """別のクラスに同じ絵があっても、同じ区画に入る（クラスごとに乱数で振ると壊れる性質）。"""
    digest = data.digest.copy()
    first, second = np.flatnonzero(data.label == 0), np.flatnonzero(data.label == 1)
    digest[second] = digest[first]
    split = build_repeats(
        data.label, digest, data.key_id, data.test_digest, N_CLASSES,
        valid_per_class=4, inner_per_class=1,
    )  # fmt: skip
    verify_drawing_groups_disjoint(split, digest, data.test_digest)


@pytest.mark.parametrize("target", ["valid", "inner", "pool", "test"])
def test_split_check_detects_shared_drawing(
    data: Dataset, repeats: list[Repeat], target: str
) -> None:
    digest, test_digest = data.digest.copy(), data.test_digest.copy()
    source = digest[repeats[0].pool[0]]
    if target == "test":
        test_digest[-1] = source
    else:
        digest[getattr(repeats[1], target)[0]] = source
    with pytest.raises(ValueError, match="複数の区画"):
        verify_drawing_groups_disjoint(repeats, digest, test_digest)


def test_split_rejects_small_class(data: Dataset) -> None:
    with pytest.raises(ValueError, match="行しかなく"):
        build_repeats(
            data.label, data.digest, data.key_id, data.test_digest, N_CLASSES,
            valid_per_class=500, inner_per_class=1,
        )  # fmt: skip


# --- 描画 ---


def test_render_simple_shapes() -> None:
    dot, line, corner = "[[[128], [128]]]", "[[[0, 255], [0, 0]]]", "[[[255, 255], [0, 255]]]"
    image = render_images(parse_drawings([dot, line, corner]), np.arange(3), 64, "shape")
    assert image.shape == (3, 3, 64, 64)
    ys, xs = np.nonzero(image[0, 0])
    assert abs(ys.mean() - 31.6) < 1 and abs(xs.mean() - 31.6) < 1 and 1 <= len(ys) <= 9
    assert set(np.nonzero(image[1, 0])[0]) <= {1, 2, 3}  # 上端の横線
    assert set(np.nonzero(image[2, 0])[1]) <= {60, 61, 62}  # 右端の縦線
    assert (image[:, 0] == image[:, 1]).all() and (image[:, 0] == image[:, 2]).all()


def test_order_channels() -> None:
    text = "[[[0, 255], [0, 0]], [[0, 255], [255, 255]]]"  # 上の線 → 下の線、どちらも左から右
    drawings = parse_drawings([text])
    order = render_images(drawings, np.array([0]), 64, "order")[0]
    shape = render_images(drawings, np.array([0]), 64, "shape")[0]
    assert (order[0] == shape[0]).all()
    assert order[1, 2, 30] == 255 and order[1, 61, 30] == round(255 * 0.25)
    assert order[2, 2, 3] > order[2, 2, 30] > order[2, 2, 60] > 0


def test_sequence_features_and_truncation() -> None:
    drawings = parse_drawings(["[[[0, 255], [0, 0]], [[51], [255]]]"])
    x, n = build_sequences(drawings, np.array([0]), 4)
    assert n.tolist() == [3]
    assert x[0].tolist() == pytest.approx(
        np.array([[0, 0, 0, 0, 0], [1, 0, 1, 0, 1], [0.2, 1, -0.8, 1, 1], [0] * 5]), abs=1e-6
    )
    x, n = build_sequences(drawings, np.array([0]), 2)
    assert n.tolist() == [2] and x.shape == (1, 2, 5)


def test_resample_places_points_evenly() -> None:
    drawings = parse_drawings(["[[[0, 10, 30], [0, 0, 0]], [[51], [255]]]"])  # 長さ 30 の線と点
    x, n = resample_strokes(drawings, np.array([0]))
    assert n.tolist() == [7]  # 0, 6, ..., 30 の 6 点 + 1 点
    assert (x[0, :7, 0] * 255).tolist() == pytest.approx([0, 6, 12, 18, 24, 30, 51], abs=1e-4)
    assert x[0, :7, 2].tolist() == [1, 1, 1, 1, 1, 1, 0]
    assert x[0, :7, 4].tolist() == [0, 0, 0, 0, 0, 0, 1]
    assert x[0, :7, 5].tolist() == pytest.approx([0, 0.2, 0.4, 0.6, 0.8, 1, 0])
    assert x[0, :7, 6].tolist() == [1, 0, 0, 0, 0, 0, 1]
    assert not x[0, 7:].any()


def test_resample_fits_long_and_fragmented_drawings() -> None:
    zigzag = json.dumps([[[0, 255] * 40, [0, 255] * 40], [[7], [9]]])
    dots = json.dumps([[[i % 256], [i // 256]] for i in range(300)])
    x, n = resample_strokes(parse_drawings([zigzag, dots]), np.arange(2))
    assert 250 <= n[0] <= RESAMPLED_POINTS and n[1] == RESAMPLED_POINTS
    assert x[0, n[0] - 1, 4] == 1  # 間隔を広げて最後の線まで入る
    assert np.isfinite(x).all() and np.abs(x).max() <= 1


def test_raster_grid_averages_points_in_a_cell() -> None:
    import torch

    values = torch.tensor([[1.0], [3.0], [5.0]])
    total, count = models._sum_by_index(  # pyright: ignore[reportPrivateUsage]
        values, torch.tensor([2, 2, 0]), 4
    )
    assert total[:, 0].tolist() == [5, 0, 4, 0] and count[:, 0].tolist() == [1, 0, 2, 0]


# --- 後処理 ---


def test_balance_equalizes_top1_counts() -> None:
    """片寄った予測を直す。もともと均等なら何も変えない。"""
    rng = np.random.default_rng(0)
    label = np.repeat(np.arange(4), 100)
    logit = rng.normal(size=(400, 4)) + 2 * np.eye(4)[label]
    biased = logit + np.array([1.5, 0, 0, 0])

    def softmax(z: np.ndarray) -> np.ndarray:
        e = np.exp(z)
        return (e / e.sum(1, keepdims=True)).astype(np.float32)

    prob = softmax(biased)
    before, after = top_classes(prob), top_classes(prob * balance.class_coefficients(prob))
    assert np.bincount(before[:, 0]).max() > 130
    assert np.abs(np.bincount(after[:, 0], minlength=4) - 100).max() <= 5
    assert row_ap3(label, after).mean() > row_ap3(label, before).mean()
    even = np.eye(4, dtype=np.float32)[label]
    assert (balance.class_coefficients(even) == 1).all()
    with pytest.raises(ValueError, match="NaN"):
        balance.class_coefficients(np.full((4, 4), np.nan, np.float32))


def _reference_coefficients(prob: np.ndarray, iterations: int) -> np.ndarray:
    """1 位の公開コードの手順を、毎回全行を数え直して書いたもの。"""
    n, k = prob.shape

    def counts(c: np.ndarray) -> np.ndarray:
        return np.bincount((prob * c).argmax(1), minlength=k)

    def score(c: np.ndarray) -> float:
        return float(np.minimum(counts(c), n / k).sum())

    coef, alpha = np.ones(k), 0.01
    last = score(coef)
    while alpha >= 0.0001:
        best, best_score, current = coef.copy(), score(coef), coef.copy()
        for _ in range(iterations):
            current[counts(current).argmax()] -= alpha
            if score(current) > best_score:
                best, best_score = current.copy(), score(current)
        coef = best
        if best_score <= last:
            alpha *= 0.5
        last = best_score
    return coef


def test_balance_matches_published_procedure() -> None:
    """係数は確率に掛ける。引くと 2・3 位の小さい確率の順位が壊れる（P6 で一度そう誤った）。"""
    rng = np.random.default_rng(3)
    logit = 3 * rng.normal(size=(300, 6)) + np.array([1.5, 0.5, 0, 0, 0, -0.5])
    prob = np.exp(logit)
    prob = (prob / prob.sum(1, keepdims=True)).astype(np.float32)
    expected = _reference_coefficients(prob.astype(np.float64), 60)
    coef = balance.class_coefficients(prob, 60)
    np.testing.assert_allclose(coef, expected, atol=1e-12)
    assert (top_classes(prob * coef) != top_classes(prob - (1 - coef))).any()


def test_confusion_counts_does_not_overflow_int16() -> None:
    label = np.array([339, 339, 0], np.int16)
    counts = analyze.confusion_counts(label, np.array([338, 338, 339]), 340)
    assert counts[339, 338] == 2 and counts[0, 339] == 1 and counts.sum() == 3


# --- リーク検査 ---


@pytest.mark.parametrize("recipe", [IMAGE, ORDER, SEQUENCE, RASTER], ids=lambda r: r.name)
def test_invariants_pass(data: Dataset, repeats: list[Repeat], recipe: RecipeConfig) -> None:
    rows = repeats[0].valid
    check_input_label_independent(data, rows, recipe, COMMON)
    check_render_row_local(data.train, rows, recipe, COMMON)
    check_train_state_validation_independent(data, repeats, recipe)


@pytest.mark.parametrize("field", ["label", "recognized", "country", "timestamp", "key_id"])
def test_input_check_detects_metadata(data: Dataset, repeats: list[Repeat], field: str) -> None:
    def leaky(ds: Dataset, rows: np.ndarray) -> tuple[np.ndarray, ...]:
        (image,) = make_inputs(ds.train, rows, IMAGE, COMMON)
        image = image.astype(np.float64)
        image[:, 0, 0, 0] = getattr(ds, field)[rows]
        return (image,)

    with pytest.raises(ValueError, match=field):
        check_input_label_independent(data, repeats[0].valid, IMAGE, COMMON, leaky)


def _batch_mean(d: Drawings, rows: np.ndarray, r: RecipeConfig, c: CommonConfig) -> Any:
    (image,) = make_inputs(d, rows, r, c)
    return (image - image.mean(axis=0),)


def _previous_row(d: Drawings, rows: np.ndarray, r: RecipeConfig, c: CommonConfig) -> Any:
    (image,) = make_inputs(d, rows, r, c)
    return (np.maximum(image, np.roll(image, 1, axis=0)),)


def _position(d: Drawings, rows: np.ndarray, r: RecipeConfig, c: CommonConfig) -> Any:
    (image,) = make_inputs(d, rows, r, c)
    image[:, 0, 0, 0] = np.arange(len(image)) % 251
    return (image,)


def _constant(d: Drawings, rows: np.ndarray, r: RecipeConfig, c: CommonConfig) -> Any:
    return (np.zeros((len(rows), 3, 4, 4)),)


@pytest.mark.parametrize("make", [_batch_mean, _previous_row, _position, _constant])
def test_locality_check_detects_dependence(data: Dataset, repeats: list[Repeat], make: Any) -> None:
    with pytest.raises(ValueError):
        check_render_row_local(data.train, repeats[0].valid, IMAGE, COMMON, make)


def test_state_check_detects_outside_dependence(data: Dataset, repeats: list[Repeat]) -> None:
    def valid_in_training(ds: Dataset, r: Repeat, recipe: RecipeConfig) -> FoldInputs:
        base = prepare_fold(ds, r, recipe)
        rows = np.concatenate([base.train_rows, r.valid])
        return FoldInputs(rows, ds.label[rows], base.inner_rows, base.inner_label)

    def valid_as_inner(ds: Dataset, r: Repeat, recipe: RecipeConfig) -> FoldInputs:
        base = prepare_fold(ds, r, recipe)
        return FoldInputs(base.train_rows, base.train_label, r.valid, ds.label[r.valid])

    def global_class_counts(ds: Dataset, r: Repeat, recipe: RecipeConfig) -> FoldInputs:
        # 行の集合も件数も正しいまま、並び順だけが全体のクラス件数に依存する
        base = prepare_fold(ds, r, recipe)
        rows = np.roll(base.train_rows, np.bincount(ds.label).argmin())
        return FoldInputs(rows, ds.label[rows], base.inner_rows, base.inner_label)

    uneven = replace(data, label=data.label.copy())
    uneven.label[repeats[1].valid[:2]] = 3  # クラス 0 の件数を最少にする（壊すと最多に変わる）
    for prepare, reason in (
        (valid_in_training, "学習プール以外"),
        (valid_as_inner, "内側 holdout が"),
        (global_class_counts, "依存しています"),
    ):
        with pytest.raises(ValueError, match=reason):
            check_train_state_validation_independent(uneven, repeats, IMAGE, prepare)


@pytest.mark.parametrize("zone", ["pool", "inner", "valid"])
def test_state_check_detects_rows_of_another_repeat(
    data: Dataset, repeats: list[Repeat], zone: str
) -> None:
    """他の組の行を同じラベルの行と差し替える（ラベルも件数も指紋の独立性も変わらない混入）。"""

    def borrow(ds: Dataset, r: Repeat, recipe: RecipeConfig) -> FoldInputs:
        base = prepare_fold(ds, r, recipe)
        other = getattr(repeats[1] if r is repeats[0] else repeats[0], zone)
        rows = base.train_rows.copy()
        rows[0] = other[data.label[other] == 0][0]
        return FoldInputs(rows, ds.label[rows], base.inner_rows, base.inner_label)

    first = prepare_fold(data, repeats[0], IMAGE).train_rows[0]
    assert data.label[first] == 0
    with pytest.raises(ValueError, match="学習プール以外"):
        check_train_state_validation_independent(data, repeats, IMAGE, borrow)


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("own_valid", "学習プール以外"),
        ("own_inner", "学習プール以外"),
        ("repeated", "2 回"),
        ("negative", "範囲外"),
        ("too_large", "範囲外"),
        ("dtype", "dtype"),
        ("count", "学習件数"),
        ("unrecognized", "未認識"),
        ("train_label", "学習のラベル"),
        ("inner_label", "内側のラベル"),
        ("inner_order", "内側 holdout が"),
        ("inner_other", "内側 holdout が"),
    ],
)
def test_fold_inputs_are_checked(
    data: Dataset, repeats: list[Repeat], damage: str, reason: str
) -> None:
    recipe = replace(IMAGE, only_recognized=True)
    r = repeats[0]
    good = prepare_fold(data, r, recipe)
    check_fold_inputs(data, r, recipe, good)
    rows, inner = good.train_rows.copy(), good.inner_rows.copy()
    if damage == "own_valid":
        rows[0] = r.valid[0]
    elif damage == "own_inner":
        rows[0] = r.inner[0]
    elif damage == "repeated":
        rows[0] = rows[1]
    elif damage == "negative":
        rows[0] -= len(data.label)  # 負の添字でも同じ行を読めてしまう
    elif damage == "too_large":
        rows[0] = len(data.label)
    elif damage == "dtype":
        rows = rows.astype(np.int32)
    elif damage == "count":
        rows = rows[1:]
    elif damage == "unrecognized":
        rows[0] = r.pool[(data.label[r.pool] == 0) & ~data.recognized[r.pool]][0]
    elif damage == "inner_order":
        inner = inner[::-1].copy()
    elif damage == "inner_other":
        inner = repeats[1].inner
    broken = replace(good, train_rows=rows, inner_rows=inner)
    if damage in ("train_label", "inner_label"):
        label = getattr(good, damage).copy()
        label[0] += 1
        broken = replace(good, **{damage: label})
    elif damage not in ("too_large", "dtype"):
        broken = replace(broken, train_label=data.label[rows], inner_label=data.label[inner])
    with pytest.raises(ValueError, match=reason):
        check_fold_inputs(data, r, recipe, broken)


def test_checkpoint_selection_refuses_nan(
    data: Dataset, repeats: list[Repeat], monkeypatch: pytest.MonkeyPatch
) -> None:
    """学習損失は正常で、推論だけが NaN を返す場合も、checkpoint を選ぶ前に止まる。"""
    import torch

    forward = models._forward  # pyright: ignore[reportPrivateUsage]

    def broken(model: Any, inputs: Any, where: Any) -> Any:
        out = forward(model, inputs, where)
        return out if model.training else torch.full_like(out, torch.nan)

    monkeypatch.setattr(models, "_forward", broken)
    with pytest.raises(ValueError, match="確率に NaN"):
        fit(prepare_fold(data, repeats[0], IMAGE), data.train, IMAGE, COMMON, N_CLASSES, seed=0)


def test_trained_weights_ignore_validation_rows(
    data: Dataset, repeats: list[Repeat], monkeypatch: pytest.MonkeyPatch
) -> None:
    """外側検証の点列とラベルを壊しても、学習後の重みと checkpoint の選択が 1 ビットも変わらない。"""
    import torch

    monkeypatch.setattr(models, "device", lambda: torch.device("cpu"))
    outside = np.ones(len(data.label), bool)
    outside[repeats[0].pool] = outside[repeats[0].inner] = False
    points = data.train.points.copy()
    owner = np.repeat(np.arange(len(data.label)), np.diff(data.train.offsets))
    points[outside[owner], :2] = 255 - points[outside[owner], :2]
    broken = replace(
        data,
        train=Drawings(points, data.train.offsets),
        label=np.where(outside, 0, data.label).astype(np.int16),
    )
    results = [
        fit(prepare_fold(d, repeats[0], IMAGE), d.train, IMAGE, COMMON, N_CLASSES, seed=0)
        for d in (data, broken)
    ]
    (a, info_a), (b, info_b) = results
    assert info_a == info_b
    assert all(
        torch.equal(x, y)
        for x, y in zip(a.state_dict().values(), b.state_dict().values(), strict=True)
    )


def test_take_keeps_drawings(data: Dataset) -> None:
    rows = np.array([5, 2, 9])
    part = take(data.train, rows)
    assert (content_digest(part) == data.digest[rows]).all()


# --- 提出 ---


def test_submission_round_trip_and_rejections(tmp_path: Path) -> None:
    classes = ("The Eiffel Tower", "airplane", "hot dog", "cat")
    keys = np.array([11, 12])
    top = np.array([[0, 2, 1], [3, 1, 0]])
    path = tmp_path / "s.csv"
    write_submission(path, keys, top, classes)
    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[1] == "11,The_Eiffel_Tower hot_dog airplane"
    assert (read_submission(path, keys, classes) == top).all()
    for old, new in (
        ("11,", "13,"),
        ("hot_dog airplane", "hot_dog"),
        ("hot_dog airplane", "hot_dog hot_dog"),
        ("hot_dog", "hot dog"),
        ("hot_dog", "dog"),
        ("key_id,word", "key_id,words"),
    ):
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        with pytest.raises(ValueError):
            read_submission(path, keys, classes)


# --- 取得 ---


def test_download_selects_only_simplified() -> None:
    assert download.is_wanted("train_simplified/cat.csv")
    assert download.is_wanted("sample_submission.csv")
    assert not download.is_wanted("train_raw/cat.csv")
    assert not download.is_wanted("test_raw.csv")


def test_fetch_unzips_file_saved_with_the_same_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """zip が .csv という名前で保存されても、展開で自分自身を壊さない。サイズ違いは拒否する。"""
    monkeypatch.setattr(download, "DATA_DIR", tmp_path)

    def save(_comp: str, name: str, path: str, **_: object) -> None:
        with zipfile.ZipFile(Path(path) / Path(name).name, "w") as zf:
            zf.writestr(Path(name).name, "abc")

    api = SimpleNamespace(competition_download_file=save)
    download.fetch(api, "train_simplified/cat.csv", 3)
    assert (tmp_path / "train_simplified" / "cat.csv").read_text() == "abc"
    with pytest.raises(ValueError, match="サイズ"):
        download.fetch(api, "train_simplified/dog.csv", 4)


def test_retry_only_for_temporary_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    monkeypatch.setattr(download.time, "sleep", waits.append)

    def failing(codes: list[int]) -> Any:
        def call() -> str:
            if codes:
                response = requests.Response()
                response.status_code = codes.pop(0)
                raise requests.HTTPError(response=response)
            return "ok"

        return call

    assert download.with_retry("x", failing([429, 503])) == "ok"
    assert waits == [30, 60]
    with pytest.raises(requests.HTTPError):
        download.with_retry("x", failing([404]))
    assert len(waits) == 2
