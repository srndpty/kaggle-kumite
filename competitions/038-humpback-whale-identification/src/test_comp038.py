"""部品のテスト。検査ごとに、正常な入力が通ることと、違反を再現した入力を拒否することを確かめる。"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import open_id
import pytest
import torch
import torch.nn.functional as F
from data import NEW_WHALE, perceptual_hash, read_submission, write_submission
from models import CommonConfig, Embedder, Head, RecipeConfig, augment
from PIL import Image
from pipeline import (
    check_fold_inputs,
    check_query_row_local,
    check_similarity,
    check_train_state_validation_independent,
    prepare_fold,
    rank_fold,
)
from split import (
    NOT_QUERY,
    Fold,
    assign_query_folds,
    build_folds,
    check_gallery,
    photo_groups,
    similar_pairs,
)
from split import verify_folds as verify

N_IDS = 60
SHARE = 0.27629
SOFTMAX = RecipeConfig("E00", "", "", "softmax")
NEGATIVE = RecipeConfig("E02", "", "", "arcface", use_new_whale=True)
COMMON = CommonConfig(
    seed=0, epochs=1, batch_size=4, lr=1e-3, head_lr_scale=1.0, weight_decay=0.0, warmup_share=0.1,
    embedding=8, scale=30.0, margin=0.3, new_per_batch=2, new_cosine=0.4, backbone="",
    weights_repo="", weights_revision="", weights_sha256="",
)  # fmt: skip


def _sha(label: np.ndarray) -> np.ndarray:
    """すべて違うファイルとみなすときの SHA-256 の代わり。"""
    return np.arange(len(label)).astype(str)


@pytest.fixture(scope="module")
def label() -> np.ndarray:
    rng = np.random.default_rng(1)
    counts = np.r_[np.ones(20, int), rng.integers(2, 12, N_IDS - 20)]
    known = np.repeat(np.arange(N_IDS), counts)
    return rng.permutation(np.r_[known, np.full(200, N_IDS)]).astype(np.int64)


@pytest.fixture(scope="module")
def group(label: np.ndarray) -> np.ndarray:
    """個体 30〜33 の最初の 2 枚と、new_whale の最初の 2 枚を同じ写真とする。"""
    pairs = [np.flatnonzero(label == i)[:2] for i in (30, 31, 32, 33, N_IDS)]
    return photo_groups(np.array([[a, b, 0, 1.0] for a, b in pairs]), label, N_IDS, _sha(label))


@pytest.fixture(scope="module")
def folds(label: np.ndarray, group: np.ndarray) -> tuple[Fold, ...]:
    return build_folds(label, group, N_IDS, _sha(label), unknown_share=SHARE)


# --- 分割 ---


def test_split_matches_unknown_share(
    label: np.ndarray, group: np.ndarray, folds: tuple[Fold, ...]
) -> None:
    truth = label[np.concatenate([f.query for f in folds])]
    assert (truth == N_IDS).mean() == pytest.approx(SHARE, abs=0.01)
    # 2 グループ以上ある個体の画像は、すべて 1 回ずつクエリになる
    groups = [len(np.unique(group[label == i])) for i in range(N_IDS)]
    eligible = np.isin(label, np.flatnonzero(np.array(groups) >= 2))
    assert (truth < N_IDS).sum() == eligible.sum()
    for fold in folds:
        assert (label[fold.inner] == N_IDS).mean() == pytest.approx(SHARE, abs=0.01)
    assert verify(folds, label, group, N_IDS, _sha(label))["folds"] == 5


def test_split_is_deterministic(label: np.ndarray, group: np.ndarray) -> None:
    sha = _sha(label)
    first, again = (build_folds(label, group, N_IDS, sha, unknown_share=SHARE) for _ in range(2))
    other = build_folds(label, group, N_IDS, sha, unknown_share=SHARE, seed=7)
    assert all(np.array_equal(a.query, b.query) for a, b in zip(first, again, strict=True))
    assert not all(np.array_equal(a.query, b.query) for a, b in zip(first, other, strict=True))


def test_conflicting_photo_is_never_a_query(label: np.ndarray) -> None:
    group = np.arange(len(label))
    a, b = np.flatnonzero(label == 40)[0], np.flatnonzero(label == N_IDS)[0]
    group[b] = group[a]
    fold = assign_query_folds(label, group, N_IDS, n_folds=5, unknown_share=SHARE, seed=0)
    assert fold[a] == fold[b] == NOT_QUERY


def test_photo_groups_need_same_id_for_bursts() -> None:
    label = np.array([0, 0, 1, 1, 2, 3])
    pairs = np.array([[0, 1, 3, 0.93], [1, 2, 3, 0.93], [2, 3, 3, 0.5], [4, 5, 6, 0.99]])
    group = photo_groups(pairs, label, 3, _sha(label))
    assert group[0] == group[1] != group[2]
    assert group[2] != group[3]
    assert group[4] == group[5]  # 同じ写真なら、ID が違ってもまとめる


def test_identical_files_are_always_grouped() -> None:
    """単色の画像は相関を計算できない。小画像が同じ組と、SHA-256 が同じ行は、それでもまとめる。"""
    thumb = np.stack([np.full((4, 8), v, np.uint8) for v in (7, 7, 90, 90, 200)])
    phash, label = np.zeros(5, np.uint64), np.array([0, 1, 2, 3, 4])
    pairs = similar_pairs(phash, thumb)
    assert {(int(i), int(j)) for i, j in pairs[:, :2]} == {(0, 1), (2, 3)}
    nothing = np.empty((0, 4))
    group = photo_groups(nothing, label, 5, np.array(["a", "b", "c", "a", "b"]))
    assert group[0] == group[3] != group[1] == group[4]
    assert group[2] not in (group[0], group[1])
    assert len(np.unique(photo_groups(nothing, label, 5, _sha(label)))) == 5


def test_similar_pairs_without_any_candidate() -> None:
    """候補が無いのは正常な入力。空の一覧を返し、そのままグループ分けに渡せる。"""
    phash = np.array([0, 2**64 - 1], dtype=np.uint64)
    for thumb in (
        np.zeros((2, 4, 4), np.uint8),
        np.random.default_rng(0).integers(0, 256, (2, 4, 4), dtype=np.uint8),
    ):
        pairs = similar_pairs(phash, thumb)
        assert pairs.shape == (0, 4)
        label = np.array([0, 1])
        assert len(np.unique(photo_groups(pairs, label, 2, _sha(label)))) == 2


def test_similar_pairs_when_only_some_blocks_have_candidates() -> None:
    thumb = np.random.default_rng(0).integers(0, 256, (6, 4, 4), dtype=np.uint8)
    thumb[3] = thumb[2]
    phash = np.array([0, 0xFFFF, 0xFFFF0000, 0xFFFF0000, 2**48 - 2**32, 2**64 - 2**48], np.uint64)
    whole = similar_pairs(phash, thumb)
    assert whole[:, :2].tolist() == [[2, 3]] and whole[0, 2] == 0
    assert whole[0, 3] == 1
    for block in (1, 2, 4):  # 候補の無いブロックが前・後・両方にある
        np.testing.assert_array_equal(similar_pairs(phash, thumb, block=block), whole)


def test_verify_rejects_leaks(
    label: np.ndarray, group: np.ndarray, folds: tuple[Fold, ...]
) -> None:
    first, rest, sha = folds[0], folds[1:], _sha(label)
    both = replace(first, train=np.r_[first.train, first.query[:1]])
    with pytest.raises(ValueError, match="ちょうど 1 回"):
        verify((both, *rest), label, group, N_IDS, sha)
    shared = group.copy()
    shared[first.query[0]] = shared[first.train[0]]
    with pytest.raises(ValueError, match="同じ写真"):
        verify(folds, label, shared, N_IDS, sha)
    for inside in (first.train, first.inner):
        same_file = sha.copy()
        same_file[first.query[0]] = same_file[inside[0]]
        with pytest.raises(ValueError, match="同じファイル"):
            verify(folds, label, group, N_IDS, same_file)
    with pytest.raises(ValueError, match="2 つの fold"):
        verify((first, first), label, group, N_IDS, sha)
    alone = label.copy()  # クエリの個体の画像を、ギャラリーから 1 枚残らず無くす
    whale = label[first.query[label[first.query] < N_IDS][0]]
    others = np.setdiff1d(np.flatnonzero(label == whale), first.query)
    alone[others] = 0
    with pytest.raises(ValueError, match="ギャラリーにありません"):
        verify(folds, alone, group, N_IDS, sha)


def test_gallery_rejects_new_whale(label: np.ndarray, folds: tuple[Fold, ...]) -> None:
    rows = folds[0].gallery(label)
    assert check_gallery(label, rows, N_IDS)["ids"] == N_IDS
    with pytest.raises(ValueError, match="new_whale"):
        check_gallery(label, np.r_[rows, np.flatnonzero(label == N_IDS)[0]], N_IDS)


# --- 学習入力 ---


@pytest.mark.parametrize("recipe", [SOFTMAX, NEGATIVE])
def test_training_inputs_pass(
    label: np.ndarray, folds: tuple[Fold, ...], recipe: RecipeConfig
) -> None:
    state = check_train_state_validation_independent(label, folds, recipe)
    assert len(state) == 5
    assert (len(prepare_fold(label, folds[0], recipe).new_rows) > 0) == recipe.use_new_whale


def test_training_inputs_detect_query_dependence(
    label: np.ndarray, folds: tuple[Fold, ...]
) -> None:
    def ordered_by_all_counts(lab: np.ndarray, fold: Fold, recipe: RecipeConfig):  # type: ignore[no-untyped-def]
        base = prepare_fold(lab, fold, recipe)
        order = np.argsort(-np.bincount(lab, minlength=N_IDS + 1)[base.label], kind="stable")
        return replace(base, rows=base.rows[order], label=base.label[order])

    with pytest.raises(ValueError, match="依存しています"):
        check_train_state_validation_independent(label, folds, SOFTMAX, ordered_by_all_counts)


def test_fold_inputs_are_checked(label: np.ndarray, folds: tuple[Fold, ...]) -> None:
    fold = folds[0]
    base = prepare_fold(label, fold, NEGATIVE)
    query = fold.query[label[fold.query] < N_IDS][:1]
    bad = {
        "クエリ": replace(
            base, rows=np.r_[base.rows, query], label=np.r_[base.label, label[query]]
        ),
        "2 回": replace(base, rows=np.r_[base.rows, base.rows[:1]]),
        "正本": replace(base, label=np.roll(base.label, 1)),
        "既知個体": replace(base, rows=base.rows[1:], label=base.label[1:], new_rows=base.rows[:1]),
        "有無": replace(base, new_rows=base.new_rows[:0]),
    }
    check_fold_inputs(label, fold, NEGATIVE, base)
    for message, inputs in bad.items():
        with pytest.raises(ValueError, match=message):
            check_fold_inputs(label, fold, NEGATIVE, inputs)


# --- 順位付け ---


@pytest.fixture(scope="module")
def vectors(label: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(N_IDS + 1, 16))
    vectors = centers[label] + rng.normal(scale=0.5, size=(len(label), 16))
    vectors[label == N_IDS] = rng.normal(size=((label == N_IDS).sum(), 16))
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def test_threshold_ignores_outer_queries(
    label: np.ndarray, folds: tuple[Fold, ...], vectors: np.ndarray
) -> None:
    """外側クエリの埋め込みとラベルを壊しても、閾値と内側の順位は変わらない。"""
    fold, test = folds[0], vectors[:5]
    base = rank_fold(vectors, test, label, fold, "max")
    broken_vectors, broken_label = vectors.copy(), label.copy()
    broken_vectors[fold.query] = -broken_vectors[fold.query]
    broken_label[fold.query] = N_IDS
    broken = rank_fold(broken_vectors, test, broken_label, fold, "max")
    assert broken.threshold == base.threshold
    np.testing.assert_array_equal(broken.inner_ids, base.inner_ids)
    assert not np.array_equal(broken.query_ids, base.query_ids)


@pytest.mark.parametrize("aggregate", ["max", "mean"])
def test_every_query_uses_the_same_gallery(
    label: np.ndarray, folds: tuple[Fold, ...], vectors: np.ndarray, aggregate: str
) -> None:
    """同じ画像を内側・外側・テストに置くと、点数が一致する。内側の画像はギャラリーに入らない。"""
    fold = folds[0]
    n = min(len(fold.inner), len(fold.query))
    same = vectors.copy()
    same[fold.query[:n]] = same[fold.inner[:n]]
    out = rank_fold(same, same[fold.inner[:n]], label, fold, aggregate)
    # 行列積の丸めは、一度に処理する行数で最下位ビットが変わる
    np.testing.assert_allclose(out.query_scores[:n], out.inner_scores[:n], atol=1e-6)
    np.testing.assert_array_equal(out.query_ids[:n], out.inner_ids[:n])
    np.testing.assert_allclose(
        out.test_margin.max(axis=1) + out.threshold, out.inner_scores[:n, 0], atol=1e-6
    )
    broken = same.copy()
    broken[fold.inner] = -broken[fold.inner]
    np.testing.assert_array_equal(
        rank_fold(broken, same[:5], label, fold, aggregate).query_scores, out.query_scores
    )


@pytest.mark.parametrize("value", [3.0, np.nan, -np.inf])
def test_similarity_is_checked_before_top5(
    label: np.ndarray, folds: tuple[Fold, ...], vectors: np.ndarray, value: float
) -> None:
    """上位 5 件に出ない個体の異常も拒否する。"""
    scores = np.linspace(0.9, -0.9, N_IDS, dtype=np.float32)[None].repeat(3, axis=0)
    check_similarity(scores)
    scores[1, -1] = -value if value == 3.0 else value
    with pytest.raises(ValueError, match="類似度"):
        check_similarity(scores)
    broken = vectors.copy()
    broken[folds[0].gallery(label)[0]] *= value
    with pytest.raises(ValueError), np.errstate(invalid="ignore"):
        rank_fold(broken, vectors[:5], label, folds[0], "max")


class _Mean(Embedder):
    """1 枚の平均色を返す。batch 全体の平均を引くと、ほかの行に依存する。"""

    def __init__(self, leak: bool) -> None:
        torch.nn.Module.__init__(self)
        self.scale = torch.nn.Parameter(torch.ones(1))
        self.leak = leak

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = x.mean(dim=(2, 3)) * self.scale + torch.arange(3)
        return value - 0.5 * value.mean(dim=0, keepdim=True) if self.leak else value


def test_query_locality_detects_batch_dependence() -> None:
    images = np.random.default_rng(0).integers(0, 256, (8, 4, 6, 3), dtype=np.uint8)
    images[::2] //= 3
    check_query_row_local(_Mean(leak=False), images, np.arange(8))
    with pytest.raises(ValueError, match="依存しています"):
        check_query_row_local(_Mean(leak=True), images, np.arange(8))


# --- 損失と拡張 ---


def test_arcface_matches_formula() -> None:
    head = Head(5, NEGATIVE, COMMON)
    x, label = torch.randn(6, 8), torch.tensor([0, 1, 2, 3, 4, 0])
    cosine = F.normalize(x) @ F.normalize(head.weight).T
    logits = cosine.clone()
    for i, j in enumerate(label.tolist()):
        logits[i, j] = math.cos(math.acos(float(cosine[i, j].detach())) + COMMON.margin)
    expected = F.cross_entropy(COMMON.scale * logits, label)
    torch.testing.assert_close(head(x, label, x[:0]), expected, atol=1e-4, rtol=1e-4)


def test_new_whale_loss_pushes_away_from_centers() -> None:
    head = Head(5, NEGATIVE, COMMON)
    x, label = torch.randn(4, 8), torch.arange(4)
    base = head(x, label, x[:0])
    near, far = head.weight[:1].detach(), -head.weight.detach().sum(0, keepdim=True)
    assert head(x, label, near) > head(x, label, far) >= base


def test_augment_identity_shape_and_flip_rate() -> None:
    x = torch.zeros(400, 3, 16, 32)
    x[..., :16] = 1  # 左半分が明るい
    out = augment(x, False, torch.Generator().manual_seed(0))
    assert out.shape == x.shape and 0 <= float(out.min()) <= float(out.max()) <= 1
    bright_left = out[..., :12].mean((1, 2, 3)) > out[..., 20:].mean((1, 2, 3))
    assert bool(bright_left.all())
    flipped = augment(x, True, torch.Generator().manual_seed(0))
    share = (flipped[..., :12].mean((1, 2, 3)) > flipped[..., 20:].mean((1, 2, 3))).float().mean()
    assert 0.4 < float(share) < 0.6


# --- データと提出 ---


def test_perceptual_hash_ignores_size_but_not_content() -> None:
    rng = np.random.default_rng(0)
    small = Image.fromarray(rng.integers(0, 256, (16, 32, 3), dtype=np.uint8))
    big = small.resize((320, 160), Image.Resampling.BICUBIC)
    other = Image.fromarray(rng.integers(0, 256, (160, 320, 3), dtype=np.uint8))
    same = (perceptual_hash(big) ^ perceptual_hash(big.resize((640, 320)))).bit_count()
    assert same <= 4 < (perceptual_hash(big) ^ perceptual_hash(other)).bit_count()


def test_submission_round_trip_and_rejections(tmp_path: Path) -> None:
    ids, names = [f"w_{i}" for i in range(6)], ["a.jpg", "b.jpg"]
    ranked = np.array([[0, 1, 6, 2, 3], [6, 5, 4, 3, 2]])
    path = tmp_path / "s.csv"
    write_submission(path, names, ranked, ids)
    assert path.read_text().splitlines()[1] == f"a.jpg,w_0 w_1 {NEW_WHALE} w_2 w_3"
    np.testing.assert_array_equal(read_submission(path, names, ids), ranked)
    with pytest.raises(FileExistsError):
        write_submission(path, names, ranked, ids)
    good = path.read_text()
    for old, new in (("w_1 ", "w_0 "), ("w_1 ", "w_9 "), ("w_1 ", ""), ("a.jpg", "c.jpg")):
        path.write_text(good.replace(old, new, 1))
        with pytest.raises(ValueError):
            read_submission(path, names, ids)


# --- D-open-id ---


def test_held_out_ids_are_absent_everywhere(label: np.ndarray, folds: tuple[Fold, ...]) -> None:
    fold, held = open_id.hold_out(label, folds[0], 0.2, 0)
    open_id.check_hold_out(label, fold, held)
    assert len(np.unique(label[held])) == 8
    assert np.isin(np.flatnonzero(np.isin(label, label[held])), held).all()
    for name in ("train", "inner", "query"):
        leaked = replace(fold, **{name: np.r_[getattr(fold, name), held[:1]]})
        with pytest.raises(ValueError, match="残っています"):
            open_id.check_hold_out(label, leaked, held)


def test_held_out_rows_are_scored_as_unknown(
    label: np.ndarray, folds: tuple[Fold, ...], vectors: np.ndarray
) -> None:
    fold, held = open_id.hold_out(label, folds[0], 0.2, 0)
    out = open_id.score_queries(vectors, label, fold, held, "max")
    assert (out["truth"][out["is_held"]] == N_IDS).all()
    known = out["truth"] < N_IDS
    assert out["ap"][known].mean() > 0.8  # 中心の近くに作った個体は当たる
    assert out["top1"][known].mean() > out["top1"][out["is_held"]].mean()
