"""学習入力の組み立てと、リークを調べる検査。検査は学習が実際に使う関数をそのまま呼ぶ。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np
from data import Dataset, Drawings, take
from models import CommonConfig, FoldInputs, RecipeConfig, make_inputs
from split import Repeat, training_rows

from kumite.provenance import array_sha256

MakeInputs = Callable[[Drawings, np.ndarray, RecipeConfig, CommonConfig], tuple[np.ndarray, ...]]
Prepare = Callable[[Dataset, Repeat, RecipeConfig], FoldInputs]


def prepare_fold(data: Dataset, repeat: Repeat, recipe: RecipeConfig) -> FoldInputs:
    rows = training_rows(
        repeat,
        data.label,
        data.recognized,
        len(data.classes),
        recipe.per_class,
        recipe.only_recognized,
    )
    return FoldInputs(rows, data.label[rows], repeat.inner, data.label[repeat.inner])


def check_fold_inputs(
    data: Dataset, repeat: Repeat, recipe: RecipeConfig, inputs: FoldInputs
) -> None:
    """学習に渡す行とラベルが、その組の学習プール・内側 holdout とレシピの条件どおりであること。"""
    n = len(data.label)
    rows = inputs.train_rows
    for name, values in (("学習", rows), ("内側", inputs.inner_rows)):
        if values.dtype != np.int64 or values.ndim != 1:
            raise ValueError(f"{name}の行番号の形か dtype が不正です")
        if len(values) == 0 or values.min() < 0 or values.max() >= n:
            raise ValueError(f"{name}の行番号が範囲外です")
        if np.bincount(values, minlength=n).max() > 1:
            raise ValueError(f"{name}に同じ行が 2 回入っています")
    in_pool = np.zeros(n, dtype=bool)
    in_pool[repeat.pool] = True
    if not in_pool[rows].all():
        raise ValueError("学習に、その組の学習プール以外の行が入っています")
    if not np.array_equal(inputs.inner_rows, repeat.inner):
        raise ValueError("内側 holdout が、確定した分割と一致しません")
    for name, values, label in (
        ("学習", rows, inputs.train_label),
        ("内側", inputs.inner_rows, inputs.inner_label),
    ):
        if label.dtype != data.label.dtype or not np.array_equal(label, data.label[values]):
            raise ValueError(f"{name}のラベルが正本と一致しません")
    counts = np.bincount(inputs.train_label, minlength=len(data.classes))
    if (counts != recipe.per_class).any():
        raise ValueError(f"クラスごとの学習件数が {recipe.per_class} ではありません")
    if recipe.only_recognized and not data.recognized[rows].all():
        raise ValueError("認識済みだけのレシピに、未認識の行が入っています")


def _perturb_points(points: np.ndarray) -> np.ndarray:
    """座標を必ず別の値に変える。線の区切りは保つ（構文が壊れると別の理由で落ちるため）。"""
    out = points.copy()
    out[:, :2] = 255 - out[:, :2]  # 255 は奇数なので、同じ値のままになる座標はない
    return out


def check_input_label_independent(
    data: Dataset,
    rows: np.ndarray,
    recipe: RecipeConfig,
    common: CommonConfig,
    build: Callable[[Dataset, np.ndarray], tuple[np.ndarray, ...]] | None = None,
) -> dict[str, object]:
    """入力が、ラベル・recognized・国・時刻・key_id のどれを変えても変わらないこと。"""

    def default(ds: Dataset, idx: np.ndarray) -> tuple[np.ndarray, ...]:
        return make_inputs(ds.train, idx, recipe, common)

    make = build or default
    base = make(data, rows)
    changed = {
        "label": (data.label + 1) % len(data.classes),
        "recognized": ~data.recognized,
        "country": data.country + 1,
        "timestamp": data.timestamp + 86_400,
        "key_id": data.key_id + 1,
    }
    for name, values in changed.items():
        broken = replace(data, **{name: values.astype(getattr(data, name).dtype)})
        if not _same(base, make(broken, rows)):
            raise ValueError(f"入力が {name} に依存しています")
    return {"rows": len(rows), "fields": sorted(changed)}


def check_render_row_local(
    drawings: Drawings,
    rows: np.ndarray,
    recipe: RecipeConfig,
    common: CommonConfig,
    make: MakeInputs = make_inputs,
) -> dict[str, object]:
    """ある絵の入力が、同時に処理する他の絵・行の位置に依存しないこと。

    rows の偶数番目を保持し、奇数番目を (1) 壊す、(2) 取り除く、(3) 全体を逆順にする。
    """
    local = take(drawings, rows)
    n = len(local)
    if n < 4:
        raise ValueError("検査には 4 枚以上が必要です")
    every = np.arange(n)
    keep = every[::2]
    base = make(local, every, recipe, common)
    kept = tuple(a[keep] for a in base)

    owner = np.repeat(every, np.diff(local.offsets))
    points = local.points.copy()
    other = owner % 2 == 1
    points[other] = _perturb_points(points[other])
    broken = make(Drawings(points, local.offsets), every, recipe, common)
    if not _same(kept, tuple(a[keep] for a in broken)):
        raise ValueError("他の絵の点を変えると入力が変わります")
    if _same(base, broken):
        raise ValueError("点を壊しても入力がまったく変わりません（検査が効いていない）")
    alone = take(local, keep)
    if not _same(kept, make(alone, np.arange(len(keep)), recipe, common)):
        raise ValueError("他の絵を取り除くと入力が変わります")
    reverse = make(take(local, every[::-1].copy()), every, recipe, common)
    if not _same(base, tuple(a[::-1] for a in reverse)):
        raise ValueError("行の並びを変えると入力が変わります")
    return {"rows": n}


def check_train_state_validation_independent(
    data: Dataset, repeats: Sequence[Repeat], recipe: RecipeConfig, prepare: Prepare = prepare_fold
) -> dict[str, object]:
    """学習が受け取る行とラベルが、その組の区画に属し、それ以外の行の値に依存しないこと。

    点列は行番号でしか渡らず、行ごとの入力が他の行に依存しないことは check_render_row_local が確かめる。
    """
    state: dict[str, object] = {}
    for k, repeat in enumerate(repeats):
        own = np.zeros(len(data.label), dtype=bool)
        own[repeat.pool] = own[repeat.inner] = True
        broken = replace(
            data,
            # 件数の多いクラスへ偏らせる（巡回させると、クラス件数の集計への依存を見逃しうる）
            label=np.where(own, data.label, 0).astype(data.label.dtype),
            recognized=np.where(own, data.recognized, ~data.recognized),
        )
        base = prepare(data, repeat, recipe)
        check_fold_inputs(data, repeat, recipe, base)
        if fingerprint(base) != fingerprint(prepare(broken, repeat, recipe)):
            raise ValueError(f"組 {k}: 学習の入力が外側の行に依存しています")
        state[f"repeat{k}"] = fingerprint(base)
    return state


def fingerprint(inputs: FoldInputs) -> dict[str, str]:
    return {
        "train_rows": array_sha256(inputs.train_rows),
        "train_label": array_sha256(inputs.train_label),
        "inner_rows": array_sha256(inputs.inner_rows),
        "inner_label": array_sha256(inputs.inner_label),
    }


def _same(a: tuple[np.ndarray, ...], b: tuple[np.ndarray, ...]) -> bool:
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
