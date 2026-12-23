"""P6: 上位解法の着眼点を、P4 と同じ学習・公開・選定・export の経路で確かめる入口。

P4 の証跡は `experiment.py` などのハッシュに結び付いているので、それらは変えない。違う部分（計画の
読み込み・学習・推論・固定するファイル）だけを `entry()` の中で差し替え、残りは `experiment` を使う。

    uv run python .../src/p6.py --audit
    ... --recipe P00 P04 P03 P01 P02 P05
    ... --select --receipt outputs/selection-p6.json     # パスはコンペのディレクトリから
    ... --export F00 --receipt outputs/selection-p6.json

- flip_ids: 左右反転した画像を別の個体（番号 + 個体数）として学習に加える（1〜3 位）。検索には
  元の向きの個体だけを使う。画像が 2 倍になる分エポックを半分にし、更新回数を親と同じにする
- 推論での反転（aggregate = "mean+flip"）: 元の向きと反転の埋め込みをつなぎ、つないだベクトルで個体の
  平均ベクトルを作って長さ 1 にそろえる。ギャラリーが 1 枚の個体では「元どうし」と「反転どうし」の
  類似度の平均に等しい。2 枚以上では、向きごとに平均ベクトルを正規化してから平均する方式とは一致せず、
  写真どうしのばらつきが小さい向き（平均ベクトルが長い向き）の重みが大きくなる
- 監査: 反転を加えた後の、実際に学習へ渡す行・ラベル・個体数・更新回数も記録し、学習前に照合する
"""

from __future__ import annotations

import argparse
import json
import tomllib
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import audit
import experiment
import numpy as np
from data import load_dataset
from experiment import DEFAULT_PLAN, SOURCE_FILES, Evaluation, PlanBundle, load_plan
from models import CommonConfig, Embedder, FoldInputs, RecipeConfig, embed, fit, total_steps
from pipeline import (
    FoldPrediction,
    check_fold_inputs,
    check_query_row_local,
    check_train_state_validation_independent,
    fingerprint,
    prepare_fold,
    rank_fold,
)
from split import Fold

from kumite.quality_gates import SelectionPlan

P6_PLAN = "selection-p6.toml"
FLIP = "+flip"


@dataclass(frozen=True)
class P6Recipe(RecipeConfig):
    flip_ids: bool = False
    margin: float | None = None  # None は共通設定のまま

    def __post_init__(self) -> None:
        if self.loss != "arcface" or self.use_new_whale or self.hflip:
            raise ValueError(f"{self.name}: P6 は ArcFace だけの構成を親にします")
        if self.aggregate not in ("mean", "mean" + FLIP):
            raise ValueError(f"{self.name}: aggregate が不正です")
        if self.parent and (self.flip_ids or self.margin is not None):
            raise ValueError(f"{self.name}: 親のモデルを使うレシピで、学習の設定は変えられません")


@dataclass(frozen=True)
class P6Bundle(PlanBundle):
    """P4 の計画と同じ分割・共通設定を使い、P4 のレシピも親にできる計画。"""

    earlier: dict[str, RecipeConfig] = field(default_factory=dict[str, RecipeConfig])

    def trained(self, recipe: RecipeConfig) -> RecipeConfig:
        if not recipe.parent:
            return recipe
        return {**self.earlier, **self.recipes}[recipe.parent]

    def to_selection_plan(self, attempt: str | None = None) -> SelectionPlan:
        plan = super().to_selection_plan(attempt)
        parents = {r.parent: self.trained(r).to_dict() for r in self.recipes.values() if r.parent}
        assert plan.configuration is not None
        return replace(plan, configuration={**plan.configuration, "parents": parents})


def load_p6_plan(comp_dir: Path, plan_file: str = P6_PLAN) -> P6Bundle:
    raw = tomllib.loads((comp_dir / plan_file).read_text(encoding="utf-8"))
    base = load_plan(comp_dir, DEFAULT_PLAN)
    recipes: dict[str, RecipeConfig] = {
        name: P6Recipe(name=name, **item) for name, item in raw["recipes"].items()
    }
    candidates = tuple(str(x) for x in raw["candidates"])
    if set(candidates) != set(recipes) or set(recipes) & set(base.recipes):
        raise ValueError("candidates とレシピの一覧が一致しないか、P4 と同じ名前があります")
    bundle = P6Bundle(
        plan_file=plan_file,
        audit_file=str(raw["audit"]),
        tolerance=float(raw["tolerance"]),
        candidates=candidates,
        split=base.split,
        common=base.common,
        recipes=recipes,
        earlier=base.recipes,
    )
    for recipe in recipes.values():
        if bundle.trained(recipe).parent or bundle.trained(recipe).loss != "arcface":
            raise ValueError(f"{recipe.name}: 親は、ArcFace で学習したレシピに限ります")
    return bundle


class Mirrored:
    """n 枚の画像を 2n 枚に見せる。番号 n 以降は、左右反転した画像。"""

    def __init__(self, images: np.ndarray) -> None:
        self.images = images

    def __getitem__(self, rows: np.ndarray) -> np.ndarray:
        n = len(self.images)
        out = np.array(self.images[rows % n])
        flip = rows >= n
        out[flip] = out[flip][:, :, ::-1]
        return out


def mirrored(images: np.ndarray) -> np.ndarray:
    # 学習と推論は `images[行番号]` しか使わない
    return cast(np.ndarray, Mirrored(images))


def double_ids(inputs: FoldInputs, n_images: int, n_ids: int) -> FoldInputs:
    return FoldInputs(
        np.concatenate([inputs.rows, inputs.rows + n_images]),
        np.concatenate([inputs.label, inputs.label + n_ids]),
        inputs.new_rows,
    )


def flips(recipe: RecipeConfig) -> bool:
    return isinstance(recipe, P6Recipe) and recipe.flip_ids


def training_setup(
    inputs: FoldInputs, n_images: int, recipe: RecipeConfig, common: CommonConfig, n_ids: int
) -> tuple[FoldInputs, CommonConfig, int]:
    """レシピの指定を反映した、実際に学習へ渡す入力・設定・個体数。監査と学習の両方が使う。"""
    if isinstance(recipe, P6Recipe) and recipe.margin is not None:
        common = replace(common, margin=recipe.margin)
    if flips(recipe):
        if common.epochs % 2:
            raise ValueError("更新回数をそろえるため、エポック数は偶数にします")
        inputs, n_ids = double_ids(inputs, n_images, n_ids), 2 * n_ids
        common = replace(common, epochs=common.epochs // 2)
    return inputs, common, n_ids


def setup_state(inputs: FoldInputs, common: CommonConfig, n_ids: int) -> dict[str, object]:
    return {
        **fingerprint(inputs),
        "images": len(inputs.rows),
        "n_ids": n_ids,
        "epochs": common.epochs,
        "steps": total_steps(len(inputs.rows), common),
        "margin": common.margin,
    }


def check_effective_inputs(
    label: np.ndarray, fold: Fold, recipe: RecipeConfig, inputs: FoldInputs
) -> None:
    """反転した行を元の行番号とラベルに戻し、元の向きと同じ検査を通すこと。"""
    n = len(label)
    if inputs.rows.min() < 0 or inputs.rows.max() >= 2 * n:
        raise ValueError("学習の行番号が範囲外です")
    turned = inputs.rows >= n
    original = FoldInputs(inputs.rows[~turned], inputs.label[~turned], inputs.new_rows)
    check_fold_inputs(label, fold, recipe, original)
    if not flips(recipe):
        if turned.any():
            raise ValueError("反転を使わないレシピに、反転した画像が入っています")
        return
    back = FoldInputs(inputs.rows[turned] - n, inputs.label[turned] - fold.n_ids, inputs.new_rows)
    check_fold_inputs(label, fold, recipe, back)
    if not np.array_equal(np.sort(back.rows), np.sort(original.rows)):
        raise ValueError("元の向きと反転で、学習に使う画像が一致しません")


Setup = Callable[
    [FoldInputs, int, RecipeConfig, CommonConfig, int], tuple[FoldInputs, CommonConfig, int]
]


def effective_state(
    label: np.ndarray,
    folds: Sequence[Fold],
    recipe: RecipeConfig,
    common: CommonConfig,
    setup: Setup = training_setup,
) -> dict[str, dict[str, object]]:
    """反転などを反映した後の学習入力の記録。クエリのラベルを壊しても変わらないことも確かめる。"""

    def state(labels: np.ndarray, fold: Fold) -> tuple[FoldInputs, dict[str, object]]:
        base = prepare_fold(labels, fold, recipe)
        inputs, used, n_ids = setup(base, len(labels), recipe, common, fold.n_ids)
        return inputs, setup_state(inputs, used, n_ids)

    out: dict[str, dict[str, object]] = {}
    for k, fold in enumerate(folds):
        inputs, found = state(label, fold)
        check_effective_inputs(label, fold, recipe, inputs)
        for rows in (fold.inner, fold.query):
            broken = label.copy()
            broken[rows] = (broken[rows] + 1) % (fold.n_ids + 1)
            if state(broken, fold)[1] != found:
                raise ValueError(f"fold {k}: 反転後の学習入力がクエリのラベルに依存しています")
        out[f"fold{k}"] = found
    return out


def check_train_state_p6(
    label: np.ndarray, folds: Sequence[Fold], recipe: RecipeConfig
) -> dict[str, object]:
    """元の検査に、モデルを学習したレシピ（親があれば親）の、実際の学習入力を足す。"""
    bundle = load_p6_plan(experiment.COMPETITION_DIR)
    trained = bundle.trained(recipe)
    return {
        **check_train_state_validation_independent(label, folds, recipe),
        "trained_by": trained.name,
        "effective": effective_state(label, folds, trained, bundle.common),
    }


def audited_setup(root: Path, recipe: RecipeConfig, fold: int) -> dict[str, object]:
    """監査記録にある、この fold で実際に学習へ渡すはずの入力（反転などを反映した後）。"""
    doc = json.loads((root / load_p6_plan(root).audit_file).read_text(encoding="utf-8"))
    return doc["training_inputs"][recipe.name]["effective"][f"fold{fold}"]


def fit_p6(
    inputs: FoldInputs,
    images: np.ndarray,
    root: Path,
    recipe: RecipeConfig,
    common: CommonConfig,
    n_ids: int,
    seed: int,
    log_prefix: str = "",
    max_steps: int | None = None,
) -> tuple[Embedder, dict[str, object]]:
    assert isinstance(recipe, P6Recipe)
    fold = seed - common.seed  # `experiment.run_cv` は fold ごとに seed を 1 ずつずらす
    inputs, common, n_ids = training_setup(inputs, len(images), recipe, common, n_ids)
    if recipe.flip_ids:
        images = mirrored(images)
    # run_cv が照合するのは反転を加える前の入力。ここでは、学習に渡す直前の入力を照合する
    used = setup_state(inputs, common, n_ids)
    if used != audited_setup(root, recipe, fold):
        raise ValueError(
            f"{recipe.name} fold {fold}: 反転後の学習入力が、監査した指紋と一致しません"
        )
    model, info = fit(inputs, images, root, recipe, common, n_ids, seed, log_prefix, max_steps)
    return model, {**info, "effective_inputs": used}


def embed_both(model: Embedder, images: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """元の向きと反転の埋め込みをつないだ、長さ 1 のベクトル。"""
    parts = [embed(model, images, rows), embed(model, mirrored(images), rows + len(images))]
    return np.concatenate(parts, axis=1) / np.float32(np.sqrt(2))


def predict_fold_p6(model: Embedder, ev: Evaluation, fold: Fold, aggregate: str) -> FoldPrediction:
    data = ev.data
    how = aggregate.removesuffix(FLIP)
    if how == aggregate:
        vectors, test = (embed(model, x, np.arange(len(x))) for x in (data.train, data.test))
    else:
        vectors, test = (embed_both(model, x, np.arange(len(x))) for x in (data.train, data.test))
    return rank_fold(vectors, test, data.label, fold, how)


def check_query_row_local_p6(
    model: Embedder, images: np.ndarray, rows: np.ndarray
) -> dict[str, object]:
    """元の向きだけの推論と、反転も使う推論の両方で、行ごとの独立を確かめる。"""
    return {
        **check_query_row_local(model, images, rows),
        "both_directions": check_query_row_local(model, images, rows, embed_both),
    }


@contextmanager
def entry() -> Generator[None]:
    """`experiment` と `audit` を P6 の計画・学習・推論で動かす。抜けるときに必ず戻す。"""
    changes: list[tuple[Any, str, object]] = [
        (experiment, "load_plan", load_p6_plan),
        (experiment, "fit", fit_p6),
        (experiment, "predict_fold", predict_fold_p6),
        (experiment, "SOURCE_FILES", (*SOURCE_FILES, "src/p6.py", DEFAULT_PLAN)),
        (experiment, "check_train_state_validation_independent", check_train_state_p6),
        (experiment, "check_query_row_local", check_query_row_local_p6),
        (audit, "load_plan", load_p6_plan),
        (audit, "check_train_state_validation_independent", check_train_state_p6),
    ]
    before = [(module, name, getattr(module, name)) for module, name, _ in changes]
    try:
        for module, name, value in changes:
            setattr(module, name, value)
        yield
    finally:
        for module, name, value in before:
            setattr(module, name, value)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#038 P6 の実験入口")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--audit", action="store_true")
    action.add_argument("--recipe", nargs="+")
    action.add_argument("--select", action="store_true")
    action.add_argument("--export", metavar="EXPORT_ID")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args(argv)
    root = experiment.COMPETITION_DIR
    if (args.select or args.export) and args.receipt is None:
        parser.error("--select と --export には --receipt が必要です")
    with entry():
        if args.audit:
            audit.run_audit(load_dataset(root), P6_PLAN)
        elif args.recipe:
            data = load_dataset(root)
            for name in args.recipe:
                rec = experiment.run_cv(name, plan_file=P6_PLAN, data=data)
                folds = [round(s, 5) for s in rec.fold_scores]
                print(f"PUBLISHED {name}: pooled={rec.oof_score:.5f} fold={folds}", flush=True)
        elif args.select:
            selection = experiment.run_selection(root / args.receipt, plan_file=P6_PLAN)
            print(f"SELECTED winner={selection.winner} scores={selection.scores}")
        else:
            out = experiment.run_export(args.export, root / args.receipt, plan_file=P6_PLAN)
            print(f"PUBLISHED EXPORT {args.export}: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
