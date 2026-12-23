"""P6: 上位解法の着眼点を、P4 と同じ学習・公開・選定・export の経路で確かめる入口。

P4 の証跡は `experiment.py` などのハッシュに結び付いているので、それらは変えない。違う部分（計画の
読み込み・学習・推論・固定するファイル）だけを `entry()` の中で差し替え、残りは `experiment` を使う。

    uv run python .../src/p6.py --audit
    ... --recipe P00 P04 P03 P01 P02 P05
    ... --select --receipt outputs/selection-p6.json     # パスはコンペのディレクトリから
    ... --export F00 --receipt outputs/selection-p6.json

- flip_ids: 左右反転した画像を別の個体（番号 + 個体数）として学習に加える（1〜3 位）。検索には
  元の向きの個体だけを使う。画像が 2 倍になる分エポックを半分にし、更新回数を親と同じにする
- 推論での反転（aggregate = "mean+flip"）: 元の向きと反転の埋め込みをつなぐ。クエリもギャラリーも
  両方の向きで埋め込むので、類似度は「元どうし」と「反転どうし」の平均になる（3 位）
"""

from __future__ import annotations

import argparse
import tomllib
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import audit
import experiment
import numpy as np
from data import load_dataset
from experiment import DEFAULT_PLAN, SOURCE_FILES, Evaluation, PlanBundle, load_plan
from models import CommonConfig, Embedder, FoldInputs, RecipeConfig, embed, fit
from pipeline import FoldPrediction, rank_fold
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
    if recipe.margin is not None:
        common = replace(common, margin=recipe.margin)
    if recipe.flip_ids:
        if common.epochs % 2:
            raise ValueError("更新回数をそろえるため、エポック数は偶数にします")
        inputs = double_ids(inputs, len(images), n_ids)
        images, n_ids = mirrored(images), 2 * n_ids
        common = replace(common, epochs=common.epochs // 2)
    return fit(inputs, images, root, recipe, common, n_ids, seed, log_prefix, max_steps)


def embed_both(model: Embedder, images: np.ndarray) -> np.ndarray:
    """元の向きと反転の埋め込みをつないだ、長さ 1 のベクトル。"""
    rows = np.arange(len(images))
    parts = [embed(model, images, rows), embed(model, mirrored(images), rows + len(images))]
    return np.concatenate(parts, axis=1) / np.float32(np.sqrt(2))


def predict_fold_p6(model: Embedder, ev: Evaluation, fold: Fold, aggregate: str) -> FoldPrediction:
    data = ev.data
    how = aggregate.removesuffix(FLIP)
    if how == aggregate:
        vectors, test = (embed(model, x, np.arange(len(x))) for x in (data.train, data.test))
    else:
        vectors, test = (embed_both(model, x) for x in (data.train, data.test))
    return rank_fold(vectors, test, data.label, fold, how)


@contextmanager
def entry() -> Generator[None]:
    """`experiment` と `audit` を P6 の計画・学習・推論で動かす。抜けるときに必ず戻す。"""
    changes: list[tuple[Any, str, object]] = [
        (experiment, "load_plan", load_p6_plan),
        (experiment, "fit", fit_p6),
        (experiment, "predict_fold", predict_fold_p6),
        (experiment, "SOURCE_FILES", (*SOURCE_FILES, "src/p6.py", DEFAULT_PLAN)),
        (audit, "load_plan", load_p6_plan),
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
