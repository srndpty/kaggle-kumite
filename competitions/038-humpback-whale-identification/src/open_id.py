"""D-open-id: 既知個体の一部を学習から完全に除き、擬似的な未知として E01 と E02 を比べる診断。

`new_whale` は撮影元の構成が既知の個体と違う（白黒が多い）。E02 が `new_whale` を拒否できても、
「学習した個体ではない」ことではなく「`new_whale` らしい写真である」ことを見分けただけかもしれない。
擬似未知は既知の個体と同じ撮影元なので、そこでも改善するかを見れば両者を区別できる。

fold 0 だけで、同じ学習行・同じ seed の 2 モデルを学習する。選定には使わない。
学習行が CV の run と違うので、RunStore の CV run にはせず、分析記録（analysis/）として残す。

    uv run python competitions/038-humpback-whale-identification/src/open_id.py
"""

from __future__ import annotations

import json
from dataclasses import replace

import experiment
import numpy as np
from data import TOP_K, load_dataset
from experiment import load_plan, make_evaluation, read_audit, shared_hashes
from models import WEIGHTS_DIR, RecipeConfig, embed, fit, load_model, save_model, weights_asset
from pipeline import check_fold_inputs, check_similarity, fingerprint, id_scores, prepare_fold
from split import Fold, check_gallery

from kumite.contracts import verify_pinned_asset
from kumite.open_set import fit_unknown_threshold, insert_unknown, single_truth_ap, top_ids
from kumite.provenance import array_sha256, file_sha256

RECIPES = ("E01", "E02")
FOLD = 0
HELD_OUT_SHARE = 0.1
SEED = 42
OUT = "d-open-id"


def hold_out(label: np.ndarray, fold: Fold, share: float, seed: int) -> tuple[Fold, np.ndarray]:
    """2 枚以上ある個体の一部を選び、その全画像を学習・内側・外側から除く。除いた行も返す。

    1 枚だけの個体は、CV でクエリにしていないので選ばない。
    """
    counts = np.bincount(label, minlength=fold.n_ids + 1)[: fold.n_ids]
    many = np.flatnonzero(counts >= 2)
    chosen = np.random.default_rng(seed).choice(many, round(len(many) * share), replace=False)
    out = np.isin(label, chosen)

    def keep(rows: np.ndarray) -> np.ndarray:
        return rows[~out[rows]]

    reduced = replace(fold, train=keep(fold.train), inner=keep(fold.inner), query=keep(fold.query))
    return reduced, np.flatnonzero(out)


def check_hold_out(label: np.ndarray, fold: Fold, held: np.ndarray) -> None:
    """擬似未知の個体が、学習にもギャラリーにもクエリにも 1 枚も残っていないこと。"""
    used = np.concatenate([fold.train, fold.inner, fold.query])
    if len(np.intersect1d(label[held], label[used])) or (label[held] >= fold.n_ids).any():
        raise ValueError("擬似未知の個体が、学習・ギャラリー・クエリのどれかに残っています")


def score_queries(
    vectors: np.ndarray, label: np.ndarray, fold: Fold, held: np.ndarray, aggregate: str
) -> dict[str, np.ndarray]:
    """行ごとの AP と 1 位の点数。閾値は、CV と同じく内側クエリ（未知は new_whale）で決める。"""
    gallery = fold.gallery(label)
    present = np.unique(label[gallery])
    check_gallery(label, gallery, fold.n_ids)

    def ranked(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        found = id_scores(vectors[rows], vectors[gallery], label[gallery], fold.n_ids, aggregate)
        check_similarity(found[:, present])
        return top_ids(found, TOP_K)

    inner_ids, inner_scores = ranked(fold.inner)
    threshold, _ = fit_unknown_threshold(label[fold.inner], inner_ids, inner_scores, fold.n_ids)
    rows = np.concatenate([fold.query, held])
    truth = np.where(np.isin(rows, held), fold.n_ids, label[rows])
    ids, scores = ranked(rows)
    ap = single_truth_ap(truth, insert_unknown(ids, scores, threshold, fold.n_ids))
    return {
        "rows": rows,
        "truth": truth,
        "is_held": np.isin(rows, held),
        "ap": ap,
        "top1": scores[:, 0],
        "threshold": np.array([threshold]),
    }


def train_and_score(root_name: str = OUT) -> None:
    comp = experiment.COMPETITION_DIR
    record = comp / "analysis" / f"{root_name}-runs.json"
    if record.exists():
        raise FileExistsError(f"記録済みです: {record.name}")
    bundle, data = load_plan(comp), load_dataset(comp)
    ev = make_evaluation(data, bundle)
    read_audit(ev, bundle)
    # 監査記録はコード・計画・データ・分割だけを固定する。初期値に使う重みの実ファイルも確かめる
    asset = weights_asset(bundle.common)
    weights = {
        "source_url": asset.source_url,
        "revision": asset.revision,
        "files": verify_pinned_asset(comp / WEIGHTS_DIR, asset),
    }
    fold, held = hold_out(data.label, ev.folds[FOLD], HELD_OUT_SHARE, SEED)
    check_hold_out(data.label, fold, held)
    work = comp / "outputs" / root_name
    work.mkdir(parents=True, exist_ok=False)
    np.save(work / "held.npy", held)
    runs: dict[str, object] = {}
    for name in RECIPES:
        recipe: RecipeConfig = bundle.recipes[name]
        inputs = prepare_fold(data.label, fold, recipe)
        check_fold_inputs(data.label, fold, recipe, inputs)
        model, info = fit(
            inputs, data.train, comp, recipe, bundle.common, data.n_ids,
            bundle.common.seed + FOLD, f"[{root_name} {name}]",
        )  # fmt: skip
        path = work / f"{name}.npz"
        save_model(path, model)
        model = load_model(path, bundle.common.backbone, bundle.common.embedding, False)
        vectors = embed(model, data.train, np.arange(len(data.label)))
        np.save(work / f"{name}_vectors.npy", vectors)
        found = score_queries(vectors, data.label, fold, held, recipe.aggregate)
        with (work / f"{name}_scores.npz").open("wb") as f:
            np.savez(f, allow_pickle=False, **found)
        unknown = found["truth"] == fold.n_ids
        means = {
            "map5_known": float(found["ap"][~unknown].mean()),
            "map5_new_whale": float(found["ap"][unknown & ~found["is_held"]].mean()),
            "map5_held_out": float(found["ap"][found["is_held"]].mean()),
        }
        runs[name] = {
            "inputs": fingerprint(inputs),
            "train": info,
            "model_sha256": file_sha256(path),
            "scores_sha256": file_sha256(work / f"{name}_scores.npz"),
            **means,
        }
        print(name, means, flush=True)
    doc = {
        "diagnostic": "D-open-id",
        "fold": FOLD,
        "held_out_share": HELD_OUT_SHARE,
        "seed": SEED,
        "held_ids": len(np.unique(data.label[held])),
        "held_rows": len(held),
        "held_rows_sha256": array_sha256(held),
        "pretrained_weights": weights,
        "data_hash": data.data_hash,
        "split_hash": ev.split_hash,
        "code": {
            f"src/{n}.py": file_sha256(experiment.CODE_DIR / "src" / f"{n}.py")
            for n in ("open_id", "models", "pipeline", "split", "data")
        },
        "shared_files": shared_hashes(),
        "runs": runs,
    }
    with record.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    train_and_score()
