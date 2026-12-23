"""保存した run の再採点と分析。結果は `analysis/<ID>.json` に書き、`--audit` で作り直して照合する。

    uv run python .../src/analyze.py --pairs E00:E01 E01:E02 --write p4-pairs-r2
    ... --mix E00 E01 E02 --write p4-mix-r2            # D-mix: 未知割合を変えたときの順位と閾値
    ... --gallery E01 --write p4-gallery-r2            # D-gallery: ギャラリーの枚数と閾値
    ... --open-id --write p4-open-id-r2                # D-open-id: 擬似未知での E01 と E02
    ... --errors E01 --write p7-errors-r2

差は (other − base) の MAP@5 で、正が改善。bootstrap の単位は、既知クエリは個体、未知クエリは写真の
グループ。未知どうしが同じ個体かは分からないので、未知の側の区間は実際より狭い可能性がある。
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import experiment
import numpy as np
import open_id
from data import TOP_K, load_dataset
from experiment import (
    DEFAULT_PLAN,
    Evaluation,
    format_run_id,
    load_plan,
    make_assess,
    make_evaluation,
    model_name,
)
from models import embed, load_model, weights_asset
from pipeline import (
    check_fold_inputs,
    check_similarity,
    fingerprint,
    id_scores,
    prepare_fold,
)
from sklearn.metrics import roc_auc_score
from split import SPLIT_VERSION, Fold

from kumite.bootstrap import group_bootstrap_diff
from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.open_set import fit_unknown_threshold, insert_unknown, single_truth_ap, top_ids
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, file_sha256
from kumite.runs import RunStore

CODE_ROOT = "competitions/038-humpback-whale-identification/src"
ANALYSIS_CODE = (
    "analyze.py",
    "data.py",
    "experiment.py",
    "models.py",
    "open_id.py",
    "pipeline.py",
    "split.py",
)
SHARED_CODE = ("src/kumite/bootstrap.py", "src/kumite/open_set.py")
INPUT_ARTIFACTS = (
    "cv_evidence.json",
    "inner_ids.npy",
    "inner_scores.npy",
    "oof_ids.npy",
    "oof_scores.npy",
    "thresholds.npy",
)
OPEN_ID_RUNS = "analysis/d-open-id-runs.json"
CHECK_EMBED = 512
N_BOOTSTRAP = 2000
SEED = 42
MIX_SHARES = (0.27629, 0.4, 0.9)
MIX_DRAWS = 10
GALLERY_SHARES = (0.25, 0.5, 0.75, 1.0)


class Scored:
    """正本と照合し、スコアが実験ログと一致した run の順位。"""

    def __init__(self, store: RunStore, ev: Evaluation, run_id: str) -> None:
        record = store.record(run_id)
        folds, pooled = make_assess(ev)(lambda name: store.artifact_path(run_id, name), record)
        if folds != record.fold_scores or pooled != record.oof_score:
            raise ValueError(f"{run_id}: 再計算したスコアが記録と一致しません")
        self.ids = store.load_array(run_id, "oof_ids.npy")
        self.scores = store.load_array(run_id, "oof_scores.npy")
        self.inner_ids = store.load_array(run_id, "inner_ids.npy")
        self.inner_scores = store.load_array(run_id, "inner_scores.npy")
        self.thresholds = [float(t) for t in store.load_array(run_id, "thresholds.npy")]
        self.ap = ev.row_ap(self.ids, self.scores, self.thresholds)


# --- ペア比較 ---


def gallery_sizes(ev: Evaluation) -> np.ndarray:
    """外側クエリごとの、同じ個体のギャラリー画像の枚数（未知は 0）。"""
    label, n = ev.data.label, ev.data.n_ids
    return np.concatenate(
        [np.bincount(label[f.gallery(label)], minlength=n + 1)[label[f.query]] for f in ev.folds]
    )


def slices(ev: Evaluation) -> dict[str, np.ndarray]:
    truth, sizes = ev.data.label[ev.query_rows], gallery_sizes(ev)
    known, gray = truth < ev.data.n_ids, ev.data.gray[ev.query_rows]
    return {
        "all": np.ones(len(truth), dtype=bool),
        "known": known,
        "unknown": ~known,
        "gallery_1": known & (sizes == 1),
        "gallery_2_4": (sizes >= 2) & (sizes <= 4),
        "gallery_5_plus": sizes >= 5,
        "known_gray": known & gray,
        "known_color": known & ~gray,
        "unknown_gray": ~known & gray,
        "unknown_color": ~known & ~gray,
    }


def compare(base: np.ndarray, other: np.ndarray, unit: np.ndarray) -> dict[str, object]:
    diff = group_bootstrap_diff(
        1 - base, 1 - other, unit, lambda m: m, n_bootstrap=N_BOOTSTRAP, seed=SEED
    )
    return {
        "rows": len(base),
        "units": len(np.unique(unit)),
        "base": float(base.mean()),
        "other": float(other.mean()),
        "diff": -diff.point,
        "ci95": [-diff.high, -diff.low],
    }


def bootstrap_units(label: np.ndarray, group: np.ndarray, n_ids: int) -> np.ndarray:
    return np.where(label < n_ids, label, n_ids + 1 + group)


def compute_pairs(store: RunStore, ev: Evaluation, pairs: Sequence[str]) -> dict[str, object]:
    ap = {r: Scored(store, ev, r).ap for r in sorted({r for p in pairs for r in p.split(":")})}
    unit = bootstrap_units(ev.data.label, ev.group, ev.data.n_ids)[ev.query_rows]
    masks = slices(ev)
    out: dict[str, object] = {}
    for pair in pairs:
        base, other = (ap[r] for r in pair.split(":"))
        out[pair] = {
            **{k: compare(base[m], other[m], unit[m]) for k, m in masks.items()},
            "fold_diffs": [float((other - base)[a:b].mean()) for a, b in ev.query_bounds()],
        }
    return out


# --- D-mix ---


def subsample(truth: np.ndarray, n_ids: int, share: float, rng: np.random.Generator) -> np.ndarray:
    """未知割合が share になるよう、多すぎる側を減らした行の位置。"""
    known, unknown = np.flatnonzero(truth < n_ids), np.flatnonzero(truth == n_ids)
    n_known = min(len(known), round(len(unknown) * (1 - share) / share))
    n_unknown = min(len(unknown), round(n_known * share / (1 - share)))
    return np.sort(np.r_[rng.permutation(known)[:n_known], rng.permutation(unknown)[:n_unknown]])


def mix_one(run: Scored, ev: Evaluation, share: float) -> dict[str, float]:
    """内側だけ、あるいは内側と外側の両方の未知割合を share にしたときの平均。"""
    n_ids, label = ev.data.n_ids, ev.data.label
    inner_truth, truth = label[ev.inner_rows], label[ev.query_rows]
    known, unknown = truth < n_ids, truth == n_ids

    def weighted(ap: np.ndarray, at: float) -> float:
        return float((1 - at) * ap[known].mean() + at * ap[unknown].mean())

    thresholds, matched, transferred = [], [], []
    for draw in range(MIX_DRAWS):
        rng = np.random.default_rng([SEED, draw])
        chosen: list[float] = []
        for a, b in ev.inner_bounds():
            rows = a + subsample(inner_truth[a:b], n_ids, share, rng)
            chosen.append(
                fit_unknown_threshold(
                    inner_truth[rows], run.inner_ids[rows], run.inner_scores[rows], n_ids
                )[0]
            )
        ap = ev.row_ap(run.ids, run.scores, chosen)
        thresholds.append(float(np.mean(chosen)))
        matched.append(weighted(ap, share))
        transferred.append(weighted(ap, MIX_SHARES[0]))
    return {
        "threshold": float(np.mean(thresholds)),
        "map5_at_this_share": float(np.mean(matched)),
        # この割合で決めた閾値を、テストと同じ割合のクエリに使ったとき
        "map5_at_test_share": float(np.mean(transferred)),
        "map5_at_this_share_with_contract_threshold": weighted(run.ap, share),
    }


def compute_mix(store: RunStore, ev: Evaluation, run_ids: Sequence[str]) -> dict[str, object]:
    runs = {r: Scored(store, ev, r) for r in run_ids}
    out: dict[str, object] = {}
    for share in MIX_SHARES:
        found = {name: mix_one(run, ev, share) for name, run in runs.items()}
        order = sorted(run_ids, key=lambda r: -found[r]["map5_at_this_share"])
        out[f"unknown_{share:g}"] = {"runs": found, "order": order}
    return out


# --- D-gallery ---


def thin_gallery(rows: np.ndarray, label: np.ndarray, share: float, seed: int) -> np.ndarray:
    """各個体に 1 枚を残し、残りの画像から選んで、全体の枚数を約 share 倍にする。"""
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(rows)
    first = np.unique(label[shuffled], return_index=True)[1]
    rest = np.delete(shuffled, first)
    more = max(0, round(len(rows) * share) - len(first))
    return np.sort(np.r_[shuffled[first], rest[:more]])


def rank_with(
    vectors: np.ndarray,
    label: np.ndarray,
    asked: np.ndarray,
    rows: np.ndarray,
    n_ids: int,
    how: str,
) -> tuple[np.ndarray, np.ndarray]:
    scores = id_scores(vectors[asked], vectors[rows], label[rows], n_ids, how)
    check_similarity(scores)
    return top_ids(scores, TOP_K)


def gallery_fold(
    vectors: np.ndarray, label: np.ndarray, fold: Fold, how: str
) -> dict[str, dict[str, float]]:
    base, n = fold.gallery(label), fold.n_ids
    galleries = {
        f"share_{s:g}": base if s == 1 else thin_gallery(base, label, s, SEED)
        for s in GALLERY_SHARES
    }
    galleries["plus_inner"] = np.sort(np.r_[base, fold.inner[label[fold.inner] < n]])
    inner_truth, truth = label[fold.inner], label[fold.query]
    known = truth < n
    contract = fit_unknown_threshold(
        inner_truth, *rank_with(vectors, label, fold.inner, base, n, how), n
    )[0]
    out: dict[str, dict[str, float]] = {}
    for name, rows in galleries.items():
        ids, scores = rank_with(vectors, label, fold.query, rows, n, how)

        def map5(t: float, ids: np.ndarray = ids, scores: np.ndarray = scores) -> np.ndarray:
            return single_truth_ap(truth, insert_unknown(ids, scores, t, n))

        best, best_map = fit_unknown_threshold(truth, ids, scores, n)
        ap = map5(contract)
        row = {
            "images": float(len(rows)),
            "known_top1_score": float(scores[known, 0].mean()),
            "unknown_top1_score": float(scores[~known, 0].mean()),
            "map5_contract_threshold": float(ap.mean()),
            "map5_unknown_contract_threshold": float(ap[~known].mean()),
            "unknown_position_contract_threshold": float(
                1 + (scores[~known] >= contract).sum(axis=1).mean()
            ),
            "best_threshold_on_outer": best,
            "map5_best_threshold_on_outer": best_map,
        }
        if name != "plus_inner":  # 内側クエリ自身を含むギャラリーでは、内側から閾値を決められない
            own = fit_unknown_threshold(
                inner_truth, *rank_with(vectors, label, fold.inner, rows, n, how), n
            )[0]
            row["threshold_same_gallery"] = own
            row["map5_same_gallery_threshold"] = float(map5(own).mean())
        out[name] = row
    out["contract"] = {"threshold": contract}
    return out


def compute_gallery(store: RunStore, ev: Evaluation, run_id: str) -> dict[str, object]:
    """保存モデルで埋め込みを作り直す。保存した順位を再現できることを先に確かめる。"""
    bundle = load_plan(experiment.COMPETITION_DIR)
    recipe, common = bundle.recipes[run_id.split("-", 1)[0]], bundle.common
    saved = Scored(store, ev, run_id)
    parts: dict[str, list[dict[str, dict[str, float]]]] = {"max": [], "mean": []}
    label = ev.data.label
    for k, (fold, (a, b)) in enumerate(zip(ev.folds, ev.query_bounds(), strict=True)):
        path = store.artifact_path(format_run_id(run_id), model_name(k))
        model = load_model(path, common.backbone, common.embedding, recipe.loss == "frozen")
        vectors = embed(model, ev.data.train, np.arange(len(label)))
        again = rank_with(
            vectors, label, fold.query, fold.gallery(label), fold.n_ids, recipe.aggregate
        )[1]
        if np.abs(again - saved.scores[a:b]).max() > 1e-4:
            raise ValueError(f"{run_id} fold {k}: 保存した点数を再現できません")
        for how, found in parts.items():
            found.append(gallery_fold(vectors, label, fold, how))
    return {
        how: {
            name: {
                key: round(float(np.mean([f[name][key] for f in found])), 6)
                for key in found[0][name]
            }
            for name in found[0]
        }
        for how, found in parts.items()
    }


# --- D-open-id ---


def check_open_id(
    ev: Evaluation,
    doc: Mapping[str, Any],
    found: Mapping[str, Mapping[str, np.ndarray]],
    work: Path,
) -> None:
    """保存した点数を、正本の分割・保存モデル・保存した埋め込みから作り直して照合する。

    擬似未知・学習入力・正解・閾値・AP は全行を作り直す。埋め込みは、全行の値から点数を作り直した上で、
    それがこのモデルの出力であることを CHECK_EMBED 行だけ推論し直して確かめる。
    """
    bundle, data = load_plan(experiment.COMPETITION_DIR), ev.data
    if (doc["data_hash"], doc["split_hash"]) != (data.data_hash, ev.split_hash):
        raise ValueError("D-open-id のデータか分割が、正本と一致しません")
    if (doc["fold"], doc["held_out_share"], doc["seed"]) != (
        open_id.FOLD, open_id.HELD_OUT_SHARE, open_id.SEED,
    ) or tuple(doc["runs"]) != open_id.RECIPES:  # fmt: skip
        raise ValueError("D-open-id の条件が、コードの定義と一致しません")
    asset = weights_asset(bundle.common)
    expected = {"source_url": asset.source_url, "revision": asset.revision, "files": asset.files}
    if "pretrained_weights" in doc and doc["pretrained_weights"] != expected:
        raise ValueError("D-open-id の初期値に使った重みが、計画の重みと一致しません")
    fold, held = open_id.hold_out(data.label, ev.folds[doc["fold"]], doc["held_out_share"], SEED)
    open_id.check_hold_out(data.label, fold, held)
    if array_sha256(held) != doc["held_rows_sha256"]:
        raise ValueError("擬似未知の行が、正本から選び直した行と一致しません")
    sample = np.linspace(0, len(data.label) - 1, CHECK_EMBED).astype(np.int64)
    for name, run in doc["runs"].items():
        recipe = bundle.recipes[name]
        inputs = prepare_fold(data.label, fold, recipe)
        check_fold_inputs(data.label, fold, recipe, inputs)
        if fingerprint(inputs) != run["inputs"]:
            raise ValueError(f"{name}: 学習入力が、正本から作り直したものと一致しません")
        if file_sha256(work / f"{name}.npz") != run["model_sha256"]:
            raise ValueError(f"{name}: 保存モデルが記録と一致しません")
        vectors = np.load(work / f"{name}_vectors.npy", allow_pickle=False)
        model = load_model(
            work / f"{name}.npz", bundle.common.backbone, bundle.common.embedding, False
        )
        if np.abs(embed(model, data.train, sample) - vectors[sample]).max() > 1e-4:
            raise ValueError(f"{name}: 保存した埋め込みが、保存モデルの出力と一致しません")
        again = open_id.score_queries(vectors, data.label, fold, held, recipe.aggregate)
        if set(again) != set(found[name]):
            raise ValueError(f"{name}: 保存した点数の項目が一致しません")
        for key, value in again.items():
            if not np.array_equal(value, found[name][key]):
                raise ValueError(f"{name}: 保存した {key} が、作り直した値と一致しません")


def compute_open_id(ev: Evaluation) -> dict[str, object]:
    root = experiment.COMPETITION_DIR
    doc = json.loads((root / OPEN_ID_RUNS).read_text(encoding="utf-8"))
    found: dict[str, dict[str, np.ndarray]] = {}
    for name, run in doc["runs"].items():
        path = root / "outputs" / "d-open-id" / f"{name}_scores.npz"
        if file_sha256(path) != run["scores_sha256"]:
            raise ValueError(f"{path.name}: 記録したハッシュと一致しません")
        with np.load(path, allow_pickle=False) as archive:
            found[name] = {k: archive[k] for k in archive.files}
    check_open_id(ev, doc, found, root / "outputs" / "d-open-id")
    base, other = found["E01"], found["E02"]
    rows, held, n = base["rows"], base["is_held"], ev.data.n_ids
    gray = ev.data.gray[rows]
    # 擬似未知は個体が分かるので、既知と同じく個体を単位にする
    unit = bootstrap_units(ev.data.label, ev.group, n)[rows]
    known, new = base["truth"] < n, (base["truth"] == n) & ~held
    masks = {
        "known": known,
        "new_whale": new,
        "held_out": held,
        "new_whale_gray": new & gray,
        "new_whale_color": new & ~gray,
        "held_out_gray": held & gray,
        "held_out_color": held & ~gray,
    }

    def auc(run: dict[str, np.ndarray], unknown: np.ndarray, keep: np.ndarray) -> float:
        mask = (known | unknown) & keep
        return float(roc_auc_score(known[mask], run["top1"][mask]))

    every = np.ones(len(rows), dtype=bool)
    return {
        "E01:E02": {k: compare(base["ap"][m], other["ap"][m], unit[m]) for k, m in masks.items()},
        "auc_known_vs_unknown": {
            name: {
                f"{part}_{tone}": auc(run, unknown, keep)
                for part, unknown in (("new_whale", new), ("held_out", held))
                for tone, keep in (("all", every), ("gray", gray), ("color", ~gray))
            }
            for name, run in found.items()
        },
        "thresholds": {name: float(run["threshold"][0]) for name, run in found.items()},
        # 最初の記録は、学習時に重みのハッシュを確かめていない。今の重みから過去の重みは証明できない
        "pretrained_weights_verified_at_training": "pretrained_weights" in doc,
        "gray_share": {k: float(gray[masks[k]].mean()) for k in ("known", "new_whale", "held_out")},
    }


# --- 誤り分析 ---


def compute_errors(store: RunStore, ev: Evaluation, run_id: str) -> dict[str, object]:
    run, n = Scored(store, ev, run_id), ev.data.n_ids
    truth = ev.data.label[ev.query_rows]
    ranked = ev.ranked(run.ids, run.scores, run.thresholds)
    known = truth < n
    first_is_new, best_is_right = ranked[:, 0] == n, run.ids[:, 0] == truth
    kinds = {
        "known_right_first": known & (ranked[:, 0] == truth),
        "known_rejected_but_best_is_right": known & first_is_new & best_is_right,
        "known_rejected_and_best_is_wrong": known & first_is_new & ~best_is_right,
        "known_mistaken_for_other": known & ~first_is_new & (ranked[:, 0] != truth),
        "unknown_right_first": ~known & first_is_new,
        "unknown_accepted_as_known": ~known & ~first_is_new,
    }
    lost = 1 - run.ap
    oracle = [
        fit_unknown_threshold(truth[a:b], run.ids[a:b], run.scores[a:b], n)[0]
        for a, b in ev.query_bounds()
    ]
    return {
        "run": run_id,
        "map5": float(run.ap.mean()),
        "kinds": {
            k: {
                "rows": int(m.sum()),
                "share_of_lost_score": float(lost[m].sum() / lost.sum()),
            }
            for k, m in kinds.items()
        },
        "slices": {
            k: {"rows": int(m.sum()), "map5": float(run.ap[m].mean())}
            for k, m in slices(ev).items()
        },
        "known_top5_without_unknown": float((run.ids == truth[:, None]).any(axis=1)[known].mean()),
        "known_top1_without_unknown": float(best_is_right[known].mean()),
        "auc_known_vs_unknown_top1_score": float(roc_auc_score(known, run.scores[:, 0])),
        "thresholds": run.thresholds,
        "map5_with_best_threshold_on_outer": float(ev.row_ap(run.ids, run.scores, oracle).mean()),
        "predicted_new_whale_first": float(first_is_new.mean()),
    }


# --- 書き出しと照合 ---


def write_or_audit(
    analysis_id: str,
    ev: Evaluation,
    store: RunStore,
    run_ids: Sequence[str],
    params: dict[str, object],
    compute: Callable[[], dict[str, object]],
    *,
    audit: bool,
    artifacts: Sequence[str] = INPUT_ARTIFACTS,
    extra_artifacts: Mapping[str, Sequence[str]] | None = None,
    extra_code: Sequence[str] = (),
    shared_code: Sequence[str] = (),
    config_files: Sequence[str] = (),
) -> None:
    root = experiment.COMPETITION_DIR
    code = {f"{CODE_ROOT}/{n}" for n in (*ANALYSIS_CODE, *extra_code)}
    contract: AnalysisInputContract = {
        "analysis_id": analysis_id,
        "competition_id": experiment.COMPETITION_ID,
        "input_runs": {
            f"cv:{r}": {
                n: store.record(r).artifacts[n]
                for n in sorted({*artifacts, *(extra_artifacts or {}).get(r, ())})
            }
            for r in sorted(run_ids)
        },
        "code_files": {
            rel: file_sha256(REPO_ROOT / rel) for rel in sorted({*code, *SHARED_CODE, *shared_code})
        },
        "parameters": {
            **params,
            "split_version": SPLIT_VERSION,
            "split_hash": ev.split_hash,
            "data_hash": ev.data.data_hash,
            "config_files": {
                n: file_sha256(root / n)
                for n in sorted({DEFAULT_PLAN, "source_files.json", *config_files})
            },
        },
        "external_outputs": {},
    }
    path: Path = root / "analysis" / f"{analysis_id}.json"
    if audit:
        report = audit_analysis_bundle(
            path,
            cv_store=store,
            repo_root=REPO_ROOT,
            recompute=lambda _m: compute(),
            require_level="analysis_reproduced",
            expected_inputs=contract,
        )
        print(f"audited: {path.name} level={report.level}")
        return
    if path.exists():
        raise FileExistsError(f"既存の分析は上書きしません: {path}")
    results = compute()
    write_analysis_bundle(path, AnalysisManifest(**contract, results=results))
    print(json.dumps(results, ensure_ascii=False, indent=1))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#038 の分析")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--pairs", nargs="+", help="base:other の組")
    what.add_argument("--mix", nargs="+", metavar="RUN_ID")
    what.add_argument("--gallery", metavar="RUN_ID")
    what.add_argument("--open-id", action="store_true")
    what.add_argument("--errors", metavar="RUN_ID")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", metavar="ANALYSIS_ID")
    action.add_argument("--audit", metavar="ANALYSIS_ID")
    args = parser.parse_args(argv)
    root = experiment.COMPETITION_DIR
    ev, store = make_evaluation(load_dataset(root), load_plan(root)), RunStore(root)
    artifacts: tuple[str, ...] = INPUT_ARTIFACTS
    configs: tuple[str, ...] = ()
    params: dict[str, object] = {"seed": SEED}
    if args.pairs:
        run_ids = sorted({r for p in args.pairs for r in p.split(":")})
        params |= {"pairs": args.pairs, "n_bootstrap": N_BOOTSTRAP}
    elif args.mix:
        run_ids = list(args.mix)
        params |= {"shares": list(MIX_SHARES), "draws": MIX_DRAWS}
    elif args.gallery:
        run_ids = [args.gallery]
        params |= {"gallery": args.gallery, "shares": list(GALLERY_SHARES)}
        artifacts += tuple(model_name(k) for k in range(len(ev.folds)))
    elif args.open_id:
        run_ids = ["E01", "E02"]  # 比べる 2 つのレシピの CV run（数値は D-open-id の記録から取る）
        params |= {"n_bootstrap": N_BOOTSTRAP}
        work = "outputs/d-open-id"
        configs = (
            OPEN_ID_RUNS,
            *(f"{work}/{r}{s}" for r in run_ids for s in (".npz", "_scores.npz", "_vectors.npy")),
        )
    else:
        run_ids = [args.errors]
        params |= {"errors": args.errors}

    def compute() -> dict[str, object]:
        if args.pairs:
            return compute_pairs(store, ev, args.pairs)
        if args.mix:
            return compute_mix(store, ev, args.mix)
        if args.gallery:
            return compute_gallery(store, ev, args.gallery)
        return compute_open_id(ev) if args.open_id else compute_errors(store, ev, args.errors)

    write_or_audit(
        args.write or args.audit, ev, store, run_ids, params, compute,
        audit=bool(args.audit), artifacts=artifacts, config_files=configs,
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
