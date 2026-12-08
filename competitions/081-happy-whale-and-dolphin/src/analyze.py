"""P7 の集計。保存済み OOF と埋め込みキャッシュから、選定に使わない診断を出す。

- 未知割合を変えた重み付け、主 CV で全行 new_individual にしたときの MAP@5
- 種別の既知 MAP（E00）と、E02 の種予測の正誤で分けた既知 MAP
- ペア差の bootstrap（クエリ行単位と、元の個体単位のクラスタ）
- 別々に作った画像全体の埋め込みの一致

結果は `analysis/p7.json`（AnalysisManifest）に書き、再計算で照合する。
"""

import json
from collections.abc import Mapping
from pathlib import Path

import experiment
import metric
import numpy as np
import prepare
import rank

from kumite.contracts import AnalysisManifest, verify_analysis_bundle, write_analysis_bundle
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.runs import RunStore

ROOT = Path(__file__).resolve().parents[1]
RUNS = ("E00", "E01", "E02", "E03", "E00R", "P6A", "P6B", "P6AB")
PAIRS = (
    ("E01", "E00"),
    ("E02", "E00"),
    ("E03", "E00"),
    ("P6A", "E00"),
    ("P6B", "E00"),
    ("P6AB", "P6A"),
    ("P6AB", "P6B"),
)
ARTIFACTS = (
    "rankings.npy",
    "truth.npy",
    "vocab.json",
    "names.json",
    "query_index.npy",
    "fold_id.npy",
)
BOOTSTRAP = 2000
SEED = 42
CLUSTER_CHUNK = 100
# 全行 new_individual のダミー提出の Late スコア。テストの new_individual の割合に等しい。
DUMMY_NEW_SHARE = {"public": 0.11280, "private": 0.13692}
# 画像全体の埋め込みの世代。E00 一式（E00–E03・E00R・F00）のときと、P6 のときに別々に作った。
REGENERATION = ("g-b08d0c5a1425-8814c803", "g-ebd0a5bfb454-7b6b7efc")
CODE_FILES = ("analyze.py", "experiment.py", "metric.py", "prepare.py", "rank.py", "split.py")


def _run_dir(run: str) -> Path:
    return ROOT / "outputs" / "runs" / run


def _generation(generation: str) -> Path:
    return ROOT / "outputs" / "cache" / "embeddings" / "generations" / generation / "files"


def _per_query_ap(run_dir: Path) -> tuple[np.ndarray, list[str], list[str]]:
    """クエリごとの AP@5、正解ラベル、クエリ画像名。"""
    vocab = json.loads((run_dir / "vocab.json").read_text(encoding="utf-8"))
    names = json.loads((run_dir / "names.json").read_text(encoding="utf-8"))
    rankings = np.load(run_dir / "rankings.npy")
    truth = np.load(run_dir / "truth.npy")
    predictions = [[vocab[c] if c >= 0 else "" for c in row.tolist()] for row in rankings]
    truths = [str(vocab[int(c)]) for c in truth.tolist()]
    hits = metric.hits_at_k(predictions, truths)
    ranks = np.argmax(hits, axis=1) + 1
    ap = np.where(hits.any(axis=1), 1.0 / ranks, 0.0)
    return ap, truths, [str(n) for n in names]


def _row_bootstrap(diffs: Mapping[str, np.ndarray]) -> dict[str, list[float]]:
    """クエリ行を独立とみなして復元抽出する（参考区間）。"""
    rng = np.random.Generator(np.random.PCG64(SEED))
    n = len(next(iter(diffs.values())))
    draws = rng.integers(0, n, size=(BOOTSTRAP, n))
    return {key: _ci(diff[draws].mean(axis=1)) for key, diff in diffs.items()}


def _cluster_bootstrap(
    diffs: Mapping[str, np.ndarray], clusters: list[str]
) -> dict[str, list[float]]:
    """元の個体をクラスタとして復元抽出する。同じ個体の画像のクエリは一緒に出入りする。"""
    _unique, index = np.unique(np.asarray(clusters), return_inverse=True)
    k = int(index.max()) + 1
    counts = np.bincount(index, minlength=k).astype(np.float64)
    sums = {key: np.bincount(index, weights=diff, minlength=k) for key, diff in diffs.items()}
    samples: dict[str, list[np.ndarray]] = {key: [] for key in diffs}
    rng = np.random.Generator(np.random.PCG64(SEED))
    for start in range(0, BOOTSTRAP, CLUSTER_CHUNK):
        draws = rng.integers(0, k, size=(min(CLUSTER_CHUNK, BOOTSTRAP - start), k))
        total = counts[draws].sum(axis=1)
        for key in diffs:
            samples[key].append(sums[key][draws].sum(axis=1) / total)
    return {key: _ci(np.concatenate(parts)) for key, parts in samples.items()}


def _ci(sample: np.ndarray) -> list[float]:
    return [float(np.quantile(sample, 0.025)), float(np.quantile(sample, 0.975))]


def _species_split(ap: Mapping[str, np.ndarray], truths: list[str]) -> dict[str, object]:
    """E02 の種予測を、記録と同じ fold・ギャラリー・埋め込みで再現し、正誤で既知 MAP を分ける。"""
    frame, _paths = experiment.official_frame(ROOT)
    files = _generation(REGENERATION[0])
    order = json.loads((files / "order.json").read_text(encoding="utf-8"))
    if order != list(frame.image):
        raise ValueError("埋め込みキャッシュの行の並びが公式 CSV と違います")
    embeddings = np.load(files / "embeddings.npy")
    query_index = np.load(_run_dir("E02") / "query_index.npy")
    fold_id = np.load(_run_dir("E02") / "fold_id.npy")
    species = np.asarray(frame.species, dtype=str)
    predicted = np.empty(len(query_index), dtype=object)
    for number, fold in enumerate(experiment.open_folds(frame)):
        rows = np.flatnonzero(fold_id == number)
        if not np.array_equal(query_index[rows], fold.query_idx):
            raise ValueError(f"fold {number} のクエリが E02 の記録と違います")
        predicted[rows] = rank.predict_species_batch(
            embeddings[fold.query_idx], embeddings[fold.train_idx], species[fold.train_idx]
        )
    known = np.array([truth != metric.NEW_INDIVIDUAL for truth in truths])
    matches = predicted == species[query_index]
    correct = matches & known
    wrong = ~matches & known
    result: dict[str, object] = {
        "known_queries": int(known.sum()),
        "species_accuracy_known": float(correct.sum() / known.sum()),
        "species_accuracy_all": float(matches.mean()),
    }
    for name, mask in (("species_correct", correct), ("species_wrong", wrong)):
        result[name] = {
            "n": int(mask.sum()),
            "e00_known_map": float(ap["E00"][mask].mean()),
            "e02_known_map": float(ap["E02"][mask].mean()),
        }
    return result


def compute(_manifest: AnalysisManifest | None = None) -> Mapping[str, object]:
    train_rows = prepare.load_train_csv(ROOT / "data" / "train.csv")
    species_of = {row["image"]: row["species"] for row in train_rows}
    individual_of = {row["image"]: row["individual_id"] for row in train_rows}
    results: dict[str, object] = {}
    per_query: dict[str, np.ndarray] = {}
    query_names: dict[str, list[str]] = {}
    main_truths: list[str] = []
    for run in RUNS:
        ap, truths, names = _per_query_ap(_run_dir(run))
        is_new = np.array([truth == metric.NEW_INDIVIDUAL for truth in truths])
        per_query[run] = ap
        query_names[run] = names
        if run == "E00":
            main_truths = truths
        known = float(ap[~is_new].mean())
        new = float(ap[is_new].mean())
        entry: dict[str, object] = {
            "pooled": float(ap.mean()),
            "known_map": known,
            "new_map": new,
            "known_queries": int((~is_new).sum()),
            "new_queries": int(is_new.sum()),
            "new_share": float(is_new.mean()),
            # 同じクエリで全行 new_individual と答えたときの MAP@5（分割の性質を示す対照）。
            "all_new_dummy": metric.map_at_5([[metric.NEW_INDIVIDUAL]] * len(truths), truths),
        }
        for board, share in DUMMY_NEW_SHARE.items():
            entry[f"reweighted_{board}"] = (1 - share) * known + share * new
        if run == "E00":
            by_species: dict[str, dict[str, float]] = {}
            known_names = [
                name for name, flag in zip(names, is_new.tolist(), strict=True) if not flag
            ]
            known_ap = ap[~is_new]
            labels = np.array([species_of[name] for name in known_names])
            for name in sorted(set(labels.tolist())):
                mask = labels == name
                if int(mask.sum()) >= 50:
                    by_species[name] = {
                        "n": float(mask.sum()),
                        "known_map": float(known_ap[mask].mean()),
                    }
            entry["known_map_by_species_n50"] = by_species
        results[run] = entry
    diffs: dict[str, np.ndarray] = {}
    for run, base in PAIRS:
        if query_names[run] != query_names[base]:
            raise ValueError(f"{run} と {base} のクエリの並びが違います")
        diffs[f"{run}-{base}"] = per_query[run] - per_query[base]
    clusters = [individual_of[name] for name in query_names["E00"]]
    rows = _row_bootstrap(diffs)
    grouped = _cluster_bootstrap(diffs, clusters)
    results["paired_bootstrap"] = {
        key: {"mean": float(diff.mean()), "ci95": rows[key], "ci95_cluster": grouped[key]}
        for key, diff in diffs.items()
    }
    results["query_clusters"] = len(set(clusters))
    results["e02_species_filter"] = _species_split(per_query, main_truths)
    results["full_embedding_regeneration"] = _regeneration()
    return results


def _regeneration() -> dict[str, object]:
    """E00 と P6 で別々に作った画像全体の埋め込みが一致するか。比べる世代は REGENERATION で固定。"""
    first, second = (np.load(_generation(item) / "embeddings.npy") for item in REGENERATION)
    return {
        "generations": list(REGENERATION),
        "max_abs_diff": float(np.max(np.abs(first - second))),
    }


def _manifest(results: Mapping[str, object]) -> AnalysisManifest:
    data = ROOT / "data"
    return AnalysisManifest(
        analysis_id="p7",
        competition_id="081",
        input_runs={
            f"cv:{run}": {name: file_sha256(_run_dir(run) / name) for name in ARTIFACTS}
            for run in RUNS
        },
        code_files={
            (ROOT / "src" / name).relative_to(REPO_ROOT).as_posix(): file_sha256(
                ROOT / "src" / name
            )
            for name in CODE_FILES
        },
        parameters={
            "bootstrap": BOOTSTRAP,
            "seed": SEED,
            "dummy_new_share": DUMMY_NEW_SHARE,
            "regeneration": list(REGENERATION),
        },
        results=results,
        external_outputs={
            "data/train.csv": file_sha256(data / "train.csv"),
            "data/sample_submission.csv": file_sha256(data / "sample_submission.csv"),
            **{
                (_generation(item) / name).relative_to(ROOT).as_posix(): file_sha256(
                    _generation(item) / name
                )
                for item in REGENERATION
                for name in ("embeddings.npy", "order.json")
            },
        },
    )


def main() -> None:
    bundle = ROOT / "analysis" / "p7.json"
    write_analysis_bundle(bundle, _manifest(compute()))
    verify_analysis_bundle(
        bundle,
        cv_store=RunStore(ROOT),
        repo_root=REPO_ROOT,
        external_root=ROOT,
        recompute=compute,
        require_level="analysis_reproduced",
    )
    print(
        json.dumps(
            json.loads(bundle.read_text(encoding="utf-8"))["results"], ensure_ascii=False, indent=1
        )
    )


if __name__ == "__main__":
    main()
