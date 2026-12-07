"""P7 の集計。保存済み OOF から、未知割合を変えた重み付け・種別の既知 MAP・ペア差の bootstrap を出す。

選定には使わない。結果は `analysis/p7.json`（AnalysisManifest）に書き、再計算で照合する。
"""

import json
from collections.abc import Mapping
from pathlib import Path

import metric
import numpy as np
import prepare

from kumite.contracts import AnalysisManifest, verify_analysis_bundle, write_analysis_bundle
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.runs import RunStore

ROOT = Path(__file__).resolve().parents[1]
RUNS = ("E00", "E01", "E02", "E03", "E00R")
ARTIFACTS = ("rankings.npy", "truth.npy", "vocab.json", "names.json")
BOOTSTRAP = 2000
SEED = 42
# 全行 new_individual のダミー提出の Late スコア。テストの new_individual の割合に等しい。
DUMMY_NEW_SHARE = {"public": 0.11280, "private": 0.13692}


def _per_query_ap(run_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """クエリごとの AP@5、未知クエリかどうか、クエリ画像名。"""
    vocab = json.loads((run_dir / "vocab.json").read_text(encoding="utf-8"))
    names = json.loads((run_dir / "names.json").read_text(encoding="utf-8"))
    rankings = np.load(run_dir / "rankings.npy")
    truth = np.load(run_dir / "truth.npy")
    predictions = [[vocab[c] if c >= 0 else "" for c in row.tolist()] for row in rankings]
    truths = [vocab[int(c)] for c in truth.tolist()]
    hits = metric.hits_at_k(predictions, truths)
    ranks = np.argmax(hits, axis=1) + 1
    ap = np.where(hits.any(axis=1), 1.0 / ranks, 0.0)
    is_new = np.array([t == metric.NEW_INDIVIDUAL for t in truths])
    return ap, is_new, [str(n) for n in names]


def compute(_manifest: AnalysisManifest | None = None) -> Mapping[str, object]:
    species_of = {
        row["image"]: row["species"] for row in prepare.load_train_csv(ROOT / "data" / "train.csv")
    }
    results: dict[str, object] = {}
    per_query: dict[str, np.ndarray] = {}
    for run in RUNS:
        ap, is_new, names = _per_query_ap(ROOT / "outputs" / "runs" / run)
        per_query[run] = ap
        known = float(ap[~is_new].mean())
        new = float(ap[is_new].mean())
        entry: dict[str, object] = {
            "pooled": float(ap.mean()),
            "known_map": known,
            "new_map": new,
            "known_queries": int((~is_new).sum()),
            "new_queries": int(is_new.sum()),
            "new_share": float(is_new.mean()),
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
    # E01 - E00 などのペア差。クエリ行を復元抽出する（fold は学習データが重なるので独立ではない）。
    rng = np.random.Generator(np.random.PCG64(SEED))
    n = len(per_query["E00"])
    draws = rng.integers(0, n, size=(BOOTSTRAP, n))
    paired: dict[str, object] = {}
    for run in ("E01", "E02", "E03"):
        diff = per_query[run] - per_query["E00"]
        sample = diff[draws].mean(axis=1)
        paired[f"{run}-E00"] = {
            "mean": float(diff.mean()),
            "ci95": [float(np.quantile(sample, 0.025)), float(np.quantile(sample, 0.975))],
        }
    results["paired_bootstrap"] = paired
    return results


def _manifest(results: Mapping[str, object]) -> AnalysisManifest:
    store_root = ROOT / "outputs" / "runs"
    return AnalysisManifest(
        analysis_id="p7",
        competition_id="081",
        input_runs={
            f"cv:{run}": {name: file_sha256(store_root / run / name) for name in ARTIFACTS}
            for run in RUNS
        },
        code_files={
            str(path.relative_to(REPO_ROOT).as_posix()): file_sha256(path)
            for path in (ROOT / "src" / "analyze.py", ROOT / "src" / "metric.py")
        },
        parameters={"bootstrap": BOOTSTRAP, "seed": SEED, "dummy_new_share": DUMMY_NEW_SHARE},
        results=results,
        external_outputs={"data/train.csv": file_sha256(ROOT / "data" / "train.csv")},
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
