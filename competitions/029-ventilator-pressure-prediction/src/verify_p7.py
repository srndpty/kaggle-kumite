"""P7 レビュー後の事後検証（保存済み成果物だけを読む。学習・提出はしない）。

- `--pmatch`: P 制御の照合（P04）の復元精度・一致の重なり・置換前後の誤差を fold ごとに集計する。
  P03 の保存生予測から P04・P05 の OOF と test 予測を作り直し、保存値と一致することも確かめる。
- `--late-receipt`: Late Submission に出した CSV と、元の成果物（CV run の test_pred.npy・export・
  選定記録）とのハッシュと値の一致を集計する。F00 の提出 CSV が選定 run P04 の test_pred.npy と
  一致することの事後照合を兼ねる（export 時の直接照合は F00 の後に追加したため）。

    uv run python competitions/029-ventilator-pressure-prediction/src/verify_p7.py --pmatch --write p7-pmatch-verification
    uv run python competitions/029-ventilator-pressure-prediction/src/verify_p7.py --late-receipt --audit p7-late-receipt

既存の分析マニフェスト（analyze.py のハッシュを記録したもの）を壊さないよう、analyze.py は変えずに別ファイルにした。
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from analyze import load_oof
from data import Dataset, load_dataset, read_submission
from experiment import COMPETITION_DIR
from metric import scored_target
from postprocess import (
    P_CANDIDATES,
    PressureGrid,
    p_control_values,
    p_controller_hits,
    p_controller_match,
    postprocess_predictions,
)
from split import SPLIT_VERSION, build_splits

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.runs import RunStore

CODE_FILES = tuple(
    f"competitions/029-ventilator-pressure-prediction/src/{name}"
    for name in ("verify_p7.py", "analyze.py", "data.py", "metric.py", "postprocess.py", "split.py")
)
OUTPUTS = COMPETITION_DIR / "outputs"
RECEIPT = COMPETITION_DIR / "late_submissions.json"
RAW_RUN, SNAP_RUN, PMATCH_RUN, EXPORT_RUN = "P03", "P05", "P04", "F00"
MISMATCH_ATOL = 1e-6  # 照合値と真の pressure の差がこれを超えた時刻を誤照合と数える


def match_breakdown(
    u_in: np.ndarray, u_out: np.ndarray, grid: PressureGrid
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """照合値・置換マスクと、一致の重なり（複数候補に一致した breath・そのうち照合値が異なる breath）。"""
    values, mask = p_controller_match(u_in, u_out, grid)
    hits = p_controller_hits(u_in, u_out, grid)
    multi = np.flatnonzero(hits.sum(0) > 1)
    distinct = 0
    for i in multi:
        cands = np.flatnonzero(hits[:, i])
        recon = [
            p_control_values(u_in[i : i + 1], u_out[i : i + 1], grid, np.array([j]))[0]
            for j in cands
        ]
        if any(not np.array_equal(recon[0], r, equal_nan=True) for r in recon[1:]):
            distinct += 1
    counts = {
        "matched_breaths": int(mask.any(1).sum()),
        "multi_candidate_breaths": len(multi),
        "distinct_reconstruction_breaths": distinct,
    }
    return values, mask, counts


def compute_pmatch(store: RunStore, data: Dataset) -> dict[str, object]:
    b, p = data.train, data.pressure
    splits = build_splits(b)
    oof_raw = store.load_array(RAW_RUN, "oof_raw.npy")
    p04, p05 = load_oof(store, PMATCH_RUN, data), load_oof(store, SNAP_RUN, data)
    folds: list[dict[str, object]] = []
    total = {
        "matched": 0,
        "scored": 0,
        "abs_err_sum": 0.0,
        "abs_err_max": 0.0,
        "p05_sum": 0.0,
        "p04_sum": 0.0,
    }
    for k, (tr, va) in enumerate(splits):
        grid = PressureGrid.fit(p[tr])
        u_in, u_out, y = b.u_in[va], b.u_out[va], p[va]
        values, mask, counts = match_breakdown(u_in, u_out, grid)
        scored = u_out == 0
        if (mask & ~scored).any():
            raise ValueError(f"fold {k}: 採点対象外の時刻を置き換えています")
        err = np.abs(values[mask] - y[mask])
        rebuilt, _ = postprocess_predictions(oof_raw[va], u_in, u_out, grid, "pmatch_snap")
        p05_err = np.abs(p05[va][mask] - y[mask])
        p04_err = np.abs(p04[va][mask] - y[mask])
        folds.append(
            {
                "fold": k,
                **counts,
                "matched_steps": int(mask.sum()),
                "scored_steps": int(scored.sum()),
                "matched_share": float(mask.sum() / scored.sum()),
                "reconstruction_mae": float(err.mean()),
                "reconstruction_max_abs": float(err.max()),
                "mismatched_steps": int((err > MISMATCH_ATOL).sum()),
                "mismatched_breaths": int(
                    (np.where(mask, np.abs(values - y), 0.0) > MISMATCH_ATOL).any(1).sum()
                ),
                "p05_mae_on_matched": float(p05_err.mean()),
                "p04_mae_on_matched": float(p04_err.mean()),
                "unmatched_identical_p04_p05": bool(
                    np.array_equal(p04[va][~mask & scored], p05[va][~mask & scored])
                ),
                "p04_rebuilt_from_p03_raw": bool(
                    np.array_equal(
                        scored_target(rebuilt, u_out), scored_target(p04[va], u_out), equal_nan=True
                    )
                ),
                "p05_rebuilt_from_p03_raw": bool(
                    np.array_equal(
                        scored_target(grid.snap(oof_raw[va]), u_out),
                        scored_target(p05[va], u_out),
                        equal_nan=True,
                    )
                ),
            }
        )
        total["matched"] += int(mask.sum())
        total["scored"] += int(scored.sum())
        total["abs_err_sum"] += float(err.sum())
        total["abs_err_max"] = max(total["abs_err_max"], float(err.max()))
        total["p05_sum"] += float(p05_err.sum())
        total["p04_sum"] += float(p04_err.sum())

    full_grid = PressureGrid.fit(p)
    t = data.test
    _, t_mask, t_counts = match_breakdown(t.u_in, t.u_out, full_grid)
    test_raw = store.load_array(RAW_RUN, "test_raw.npy")
    t04 = store.load_array(PMATCH_RUN, "test_pred.npy")
    t05 = store.load_array(SNAP_RUN, "test_pred.npy")
    t_rebuilt, _ = postprocess_predictions(test_raw, t.u_in, t.u_out, full_grid, "pmatch_snap")
    return {
        "candidates": len(P_CANDIDATES),
        "mismatch_atol": MISMATCH_ATOL,
        "folds": folds,
        "oof_total": {
            "matched_steps": total["matched"],
            "scored_steps": total["scored"],
            "matched_share": total["matched"] / total["scored"],
            "reconstruction_mae": total["abs_err_sum"] / total["matched"],
            "reconstruction_max_abs": total["abs_err_max"],
            "p05_mae_on_matched": total["p05_sum"] / total["matched"],
            "p04_mae_on_matched": total["p04_sum"] / total["matched"],
        },
        "test": {
            **t_counts,
            "matched_steps": int(t_mask.sum()),
            "differs_only_where_matched": bool(np.array_equal(t04[~t_mask], t05[~t_mask])),
            "p04_rebuilt_from_p03_raw": bool(np.array_equal(t_rebuilt, t04)),
            "p05_rebuilt_from_p03_raw": bool(np.array_equal(full_grid.snap(test_raw), t05)),
        },
    }


def _submission(receipt: dict[str, object], ref: int) -> dict[str, object]:
    subs = receipt["submissions"]
    assert isinstance(subs, list)
    found = [s for s in subs if isinstance(s, dict) and s.get("ref") == ref]
    if len(found) != 1:
        raise ValueError(f"提出記録に ref {ref} がちょうど 1 件ありません")
    return found[0]


def compute_late_receipt(
    store: RunStore, export_store: RunStore, data: Dataset
) -> dict[str, object]:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))

    def compare(csv: Path, pred: np.ndarray, sub: dict[str, object]) -> dict[str, object]:
        saved = read_submission(csv, data.test, data.sample_ids)
        sha = file_sha256(csv)
        if sha != sub["file_sha256"]:
            raise ValueError(f"{csv.name}: ハッシュが提出記録と一致しません")
        return {
            "file_sha256": sha,
            "file_bytes": csv.stat().st_size,
            "max_abs_vs_test_pred": float(np.abs(saved - pred).max()),
        }

    e00 = _submission(receipt, 60200613)
    e00_link = {
        "run": "E00",
        "test_pred_sha256": store.record("E00").artifacts["test_pred.npy"],
        **compare(
            OUTPUTS / "late" / "E00-foldavg.csv", store.load_array("E00", "test_pred.npy"), e00
        ),
    }
    f00 = _submission(receipt, 60217426)
    export_rec = export_store.record(EXPORT_RUN)
    meta = json.loads(
        export_store.artifact_path(EXPORT_RUN, "export_meta.json").read_text(encoding="utf-8")
    )
    selection = json.loads((OUTPUTS / "selection-p6.json").read_text(encoding="utf-8"))
    winner = str(selection["winner"])
    if meta["winner"] != winner or meta["model_run"] != RAW_RUN or winner != PMATCH_RUN:
        raise ValueError("export・選定記録・提出記録の勝者が一致しません")
    f00_link = {
        "export": EXPORT_RUN,
        "winner": winner,
        "model_run": RAW_RUN,
        "selection_receipt_sha256": file_sha256(OUTPUTS / "selection-p6.json"),
        "export_selection_sha256": export_rec.artifacts["selection.json"],
        "export_evidence_sha256": export_rec.artifacts["export_evidence.json"],
        "export_submission_sha256": export_rec.artifacts["submission.csv"],
        "winner_test_pred_sha256": store.record(winner).artifacts["test_pred.npy"],
        "model_run_test_raw_sha256": store.record(RAW_RUN).artifacts["test_raw.npy"],
        "export_raw_parity_max_abs": meta["raw_parity_max_abs"],
        **compare(
            export_store.artifact_path(EXPORT_RUN, "submission.csv"),
            store.load_array(winner, "test_pred.npy"),
            f00,
        ),
    }
    return {
        "observation_sha256": file_sha256(OUTPUTS / "late" / "kaggle_observation.json"),
        "60200613": e00_link,
        "60217426": f00_link,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pmatch", action="store_true")
    group.add_argument("--late-receipt", action="store_true")
    parser.add_argument("--write", metavar="ANALYSIS_ID")
    parser.add_argument("--audit", metavar="ANALYSIS_ID")
    args = parser.parse_args(argv)

    data = load_dataset()
    store = RunStore(COMPETITION_DIR)
    export_store = RunStore(OUTPUTS / "exports")
    compute: Callable[[], dict[str, object]]
    if args.pmatch:
        input_runs = {
            RAW_RUN: {
                n: store.record(RAW_RUN).artifacts[n] for n in ("oof_raw.npy", "test_raw.npy")
            },
            **{
                r: {n: store.record(r).artifacts[n] for n in ("oof.npy", "test_pred.npy")}
                for r in (SNAP_RUN, PMATCH_RUN)
            },
        }
        external: dict[str, str] = {}
        params: dict[str, object] = {"pmatch": [RAW_RUN, SNAP_RUN, PMATCH_RUN]}

        def compute() -> dict[str, object]:
            return compute_pmatch(store, data)

    else:
        input_runs = {
            "E00": {"test_pred.npy": store.record("E00").artifacts["test_pred.npy"]},
            PMATCH_RUN: {"test_pred.npy": store.record(PMATCH_RUN).artifacts["test_pred.npy"]},
            RAW_RUN: {"test_raw.npy": store.record(RAW_RUN).artifacts["test_raw.npy"]},
            f"export:{EXPORT_RUN}": {
                n: export_store.record(EXPORT_RUN).artifacts[n]
                for n in (
                    "export_evidence.json",
                    "export_meta.json",
                    "selection.json",
                    "submission.csv",
                )
            },
        }
        external = {
            rel: file_sha256(OUTPUTS / rel)
            for rel in ("late/E00-foldavg.csv", "late/kaggle_observation.json", "selection-p6.json")
        }
        params = {"late_receipt": RECEIPT.name}

        def compute() -> dict[str, object]:
            return compute_late_receipt(store, export_store, data)

    analysis_id = args.write or args.audit
    if analysis_id is None:
        print(json.dumps(compute(), ensure_ascii=False, indent=1))
        return 0
    contract: AnalysisInputContract = {
        "analysis_id": analysis_id,
        "competition_id": "029",
        "input_runs": input_runs,
        "code_files": {rel: file_sha256(REPO_ROOT / rel) for rel in CODE_FILES},
        "parameters": {**params, "split_version": SPLIT_VERSION, "data_hash": data.data_hash},
        "external_outputs": external,
    }
    path = COMPETITION_DIR / "analysis" / f"{analysis_id}.json"
    if args.write:
        if path.exists():
            raise FileExistsError(f"既存の分析マニフェストは上書きしません: {path}")
        results = compute()
        write_analysis_bundle(path, AnalysisManifest(**contract, results=results))
        print(json.dumps(results, ensure_ascii=False, indent=1))
        print(f"written: {path}")
        return 0
    report = audit_analysis_bundle(
        path,
        cv_store=store,
        export_store=export_store,
        repo_root=REPO_ROOT,
        external_root=OUTPUTS,
        recompute=lambda _m: compute(),
        require_level="analysis_reproduced",
        expected_inputs=contract,
    )
    print(f"audited: {path} level={report.level}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
