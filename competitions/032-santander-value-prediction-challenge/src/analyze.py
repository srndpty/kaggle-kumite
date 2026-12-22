"""保存 OOF の再採点と集計。学習済みの成果物だけを読む（`row-split` だけは診断用に学習する）。

    uv run python .../analyze.py pairs E00:E01 E01:E02 --write p4-bootstrap
    uv run python .../analyze.py selection selection.toml --write p4-selection
    uv run python .../analyze.py errors E03 --write p7-errors
    uv run python .../analyze.py late E00 R00 P00 --write p7-late
    uv run python .../analyze.py integrity P00 R00 --write p7-integrity
    uv run python .../analyze.py row-split E00 --write p3-row-split

`--write` は新規作成だけ、`--audit` は保存した集計を作り直して照合するだけ。
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from typing import Any

import numpy as np
from data import read_submission
from evaluation import evaluate_oof
from experiment import (
    COMPETITION_DIR,
    COMPETITION_ID,
    SOURCE_FILES,
    Context,
    check_saved_recovery,
    finalize,
    load_context,
    load_plan,
    selection_contract,
)
from invariants import fit_on_rows
from late import expect, match_local_file, match_official
from metric import rmsle_log
from recovery import check_same
from split import SPLIT_VERSION, build_folds, build_inner
from training import build_inputs, load_model, model_file_name, predict, train_folds

from kumite.bootstrap import group_bootstrap_diff
from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.crossfit import folds_to_splits
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.quality_gates import audit_export, select_runs, verify_selection
from kumite.runs import RunStore

COMP_REL = COMPETITION_DIR.relative_to(REPO_ROOT).as_posix()
CODE_FILES = tuple(
    f"{COMP_REL}/{f}" for f in (*SOURCE_FILES, "src/late.py", "src/analyze.py") if f.endswith(".py")
)
ARRAYS = ("oof.npy", "test_pred.npy", "oof_recovered.npy", "test_recovered.npy")


def load_oof(store: RunStore, ctx: Context, run_id: str) -> tuple[np.ndarray, np.ndarray]:
    """記録のデータ・分割・スコア・復元値を照合してから (OOF, 復元できた行) を返す。

    復元できた行は、どの run でも正規の集合（`Context.recovery`）を使う。
    """
    record = store.record(run_id)
    if (record.data_hash, record.split_hash) != (ctx.data.data_hash, ctx.split_hash):
        raise ValueError(f"{run_id}: データまたは分割が違います")
    oof = store.load_array(run_id, "oof.npy")
    if abs(rmsle_log(ctx.data.y, oof) - record.oof_score) > 1e-12:
        raise ValueError(f"{run_id}: 再計算したスコアが記録と違います")
    check_saved_recovery(store, ctx, run_id)
    return oof, ctx.recovery.known


def pairs(store: RunStore, ctx: Context, args: Sequence[str]) -> dict[str, object]:
    """鎖単位のペア bootstrap。全行と、復元できない行のそれぞれで差（後 − 前）を出す。"""
    log_y = np.log1p(ctx.data.y)
    out: dict[str, object] = {}
    for pair in args:
        (base, known), (other, _) = (load_oof(store, ctx, r) for r in pair.split(":"))
        rows = {"all_rows": np.ones(len(known), dtype=bool), "unrecovered_rows": ~known}
        out[pair] = {
            name: asdict(
                group_bootstrap_diff(
                    (base[m] - log_y[m]) ** 2, (other[m] - log_y[m]) ** 2, ctx.chain[m]
                )
            )
            | {
                "folds_improved": int(
                    sum(
                        rmsle_log(ctx.data.y[f], other[f]) < rmsle_log(ctx.data.y[f], base[f])
                        for f in (m & (ctx.folds == k) for k in range(len(ctx.splits)))
                    )
                )
            }
            for name, m in rows.items()
        }
    return out


def evaluation_of(store: RunStore, ctx: Context, run_id: str) -> dict[str, object]:
    oof, known = load_oof(store, ctx, run_id)
    rates = ctx.test_rates(store.load_array(run_id, "test_recovered.npy"))
    return evaluate_oof(ctx.data.y, oof, known, ctx.folds, rates)


def selection(store: RunStore, ctx: Context, args: Sequence[str]) -> dict[str, object]:
    """計画の全候補の評価と、共通ゲートの勝者・このコンペの選定契約。"""
    (plan_file,) = args
    bundle = load_plan(plan_file)
    chosen = select_runs(store, bundle.to_selection_plan(), ctx.assess())
    return {
        "winner": chosen.winner,
        "contract": selection_contract(store, ctx, bundle, None, chosen.winner),
        "evaluation": {c: evaluation_of(store, ctx, c) for c in bundle.candidates},
    }


def errors(store: RunStore, ctx: Context, args: Sequence[str]) -> dict[str, object]:
    """復元できない行の誤差を、非ゼロ数・target の大きさ・鎖の大きさで分ける。"""
    (run_id,) = args
    oof, known = load_oof(store, ctx, run_id)
    y = ctx.data.y
    rest = ~known
    residual = oof - np.log1p(y)
    size = np.bincount(ctx.structure.chain)[ctx.chain]
    nonzero = (ctx.data.train_x != 0).sum(axis=1)

    def table(value: np.ndarray, edges: Sequence[float]) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for low, high in itertools.pairwise(edges):
            m = rest & (value >= low) & (value < high)
            if m.any():
                rows.append(
                    {
                        "from": float(low),
                        "to": None if np.isinf(high) else float(high),
                        "rows": int(m.sum()),
                        "rmsle": rmsle_log(y[m], oof[m]),
                        "bias": float(residual[m].mean()),
                    }
                )
        return rows

    squared = np.sort(residual[rest] ** 2)[::-1]
    constant = np.full(len(y), np.log1p(y).mean())
    return {
        "run": run_id,
        "constant_rmsle_unrecovered": rmsle_log(y[rest], constant[rest]),
        "unrecovered_rmsle": rmsle_log(y[rest], oof[rest]),
        "by_nonzero_count": table(nonzero, (0, 10, 30, 100, 300, np.inf)),
        "by_target": table(y, (0, 1e5, 1e6, 1e7, np.inf)),
        "by_chain_size": table(size, (1, 2, 3, 6, 20, np.inf)),
        "top_10_percent_share": float(squared[: len(squared) // 10].sum() / squared.sum()),
    }


def row_split(store: RunStore, ctx: Context, args: Sequence[str]) -> dict[str, object]:
    """診断: 同じ設定を、鎖を無視した行単位の 5-fold（内側も行単位）で学習したときの楽観幅。"""
    (run_id,) = args
    bundle = load_plan(str(store.record(run_id).params["plan"]))
    spec = bundle.recipes[run_id].spec
    if spec is None:
        raise ValueError("学習するレシピを指定してください")
    y, row = ctx.data.y, np.arange(ctx.data.n_train)
    folds = build_folds(y, row)
    splits = folds_to_splits(folds)
    inners = [build_inner(y[train], row, train) for train, _ in splits]
    common = bundle.common
    made = train_folds(
        ctx.data, ctx.x, ctx.structure, splits, inners, spec, common["lgb_params"], common["seed"]
    )
    oof = finalize(made.oof_raw, made.oof_recovered, replace=False)
    # 評価する行の集合は、正規の鎖単位 CV のもの。行単位の CV でも同じ値が読めることを確かめる
    check_same(ctx.recovery.oof, made.oof_recovered, "行単位分割の OOF ")
    known = ctx.recovery.known
    return {
        "run": run_id,
        "chain_split": evaluate_oof(y, load_oof(store, ctx, run_id)[0], known, ctx.folds, {}),
        "row_split": evaluate_oof(y, oof, known, folds, {}),
        "rounds": [i["rounds"] for i in made.info],
    }


def integrity(store: RunStore, ctx: Context, args: Sequence[str]) -> dict[str, object]:
    """公開済みの run に、後から足した検査を通す（読み取り専用）。

    復元値を正規の値と照合し、最終の予測を生予測と正規の復元値から作り直す。学習した run は、保存した
    モデルで fold ごとに予測し直し、平均する前の生予測を検査したうえで、保存した生予測と照合する。
    """
    n = ctx.data.n_train
    out: dict[str, object] = {}
    for run_id in args:
        load_oof(store, ctx, run_id)
        params = store.record(run_id).params
        replaced = params["parent"] is not None
        raw = {name: store.load_array(run_id, f"{name}_raw.npy") for name in ("oof", "test")}
        for name, saved, recovered in (
            ("oof", "oof.npy", ctx.recovery.oof),
            ("test", "test_pred.npy", ctx.recovery.test),
        ):
            made = finalize(raw[name], recovered, replaced)
            if not np.array_equal(made, store.load_array(run_id, saved)):
                raise ValueError(f"{run_id}: 作り直した {saved} が保存した値と違います")
        found: dict[str, object] = {"recovery": check_saved_recovery(store, ctx, run_id)}
        if not replaced:
            spec = load_plan(str(params["plan"])).recipes[run_id].spec
            assert spec is not None
            again = {"oof": np.full(n, np.nan), "test": np.zeros(len(ctx.data.test_x))}
            ranges: list[dict[str, list[float]]] = []
            for k, (train_idx, valid_idx) in enumerate(ctx.splits):
                state = fit_on_rows(ctx.x, ctx.structure, ctx.data.y, train_idx)
                rows = {"valid": valid_idx, "test": np.arange(n, len(ctx.x))}
                inputs = build_inputs(ctx.x, ctx.structure, ctx.data.y, state, spec, rows).others
                model = load_model(store.artifact_path(run_id, model_file_name(k)))
                fold = {name: predict(model, inputs[name]) for name in rows}
                again["oof"][valid_idx] = fold["valid"]
                again["test"] += fold["test"] / len(ctx.splits)
                ranges.append({name: [float(v.min()), float(v.max())] for name, v in fold.items()})
            gap = {name: float(np.abs(again[name] - raw[name]).max()) for name in raw}
            if max(gap.values()) > 1e-9:
                raise ValueError(f"{run_id}: 再推論が保存した生予測と違います（{gap}）")
            found |= {"fold_raw_log_range": ranges, "replay_max_abs_diff": gap}
        out[run_id] = found
    return out


EXPORTS = {"R00": "F00"}  # 提出した run のうち、正式な export から提出したもの
EXPORT_PLAN, EXPORT_RECEIPT = "selection-p6.toml", "outputs/selection-p6.json"
EXPORT_DIR = "outputs/exports"
LATE_RECORDS = ("p0_submission.json", "late_submissions.json", "kaggle_submissions.json")


def read_record(name: str) -> dict[str, Any]:
    return json.loads((COMPETITION_DIR / name).read_text(encoding="utf-8"))


def check_export(
    store: RunStore, ctx: Context, run_id: str, row: Mapping[str, Any]
) -> dict[str, object]:
    """提出した CSV が正式な export の成果物そのもので、その export が選定の勝者から作られたこと。"""
    export_id, ref = row["export"], row["submission_ref"]
    exports = RunStore(COMPETITION_DIR / EXPORT_DIR)
    receipt = COMPETITION_DIR / EXPORT_RECEIPT
    chosen = verify_selection(
        store, load_plan(EXPORT_PLAN).to_selection_plan(), receipt, ctx.assess()
    )
    expect(ref, "選定の勝者", chosen.winner, run_id)
    artifacts = exports.record(export_id).artifacts
    for name, digest in artifacts.items():
        expect(
            ref,
            f"{export_id} の {name}",
            file_sha256(exports.artifact_path(export_id, name)),
            digest,
        )
    expect(ref, "export の submission.csv", artifacts["submission.csv"], row["file_sha256"])
    expect(ref, "export の選定記録", artifacts["selection.json"], file_sha256(receipt))
    meta = json.loads(exports.artifact_path(export_id, "export_meta.json").read_text("utf-8"))
    model_run = store.record(run_id).params["parent"]
    expect(ref, "export の勝者", (meta["winner"], meta["model_run"]), (run_id, model_run))
    models = {n: h for n, h in store.record(model_run).artifacts.items() if n.startswith("model_")}
    expect(
        ref,
        "export のモデル",
        {n: h for n, h in artifacts.items() if n.startswith("model_")},
        models,
    )
    report = audit_export(exports, export_id, require_level="sealed_identity")
    return {"id": export_id, "level": report.level, "model_run": model_run, "artifacts": artifacts}


def late(store: RunStore, ctx: Context, args: Sequence[str]) -> dict[str, object]:
    """提出記録を、Kaggle の提出一覧・手元の CSV・元の run の予測・正式な export と照合する。"""
    p0, receipt, official = (read_record(name) for name in LATE_RECORDS)
    observed_sha256 = file_sha256(COMPETITION_DIR / LATE_RECORDS[2])
    if receipt["official_sha256"] != observed_sha256:
        raise ValueError("Kaggle の提出一覧のハッシュが記録と違います")
    match_official([p0, *receipt["submissions"]], official["submissions"])
    rows = {row["run"]: row for row in receipt["submissions"]}
    if len(rows) != len(receipt["submissions"]) or set(rows) != set(args):
        raise ValueError(f"提出記録の run が違います: {sorted(rows)}")
    if {r: row["export"] for r, row in rows.items() if "export" in row} != EXPORTS:
        raise ValueError("export から提出した run の記録が違います")
    out: dict[str, object] = {}
    for run_id in args:
        row, path = rows[run_id], COMPETITION_DIR / rows[run_id]["local_path"]
        match_local_file(row, path)
        target = read_submission(path, ctx.data.sample_ids)
        gap = float(np.abs(np.log1p(target) - store.load_array(run_id, "test_pred.npy")).max())
        if gap > 1e-9:
            raise ValueError(f"{run_id}: 提出の値が run の予測と違います（{gap}）")
        cv = evaluation_of(store, ctx, run_id)
        found: dict[str, object] = {
            "submission_ref": row["submission_ref"],
            "max_abs_log_diff": gap,
            "cv": {k: cv[k] for k in ("pooled", "unrecovered_rows", "weighted")},
            "public": row["public_score"],
            "private": row["private_score"],
        }
        if run_id in EXPORTS:
            found["export"] = check_export(store, ctx, run_id, row)
        out[run_id] = found
    return out


def late_input_files() -> dict[str, str]:
    """照合に使う、run の成果物以外のファイル。分析 Manifest の入力に固定する。"""
    receipt = read_record("late_submissions.json")
    names = [*LATE_RECORDS, EXPORT_PLAN, EXPORT_RECEIPT]
    names += [row["local_path"] for row in receipt["submissions"]]
    exports = RunStore(COMPETITION_DIR / EXPORT_DIR)
    files = {name: COMPETITION_DIR / name for name in names}
    for export_id in EXPORTS.values():
        for name in (
            "submission.csv",
            "selection.json",
            "export_meta.json",
            "export_evidence.json",
        ):
            files[f"{EXPORT_DIR}/{export_id}/{name}"] = exports.artifact_path(export_id, name)
    return {name: file_sha256(path) for name, path in sorted(files.items())}


KINDS: dict[str, Callable[[RunStore, Context, Sequence[str]], dict[str, object]]] = {
    "pairs": pairs,
    "selection": selection,
    "errors": errors,
    "integrity": integrity,
    "late": late,
    "row-split": row_split,
}


def input_run_ids(kind: str, args: Sequence[str]) -> list[str]:
    if kind == "selection":
        return list(load_plan(args[0]).candidates)
    return sorted({r for a in args for r in a.split(":")})


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=sorted(KINDS))
    parser.add_argument("args", nargs="+")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", metavar="ID")
    mode.add_argument("--audit", metavar="ID")
    options = parser.parse_args(argv)
    analysis_id = options.write or options.audit
    path = COMPETITION_DIR / "analysis" / f"{analysis_id}.json"
    if options.write and path.exists():
        raise FileExistsError(f"{path} は既にあります。別の ID を使ってください")

    ctx = load_context()
    store = RunStore(COMPETITION_DIR)

    def input_names(run_id: str) -> Sequence[str]:
        return sorted(store.record(run_id).artifacts) if options.kind == "integrity" else ARRAYS

    contract: AnalysisInputContract = {
        "analysis_id": analysis_id,
        "competition_id": COMPETITION_ID,
        "input_runs": {
            r: {name: file_sha256(store.artifact_path(r, name)) for name in input_names(r)}
            for r in input_run_ids(options.kind, options.args)
        },
        "code_files": {f: file_sha256(REPO_ROOT / f) for f in CODE_FILES},
        "parameters": {
            "kind": options.kind,
            "args": list(options.args),
            "split_version": SPLIT_VERSION,
            "data_hash": ctx.data.data_hash,
            **({"input_files": late_input_files()} if options.kind == "late" else {}),
        },
        "external_outputs": {},
    }
    results = KINDS[options.kind](store, ctx, options.args)
    if options.write:
        write_analysis_bundle(path, AnalysisManifest(**contract, results=results))
        print(json.dumps(results, ensure_ascii=False, indent=1))
        return
    report = audit_analysis_bundle(
        path,
        cv_store=store,
        repo_root=REPO_ROOT,
        recompute=lambda _: results,
        require_level="analysis_reproduced",
        expected_inputs=contract,
    )
    print(f"一致しました: {path}（{report.level}）")


if __name__ == "__main__":
    main()
