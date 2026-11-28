"""月間ホールドアウトの比較、モデル選定、提出 export。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import polars as pl
from features import BASE, BLOCKS, CUTOFFS, ID, TARGET
from prepare import COMP, load_snapshots

from kumite.crossfit import FoldOutput, cross_fit_splits, split_roles
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256
from kumite.quality_gates import (
    SelectionPlan,
    SourceSpec,
    dense_oof,
    publish_export,
    reserve_cv,
    select_runs,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

SEED = 42
ROUNDS = 300
SETTINGS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "seed": SEED,
    "num_threads": 6,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}
HYPOTHESES = {
    "E00": "締切時点の直近取引から解約を推定する",
    "E01": "長期的な契約習慣が直近取引を補う",
    "E02": "最近の取引や取消が解約の兆候を捉える",
    "E03": "契約状態の変化が予測を補う",
    "E04": "直近の取消からの経過日数が解約予測を補う",
}
SHARED = (
    "__init__",
    "crossfit",
    "cv_run",
    "experiments",
    "paths",
    "provenance",
    "quality_gates",
    "runs",
    "source_audit",
)


def check_scores(scores: np.ndarray, rows: int) -> None:
    if scores.shape != (rows,) or not (np.isfinite(scores) & (scores >= 0) & (scores <= 1)).all():
        raise ValueError("解約確率の形状または値が不正です")


def point_loss(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    check_scores(scores, len(labels))
    if labels.ndim != 1 or not len(labels) or not np.isin(labels, [0, 1]).all():
        raise ValueError("解約ラベルが不正です")
    prob = np.clip(scores, 1e-15, 1 - 1e-15)
    return np.where(labels == 1, -np.log(prob), -np.log1p(-prob))


def logloss(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(point_loss(labels, scores).mean())


def purpose(run_id: str) -> str:
    trial, _, suffix = run_id.partition("-")
    if (
        trial not in BLOCKS
        or suffix not in {"", "final", "external", "repro"}
        or (suffix == "external" and trial != "E00")
    ):
        raise ValueError(f"未知の run ID: {run_id}")
    return trial


def source(plan: Path, trial: str) -> SourceSpec:
    local = [
        Path(__file__),
        *(COMP / "src" / n for n in ("features.py", "prepare.py")),
        COMP / "quality-gates.toml",
        plan,
    ]
    return SourceSpec(
        REPO_ROOT,
        (
            *(p.relative_to(REPO_ROOT).as_posix() for p in local),
            *(f"src/kumite/{name}.py" for name in SHARED),
            "pyproject.toml",
            "uv.lock",
        ),
        {
            "trial": trial,
            "model": SETTINGS,
            "rounds": ROUNDS,
            "cutoffs": [day.isoformat() for day in CUTOFFS],
        },
        import_roots=("src", (COMP / "src").relative_to(REPO_ROOT).as_posix()),
    )


def evaluation_for(feb: pl.DataFrame, mar: pl.DataFrame, digest: str):
    labels = np.concatenate([feb[TARGET].to_numpy(), mar[TARGET].to_numpy()])
    splits = [(np.arange(feb.height), np.arange(feb.height, len(labels)))]
    evaluation = Evaluation(
        "036",
        "LogLoss",
        False,
        logloss,
        digest,
        "official-month-v1",
        array_sha256(split_roles(len(labels), splits)),
        SEED,
    )
    return labels, splits, evaluation


def fit(trial: str, train: pl.DataFrame) -> lgb.Booster:
    return lgb.train(
        SETTINGS,
        lgb.Dataset(train.select(*BASE, *BLOCKS[trial]).to_numpy(), label=train[TARGET].to_numpy()),
        num_boost_round=ROUNDS,
    )


def predict(model: lgb.Booster, trial: str, frame: pl.DataFrame) -> np.ndarray:
    scores = np.asarray(model.predict(frame.select(*BASE, *BLOCKS[trial]).to_numpy()), dtype=float)
    check_scores(scores, frame.height)
    return scores


def run(
    run_id: str,
    plan_path: Path,
    plan: SelectionPlan,
    feb: pl.DataFrame,
    mar: pl.DataFrame,
    digest: str,
) -> None:
    if run_id not in plan.candidates:
        raise ValueError(f"未登録の候補: {run_id}")
    trial = purpose(run_id)
    labels, splits, evaluation = evaluation_for(feb, mar, digest)
    store, spec = RunStore(COMP), source(plan_path, trial)

    def fold(train_idx: np.ndarray, valid_idx: np.ndarray) -> FoldOutput:
        if not np.array_equal(train_idx, np.arange(feb.height)) or not np.array_equal(
            valid_idx, np.arange(feb.height, feb.height + mar.height)
        ):
            raise ValueError("固定月分割と学習・検証インデックスが一致しません")
        start = perf_counter()
        booster = fit(trial, feb)
        scores = predict(booster, trial, mar)
        return FoldOutput(scores, np.empty(0), {"fit_predict_sec": perf_counter() - start})

    with reserve_cv(store, run_id, spec, {}, plan) as (reservation, evidence):
        start = perf_counter()
        result = cross_fit_splits(len(labels), splits, fold)
        publish_cv_run(
            store,
            reservation,
            evaluation,
            Trial(HYPOTHESES[trial], trial, "LightGBM", "official-v1", {"trial": trial}),
            labels,
            splits,
            result,
            perf_counter() - start,
            lambda _: None,
            save_query=False,
            gate=(spec, evidence, labels.shape),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "export"))
    parser.add_argument("--plan", type=Path, default=COMP / "selection-plan.json")
    parser.add_argument("--run-ids", nargs="+")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--export-id")
    args = parser.parse_args()
    path = args.plan.resolve()
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    plan = SelectionPlan(tuple(raw["candidates"]), float(raw["tolerance"]))
    (feb, mar), digest = load_snapshots("feb", "mar")
    if args.action == "cv":
        for run_id in args.run_ids or plan.candidates:
            run(run_id, path, plan, feb, mar, digest)
        return
    if not args.receipt:
        parser.error("--receipt が必要です")
    store = RunStore(COMP)
    for candidate in plan.candidates:
        if store.record(candidate).params["trial"] != purpose(candidate):
            raise ValueError(f"候補と実験設定が一致しません: {candidate}")
    labels, splits, evaluation = evaluation_for(feb, mar, digest)
    assess = dense_oof(
        labels, splits, logloss, expected_shape=labels.shape, data_hash=evaluation.data_hash
    )
    if args.action == "select":
        selection = select_runs(store, plan, assess)
        write_selection(args.receipt, selection)
        print(selection)
        return
    if not args.export_id:
        parser.error("--export-id が必要です")
    choice = verify_selection(store, plan, args.receipt, assess)
    trial = purpose(choice.winner)
    (apr,), april_digest = load_snapshots("apr")
    provenance = {"cv_identity": digest, "inference_identity": april_digest}

    def write(output: Path, _record: object) -> None:
        scores = predict(fit(trial, pl.concat([feb, mar])), trial, apr)
        apr.select(ID).with_columns(pl.Series(TARGET, scores)).write_csv(output / "submission.csv")
        (output / "input-provenance.json").write_text(
            json.dumps(provenance, sort_keys=True), encoding="utf-8"
        )

    def validate(output: Path) -> None:
        frame = pl.read_csv(output / "submission.csv", schema_overrides={ID: pl.String})
        if frame.columns != [ID, TARGET] or not frame[ID].equals(apr[ID]):
            raise ValueError("提出 ID または列順が不正です")
        check_scores(frame[TARGET].to_numpy(), apr.height)
        if json.loads((output / "input-provenance.json").read_text(encoding="utf-8")) != provenance:
            raise ValueError("提出入力の来歴が一致しません")

    print(
        publish_export(
            store,
            args.export_id,
            plan=plan,
            receipt=args.receipt,
            assess=assess,
            source=source(path, trial),
            write=write,
            required_outputs=("submission.csv", "input-provenance.json"),
            validate_outputs=validate,
        )
    )


if __name__ == "__main__":
    main()
