"""再聴取モデルの比較、選定、提出。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import polars as pl
from features import CATEGORIES, SEED, TARGET, FoldFeatures, load_events, make_splits
from sklearn.metrics import roc_auc_score

from kumite.crossfit import FoldOutput, cross_fit_splits, split_roles
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, files_sha256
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

COMP = Path(__file__).resolve().parents[1]
DATA = COMP / "data"
ROUNDS = 300
SETTINGS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "seed": SEED,
    "num_threads": 8,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}
HYPOTHESES = {
    "E00": "初回再生経路と曲属性から再聴取を予測する",
    "E01": "学習データ内のユーザー活動量が再聴取の順位を補う",
    "E02": "学習データ内の楽曲人気が再聴取の順位を補う",
    "E03": "ユーザーの同一再生経路の利用比率が個人差を捉える",
    "E04": "同じアーティストの楽曲を選ぶ傾向が再聴取の順位を補う",
}
RUN_TRIALS = {
    **{f"E{i:02}": f"E{i:02}" for i in range(4)},
    "E00-external": "E00",
    **{f"{trial}-{suffix}": trial for trial in HYPOTHESES for suffix in ("final", "repro")},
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


def trial_for(run_id: str) -> str:
    if run_id not in RUN_TRIALS:
        raise ValueError(f"未知の run ID: {run_id}")
    return RUN_TRIALS[run_id]


def validate_candidates(store: RunStore, plan: SelectionPlan) -> None:
    for run_id in plan.candidates:
        if store.record(run_id).params.get("trial") != trial_for(run_id):
            raise ValueError(f"候補と保存済みの実験設定が一致しません: {run_id}")


def train_files(data: Path) -> tuple[Path, ...]:
    return (data / "train.csv", data / "songs.csv")


def inference_files(data: Path) -> tuple[Path, ...]:
    return tuple(data / name for name in ("songs.csv", "test.csv", "sample_submission.csv"))


def check_inputs(paths: tuple[Path, ...], digest: str) -> None:
    if files_sha256(paths) != digest:
        raise ValueError("処理中に入力が変更されました")


def load_train(data: Path) -> tuple[pl.DataFrame, str]:
    paths = train_files(data)
    digest = files_sha256(paths)
    events = load_events(data, "train")
    check_inputs(paths, digest)
    return events, digest


def source(plan: Path, trial: str) -> SourceSpec:
    local = (Path(__file__), COMP / "src/features.py", COMP / "quality-gates.toml", plan)
    return SourceSpec(
        REPO_ROOT,
        (
            *(p.relative_to(REPO_ROOT).as_posix() for p in local),
            *(f"src/kumite/{name}.py" for name in SHARED),
            "pyproject.toml",
            "uv.lock",
        ),
        {"model": SETTINGS, "rounds": ROUNDS, "trial": trial},
        import_roots=("src", (COMP / "src").relative_to(REPO_ROOT).as_posix()),
    )


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def evaluation_for(events: pl.DataFrame, digest: str):
    labels = events[TARGET].to_numpy()
    splits = make_splits(events)
    return (
        labels,
        splits,
        Evaluation(
            "035",
            "ROC-AUC",
            True,
            auc,
            digest,
            "pair-group-v1",
            array_sha256(split_roles(len(labels), splits)),
            SEED,
        ),
    )


def predict(train: pl.DataFrame, query: pl.DataFrame, trial: str) -> np.ndarray:
    features = FoldFeatures(train, trial)
    x = features.transform(train, training=True)
    model = lgb.train(
        SETTINGS,
        lgb.Dataset(
            x.to_numpy().astype(np.float32),
            label=train[TARGET].to_numpy(),
            feature_name=x.columns,
            categorical_feature=list(CATEGORIES),
        ),
        num_boost_round=ROUNDS,
    )
    scores = np.asarray(model.predict(features.transform(query).to_numpy().astype(np.float32)))
    if (
        scores.shape != (query.height,)
        or not (np.isfinite(scores) & (scores >= 0) & (scores <= 1)).all()
    ):
        raise ValueError("予測の形状または確率が不正です")
    return scores


def cv(
    store: RunStore,
    path: Path,
    plan: SelectionPlan,
    events: pl.DataFrame,
    digest: str,
    run_ids: list[str],
) -> None:
    if len(set(run_ids)) != len(run_ids) or not set(run_ids) <= set(plan.candidates):
        raise ValueError("run ID は候補計画に登録された重複のない ID を指定してください")
    labels, splits, evaluation = evaluation_for(events, digest)
    paths = train_files(DATA)

    def check_before_publish(_: Path) -> None:
        check_inputs(paths, digest)

    for run_id in run_ids:
        check_inputs(paths, digest)
        trial = trial_for(run_id)
        spec = source(path, trial)

        def fold(train_idx: np.ndarray, valid_idx: np.ndarray, trial: str = trial) -> FoldOutput:
            return FoldOutput(predict(events[train_idx], events[valid_idx], trial), np.empty(0))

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
                check_before_publish,
                save_query=False,
                gate=(spec, evidence, labels.shape),
            )


def validate_submission(frame: pl.DataFrame, sample: pl.DataFrame) -> None:
    if frame.columns != ["id", TARGET] or not frame["id"].equals(sample["id"]):
        raise ValueError("提出 ID・行順または列順が公式サンプルと一致しません")
    scores = frame[TARGET].to_numpy()
    if not (np.isfinite(scores) & (scores >= 0) & (scores <= 1)).all():
        raise ValueError("提出確率が不正です")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "export"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--run-ids", nargs="+")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--export-id")
    args = parser.parse_args()
    path = args.plan.resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    plan = SelectionPlan(tuple(config["candidates"]), float(config["tolerance"]))
    events, digest = load_train(DATA)
    store = RunStore(COMP)
    if args.action == "cv":
        cv(store, path, plan, events, digest, args.run_ids or list(plan.candidates))
        return
    if not args.receipt:
        parser.error("--receipt が必要です")
    validate_candidates(store, plan)
    labels, splits, _ = evaluation_for(events, digest)
    assess = dense_oof(labels, splits, auc, expected_shape=labels.shape, data_hash=digest)
    if args.action == "select":
        selection = select_runs(store, plan, assess)
        check_inputs(train_files(DATA), digest)
        write_selection(args.receipt, selection)
        return
    if not args.export_id:
        parser.error("--export-id が必要です")
    choice = verify_selection(store, plan, args.receipt, assess)
    trial = trial_for(choice.winner)
    infer_files = inference_files(DATA)
    inference = files_sha256(infer_files)
    test = load_events(DATA, "test")
    sample = pl.read_csv(DATA / "sample_submission.csv")
    check_inputs(infer_files, inference)
    provenance = {"train": digest, "inference": inference}

    def write(out: Path, _: object) -> None:
        probabilities = predict(events, test, trial)
        test.select("id").with_columns(pl.Series(TARGET, probabilities)).write_csv(
            out / "submission.csv"
        )
        (out / "input-provenance.json").write_text(json.dumps(provenance), encoding="utf-8")

    def validate(out: Path) -> None:
        validate_submission(pl.read_csv(out / "submission.csv"), sample)
        check_inputs(infer_files, inference)
        check_inputs(train_files(DATA), digest)

    print(
        publish_export(
            store,
            args.export_id,
            plan=plan,
            receipt=args.receipt,
            assess=assess,
            source=source(path, trial),
            write=write,
            validate_outputs=validate,
            required_outputs=("submission.csv", "input-provenance.json"),
        )
    )


if __name__ == "__main__":
    main()
