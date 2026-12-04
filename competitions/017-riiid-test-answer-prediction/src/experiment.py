"""固定ユーザー CV、選定、全量再学習を Quality Gate v2 に接続する。"""

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import cast

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from prepare import CAP, COMP, OUTPUT, SEED, SPLIT, hash_ids, runtime
from replay import COLUMNS
from serving import Predictor
from sklearn.metrics import roc_auc_score

from kumite.crossfit import FoldOutput, cross_fit_splits, folds_to_splits, split_roles
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    dense_oof,
    publish_export,
    reserve_cv,
    select_runs,
    verify_parent_execution,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "seed": SEED,
    "num_threads": 12,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}
ROUNDS = 300
P4 = {"E00": COLUMNS[:5], "E01": COLUMNS[:8], "E02": COLUMNS[:10], "E03": COLUMNS[:12]}
DETAILS = {
    "E00": ("問題属性と直前の行動で識別できる", "問題と前コンテナ属性"),
    "E01": ("履歴量と間隔が識別に寄与する", "過去質問数・講義数・間隔"),
    "E02": ("正誤観測の多い利用者で改善する", "配信済みユーザー正答率と件数"),
    "E03": ("同じ part の履歴から改善する", "配信済みユーザー×part 正答率と件数"),
    "S00": ("P4 採用構成を再認証できる", "P4 保存 OOF の再利用"),
    "S01": ("直近の実績が現在の回答に寄与する", "配信済み直近20質問の正答率と件数"),
}


def score(y: np.ndarray, values: np.ndarray) -> float:
    if (
        values.shape != y.shape
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ValueError("Invalid prediction probabilities")
    return float(roc_auc_score(y, values))


def audit(y: np.ndarray, pred: np.ndarray, counts: np.ndarray) -> dict[str, object]:
    groups = {
        "all": np.ones(len(y), dtype=bool),
        "0": counts == 0,
        "1-19": (counts >= 1) & (counts < 20),
        "20+": counts >= 20,
    }
    result = {}
    for name, mask in groups.items():
        target = y[mask]
        positives = int(target.sum())
        result[name] = {
            "rows": len(target),
            "positives": positives,
            "auc": score(target, pred[mask]) if 0 < positives < len(target) else None,
        }
    return result


def select_ids(ids: np.ndarray) -> np.ndarray:
    ranks = hash_ids(ids, SEED + 2)
    idx = np.argpartition(ranks, CAP - 1)[:CAP] if len(ids) > CAP else np.arange(len(ids))
    return np.sort(ids[idx])


def fit(frame: pl.DataFrame, columns: list[str], ids: np.ndarray) -> lgb.Booster:
    sample = frame.filter(pl.col("row_id").is_in(pl.Series(ids).implode())).sort("row_id")
    if not np.array_equal(sample["row_id"].to_numpy(), ids):
        raise ValueError("Selected training row IDs differ")
    data = lgb.Dataset(
        sample.select(columns).to_numpy(),
        label=sample["y"].to_numpy(),
        feature_name=columns,
        categorical_feature=["content_id", "part"],
    )
    return lgb.train(PARAMS, data, num_boost_round=ROUNDS)


def predict(model: lgb.Booster, frame: pl.DataFrame, columns: list[str]) -> np.ndarray:
    return np.asarray(model.predict(frame.select(columns).to_numpy(), num_threads=12))


def sample_replay(path: Path, model: lgb.Booster) -> pl.DataFrame:
    pipeline = Predictor(path, model)
    example = pd.read_csv(path / "example_test.csv")
    expected = pd.read_csv(path / "example_sample_submission.csv")
    groups = expected.groupby("group_num", sort=False)
    results = []
    for key, batch in example.groupby("group_num", sort=False):
        ids = (
            groups.get_group(key)["row_id"].to_numpy()
            if key in groups.groups
            else np.empty(0, dtype=np.int64)
        )
        result = pipeline.predict(batch, ids)
        results.append(pl.DataFrame({name: result[name].to_numpy() for name in result.columns}))
    result = pl.concat(results)
    if not np.array_equal(result["row_id"].to_numpy(), expected["row_id"].to_numpy()):
        raise ValueError("Example submission IDs or order differ")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "export"))
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--stage", choices=("p4", "p6"), default="p4")
    parser.add_argument("--run")
    args = parser.parse_args()
    if args.action == "export" and (args.run != "F00" or args.stage != "p6"):
        parser.error("Only F00 can access isolated holdout predictions")
    if args.action == "cv" and args.run is None:
        parser.error("CV requires --run")
    path = OUTPUT / "prepared"
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if (
        manifest["archive"] != file_sha256(args.archive)
        or manifest["split"] != SPLIT
        or manifest.get("runtime") != runtime()
        or any(
            manifest[name] != file_sha256(Path(__file__).with_name(f"{name}.py"))
            for name in ("prepare", "replay")
        )
        or any(file_sha256(path / name) != sha for name, sha in manifest["files"].items())
    ):
        raise ValueError("Prepared data fingerprint differs")
    digest = file_sha256(manifest_path)
    frames = [pl.read_parquet(path / f"role-{role}.parquet") for role in range(3)]
    ids = [frame["row_id"].to_numpy() for frame in frames]
    y = np.concatenate([frame["y"].to_numpy() for frame in frames])
    folds = np.repeat(np.arange(3), [len(x) for x in ids])
    splits = folds_to_splits(folds)
    training = [
        select_ids(np.concatenate([x for j, x in enumerate(ids) if j != k])) for k in range(3)
    ]
    assess = dense_oof(y, splits, score, expected_shape=y.shape, data_hash=digest)
    store = RunStore(COMP)
    parent = None
    receipt = OUTPUT / "selection.json"
    fixed_settings = {
        "params": PARAMS,
        "rounds": ROUNDS,
        "lightgbm": lgb.__version__,
        "cap": CAP,
        "fold_fit_ids": [array_sha256(x) for x in training],
        "final_fit": "top 5m row-id hash of all eligible official questions",
    }

    def settings(columns: list[str]) -> dict[str, object]:
        return {**fixed_settings, "columns": columns}

    def contract(columns: list[str]) -> ExecutionContract:
        return ExecutionContract(digest, settings(columns))

    def plan_for(recipes: dict[str, list[str]], donor: str | None) -> SelectionPlan:
        return SelectionPlan(
            tuple(recipes),
            0.0005,
            {"parent": donor, "recipes": {k: settings(v) for k, v in recipes.items()}},
        )

    recipes = P4
    if args.stage == "p6":
        parent = (COMP / "p6-parent.txt").read_text(encoding="utf-8").strip()
        prior = verify_selection(store, plan_for(P4, None), receipt, assess)
        if prior.winner != parent:
            raise ValueError("P6 parent differs from P4 selection")
        verify_parent_execution(store, parent, contract(P4[parent]))
        recipes = {"S00": P4[parent], "S01": [*P4[parent], *COLUMNS[-2:]]}
        receipt = OUTPUT / "selection-p6.json"
    plan = plan_for(recipes, parent)
    if args.action == "select":
        write_selection(receipt, select_runs(store, plan, assess))
        return

    def source(columns: list[str]) -> SourceSpec:
        here = Path(__file__).resolve().parent.relative_to(REPO_ROOT).as_posix()
        shared = (
            "__init__",
            "checks",
            "crossfit",
            "cv_run",
            "experiments",
            "paths",
            "provenance",
            "quality_gates",
            "runs",
            "source_audit",
        )
        files = (
            "uv.lock",
            *(f"src/kumite/{name}.py" for name in shared),
            *(f"{here}/{name}.py" for name in ("experiment", "prepare", "replay", "serving")),
        )
        return SourceSpec(
            REPO_ROOT,
            files,
            {"parent": parent, "split": SPLIT},
            ("src", here),
            execution=contract(columns),
        )

    if args.action == "cv":
        run = cast(str, args.run)
        columns = recipes[run]
        spec = source(columns)
        dependencies = store.input_hashes(parent, "oof.npy") if parent else {}
        started = time.perf_counter()
        with reserve_cv(store, run, spec, dependencies, plan) as (reservation, evidence):
            control = None
            if run == "S00" and parent is not None:
                oof = store.artifact_path(parent, "oof.npy")
                if file_sha256(oof) != dependencies[f"{parent}/oof.npy"]:
                    raise ValueError("Control OOF fingerprint differs")
                control = np.load(oof, allow_pickle=False)
            first = {int(valid[0]): k for k, (_, valid) in enumerate(splits)}

            def fold(_train: np.ndarray, valid: np.ndarray) -> FoldOutput:
                k = first[int(valid[0])]
                frame = frames[k]
                if control is None:
                    print(f"{run} fold {k}: fit {len(training[k]):,} questions", flush=True)
                    model = fit(
                        pl.concat([f for i, f in enumerate(frames) if i != k]), columns, training[k]
                    )
                    values = predict(model, frame, columns)
                else:
                    values = control[valid]
                print(f"{run} fold {k}: score {len(valid):,} questions", flush=True)
                return FoldOutput(
                    values, np.empty(0), audit(y[valid], values, frame["answered"].to_numpy())
                )

            result = cross_fit_splits(len(y), splits, fold)
            eval_spec = Evaluation(
                "017",
                "roc_auc",
                True,
                score,
                digest,
                SPLIT,
                array_sha256(split_roles(len(y), splits)),
                SEED,
            )
            publish_cv_run(
                store,
                reservation,
                eval_spec,
                Trial(
                    *DETAILS[run],
                    "LightGBM",
                    "official",
                    params=settings(columns),
                    inputs=dependencies,
                ),
                y,
                splits,
                result,
                time.perf_counter() - started,
                lambda _: None,
                save_query=False,
                gate=(spec, evidence, y.shape),
            )
        return

    selected = verify_selection(store, plan, receipt, assess)
    columns = recipes[selected.winner]
    holdout = pl.read_parquet(path / "role--1.parquet")
    hold_y, hold_ids = holdout["y"].to_numpy(), holdout["row_id"].to_numpy()
    selection_sha = file_sha256(receipt)
    dev_fit = select_ids(np.concatenate(ids))
    final_ids = select_ids(np.concatenate([*ids, hold_ids]))

    def holdout_evidence(prediction: np.ndarray) -> dict[str, object]:
        return {
            "selection": selection_sha,
            "rows": array_sha256(hold_ids),
            "audit": audit(hold_y, prediction, holdout["answered"].to_numpy()),
        }

    def write(dest: Path, _winner: object) -> None:
        model = fit(pl.concat(frames), columns, dev_fit)
        prediction = predict(model, holdout, columns)
        np.save(dest / "holdout.npy", prediction)
        (dest / "holdout.json").write_text(
            json.dumps(holdout_evidence(prediction)), encoding="utf-8"
        )
        final = fit(pl.concat([*frames, holdout]), columns, final_ids)
        final.save_model(str(dest / "model.txt"))
        np.save(dest / "fit-ids.npy", final_ids)
        (dest / "columns.json").write_text(json.dumps(columns), encoding="utf-8")
        for name in (
            "initial.npz",
            "questions.npz",
            "example_test.csv",
            "example_sample_submission.csv",
        ):
            shutil.copyfile(path / name, dest / name)
        sample_replay(dest, final).write_csv(dest / "example_submission.csv")

    def validate(dest: Path) -> None:
        if (
            file_sha256(receipt) != selection_sha
            or not np.array_equal(np.load(dest / "fit-ids.npy", allow_pickle=False), final_ids)
            or any(
                file_sha256(dest / name) != manifest["files"][name]
                for name in (
                    "initial.npz",
                    "questions.npz",
                    "example_test.csv",
                    "example_sample_submission.csv",
                )
            )
            or json.loads((dest / "columns.json").read_bytes()) != columns
            or json.loads((dest / "holdout.json").read_bytes())
            != holdout_evidence(np.load(dest / "holdout.npy", allow_pickle=False))
        ):
            raise ValueError("Export evidence differs")
        reloaded = lgb.Booster(model_file=str(dest / "model.txt"))
        if sample_replay(dest, reloaded).write_csv() != (dest / "example_submission.csv").read_text(
            encoding="utf-8"
        ):
            raise ValueError("Reloaded model changed sample replay")

    publish_export(
        store,
        args.run,
        plan=plan,
        receipt=receipt,
        assess=assess,
        source=source(columns),
        export_files=(
            (Path(__file__).resolve().parents[1] / "notebooks/predict.py")
            .relative_to(REPO_ROOT)
            .as_posix(),
        ),
        write=write,
        validate_outputs=validate,
        required_outputs=(
            "model.txt",
            "initial.npz",
            "questions.npz",
            "fit-ids.npy",
            "columns.json",
            "holdout.json",
            "holdout.npy",
            "example_submission.csv",
        ),
    )


if __name__ == "__main__":
    main()
