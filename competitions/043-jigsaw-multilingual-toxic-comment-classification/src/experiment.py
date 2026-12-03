"""英語ソースと対象言語適応を、固定 CV と Quality Gate v2 で比較する。"""

import argparse
import json
import time
import tomllib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from embeddings import ENCODER_FILES, TABLES, read_prepared
from prepare import SEED, SPLIT_VERSION, fingerprint
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from kumite.checks import check_label_independence
from kumite.crossfit import FoldOutput, cross_fit_splits, folds_to_splits, split_roles
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, checked_bytes, file_sha256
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

COMP = Path(__file__).resolve().parents[1]
OUTPUT = COMP / "outputs"
RECIPES = {"E00", "E01", "E02", "E03"}


@dataclass(frozen=True)
class Dataset:
    tables: dict[str, pd.DataFrame]
    embeddings: dict[str, np.ndarray]
    manifest_hash: str
    encoder: dict[str, str]
    revision: str


def load_dataset(comp: Path) -> Dataset:
    prepared, tables = read_prepared(comp / "outputs" / "prepared")
    for name, expected in json.loads(prepared)["inputs"].items():
        if file_sha256(comp / "data" / name) != expected:
            raise ValueError(f"Official file changed: {name}")
    cache = comp / "outputs" / "embedding-cache"
    manifest_bytes = (cache / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["prepared"] != fingerprint(prepared):
        raise ValueError("Embeddings do not match the prepared input snapshot")
    for name in ENCODER_FILES:
        if file_sha256(comp / "data" / "encoder" / name) != manifest["encoder"][name]:
            raise ValueError(f"Encoder fingerprint mismatch: {name}")
    values: dict[str, np.ndarray] = {}
    for name in TABLES:
        values[name] = np.load(
            BytesIO(checked_bytes(cache / f"{name}.npy", manifest["embeddings"][name])),
            allow_pickle=False,
        )
        if values[name].shape != (len(tables[name]), 768) or not np.isfinite(values[name]).all():
            raise ValueError(f"Invalid stored embeddings: {name}")
    groups = {name: set(frame["group"]) for name, frame in tables.items()}
    if any(
        groups[a] & groups[b] for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))
    ):
        raise ValueError("Text groups cross data boundaries")
    dev = tables["dev"]
    if not dev["id"].is_unique or dev.groupby("group")["fold"].nunique().gt(1).any():
        raise ValueError("Development IDs or groups cross folds")
    if set(dev["fold"]) != {0, 1, 2} or set(dev["toxic"]) != {0, 1}:
        raise ValueError("Unexpected classes or split")
    if dev.groupby(["fold", "lang"])["toxic"].nunique().ne(2).any():
        raise ValueError("A validation language lacks a class")
    if set(dev.groupby("fold")["lang"].nunique()) != {dev["lang"].nunique()}:
        raise ValueError("A validation fold lacks a language")
    train = tables["train"]
    base = train.loc[train["base"]]
    mixed = train.loc[train["mixed"]]
    if (
        len(base) != 100_000
        or len(mixed) != len(base)
        or base["toxic"].sum() != mixed["toxic"].sum()
        or mixed["source"].eq("civil").sum() != 50_000
    ):
        raise ValueError("Unmatched English source samples")
    return Dataset(
        tables, values, fingerprint(manifest_bytes), manifest["encoder"], manifest["revision"]
    )


def probabilities(y: np.ndarray, count: int) -> None:
    if y.shape != (count,) or not np.isfinite(y).all() or not ((y >= 0) & (y <= 1)).all():
        raise ValueError("Invalid probability vector")


def score(y: np.ndarray, prediction: np.ndarray) -> float:
    probabilities(prediction, len(y))
    return float(roc_auc_score(y, prediction))


def adaptation_labels(labels: np.ndarray, train_rows: np.ndarray) -> np.ndarray:
    return labels[train_rows]


def fit_classifier(data: Dataset, variant: str, adaptation_rows: np.ndarray, labels: np.ndarray):
    train = data.tables["train"]
    mask = train["mixed" if variant == "E02" else "base"].to_numpy(dtype=bool)
    y = train.loc[mask, "toxic"].to_numpy(dtype=int)
    classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=300, random_state=SEED)
    if variant == "E01":
        return make_pipeline(
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                min_df=3,
                max_features=200_000,
                sublinear_tf=True,
            ),
            classifier,
        ).fit(train.loc[mask, "text"], y)
    if variant not in RECIPES:
        raise ValueError(f"Unexpected model recipe: {variant}")
    x = data.embeddings["train"][mask]
    if variant == "E03":
        targets = adaptation_labels(labels, adaptation_rows)
        if not len(targets):
            raise ValueError("Adaptation rows are missing")
        n = len(y) + len(targets)
        weights = np.concatenate(
            (np.full(len(y), n / (2 * len(y))), np.full(len(targets), n / (2 * len(targets))))
        )
        classifier.fit(
            np.concatenate((x, data.embeddings["dev"][adaptation_rows])),
            np.concatenate((y, targets)),
            sample_weight=weights,
        )
    else:
        classifier.fit(x, y)
    return classifier


def predict(data: Dataset, model, variant: str, partition: str, rows: np.ndarray) -> np.ndarray:
    x = (
        data.tables[partition]["text"].iloc[rows]
        if variant == "E01"
        else data.embeddings[partition][rows]
    )
    values = np.asarray(model.predict_proba(x)[:, 1], dtype=np.float64)
    probabilities(values, len(rows))
    return values


def recipe_contract(data: Dataset, variant: str) -> ExecutionContract:
    return ExecutionContract(
        data.manifest_hash,
        {
            "variant": variant,
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 300,
            "seed": SEED,
            "adaptation_weight": "equal total source and target weight",
            "full_fit_adaptation_rows": "all eligible development rows only for E03",
            "sklearn": sklearn.__version__,
            "encoder": data.encoder,
            "revision": data.revision,
            "feature_source_sha256": file_sha256(Path(__file__).with_name("embeddings.py")),
        },
    )


def source(data: Dataset, components: tuple[str, ...], parent: str | None) -> SourceSpec:
    current = Path(__file__).resolve().parent.relative_to(REPO_ROOT).as_posix()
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
    recipe = recipe_contract(data, components[0])
    if len(components) == 2:
        recipe = ExecutionContract(
            data.manifest_hash,
            {
                "recipes": [
                    dict(recipe.training),
                    dict(recipe_contract(data, components[1]).training),
                ],
                "weights": [0.8, 0.2],
            },
        )
    return SourceSpec(
        REPO_ROOT,
        (
            "uv.lock",
            *(f"src/kumite/{name}.py" for name in shared),
            *(f"{current}/{name}.py" for name in ("experiment", "embeddings", "prepare")),
        ),
        {"components": components, "parent": parent, "split": SPLIT_VERSION},
        ("src", current),
        execution=recipe,
    )


def read_plan(path: Path) -> tuple[SelectionPlan, dict[str, str], str | None]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    variants: dict[str, str] = raw["variants"]
    plan = SelectionPlan(tuple(raw["candidates"]), raw["tolerance"], raw)
    if set(variants) != set(plan.candidates):
        raise ValueError("Candidate mapping and plan disagree")
    return plan, variants, raw.get("parent_run")


def combine(predictions: list[np.ndarray]) -> np.ndarray:
    if len(predictions) == 1:
        return predictions[0]
    if len(predictions) != 2:
        raise ValueError("Expected one score or a two-model blend")
    return 0.8 * predictions[0] + 0.2 * predictions[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "export"))
    parser.add_argument("--run")
    parser.add_argument("--plan", type=Path, default=COMP / "selection.toml")
    parser.add_argument("--receipt", type=Path, default=OUTPUT / "selection.json")
    args = parser.parse_args()
    if args.action != "select" and not args.run:
        parser.error("--run is required")
    plan, variants, parent = read_plan(args.plan)
    data = load_dataset(COMP)
    dev = data.tables["dev"]
    labels = dev["toxic"].to_numpy(dtype=int)
    splits = folds_to_splits(dev["fold"].to_numpy(dtype=int))
    assess = dense_oof(
        labels, splits, score, expected_shape=labels.shape, data_hash=data.manifest_hash
    )
    store = RunStore(COMP)
    if parent is not None:
        p4, _, _ = read_plan(COMP / "selection.toml")
        previous = verify_selection(store, p4, OUTPUT / "selection.json", assess)
        if previous.winner != parent:
            raise ValueError("P6 parent differs from P4 winner")
    if args.action == "select":
        write_selection(args.receipt, select_runs(store, plan, assess))
        return
    if args.action == "cv":
        components = tuple(variants[args.run].split("+"))
        declared = source(data, components, parent)
        inputs: dict[str, str] = {}
        if parent:
            if components[0] != parent:
                raise ValueError("P6 is not based on the verified winner")
            for component in components:
                verify_parent_execution(store, component, recipe_contract(data, component))
                inputs.update(store.input_hashes(component, "oof.npy"))
        start = time.perf_counter()
        with reserve_cv(store, args.run, declared, inputs, plan) as (reservation, evidence):
            fixed = None
            if parent:
                fixed = combine(
                    [
                        np.load(
                            BytesIO(
                                checked_bytes(
                                    store.artifact_path(component, "oof.npy"),
                                    inputs[f"{component}/oof.npy"],
                                )
                            ),
                            allow_pickle=False,
                        )
                        for component in components
                    ]
                )
            elif components[0] != "E03":
                fixed_model = fit_classifier(data, components[0], np.empty(0, dtype=int), labels)
                fixed = predict(data, fixed_model, components[0], "dev", np.arange(len(dev)))

            def fold(train: np.ndarray, valid: np.ndarray) -> FoldOutput:
                if fixed is not None:
                    return FoldOutput(fixed[valid], np.empty(0))
                changed = labels.copy()
                changed[valid] = 1 - changed[valid]
                check_label_independence(lambda y: (adaptation_labels(y, train),), labels, changed)
                fitted = fit_classifier(data, "E03", train, labels)
                return FoldOutput(predict(data, fitted, "E03", "dev", valid), np.empty(0))

            result = cross_fit_splits(len(dev), splits, fold)
            publish_cv_run(
                store,
                reservation,
                Evaluation(
                    "043",
                    "roc_auc",
                    True,
                    score,
                    data.manifest_hash,
                    SPLIT_VERSION,
                    array_sha256(split_roles(len(dev), splits)),
                    SEED,
                ),
                Trial(
                    variants[args.run],
                    variants[args.run],
                    variants[args.run],
                    "official",
                    params=dict(declared.settings),
                    inputs=inputs,
                ),
                labels,
                splits,
                result,
                time.perf_counter() - start,
                lambda _: None,
                save_query=False,
                gate=(declared, evidence, labels.shape),
            )
        return

    chosen = verify_selection(store, plan, args.receipt, assess)
    components = tuple(variants[chosen.winner].split("+"))
    if parent:
        for component in components:
            verify_parent_execution(store, component, recipe_contract(data, component))
    test = data.tables["test"]
    test_rows = np.arange(len(test))

    def replay(models) -> np.ndarray:
        return combine(
            [
                predict(data, model, variant, "test", test_rows)
                for model, variant in zip(models, components, strict=True)
            ]
        )

    def write(path: Path, _winner: object) -> None:
        models = [
            fit_classifier(data, variant, np.arange(len(dev)), labels) for variant in components
        ]
        joblib.dump({"components": components, "models": models}, path / "model.joblib")
        files = {"model.joblib": file_sha256(path / "model.joblib")}
        if any(variant != "E01" for variant in components):
            files.update(data.encoder)
        manifest = {"components": components, "files": files}
        (path / "jigsaw043-package.json").write_text(
            json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8"
        )
        test[["id"]].assign(toxic=replay(models)).to_csv(path / "submission.csv", index=False)

    def validate(path: Path) -> None:
        payload = joblib.load(path / "model.joblib")
        frame = pd.read_csv(path / "submission.csv", dtype={"id": str})
        if list(frame.columns) != ["id", "toxic"] or frame["id"].tolist() != test["id"].tolist():
            raise ValueError("Submission IDs differ from the prepared official order")
        y = frame["toxic"].to_numpy()
        probabilities(y, len(test))
        np.testing.assert_allclose(y, replay(payload["models"]), rtol=0, atol=1e-12)

    publish_export(
        store,
        args.run,
        plan=plan,
        receipt=args.receipt,
        assess=assess,
        source=source(data, components, parent),
        write=write,
        validate_outputs=validate,
        required_outputs=("model.joblib", "submission.csv", "jigsaw043-package.json"),
        export_files=(
            (COMP.relative_to(REPO_ROOT) / "notebooks" / "kaggle_predict.py").as_posix(),
        ),
    )


if __name__ == "__main__":
    main()
