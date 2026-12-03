"""英語ソースと対象言語適応を、固定 CV と Quality Gate v2 で比較する。"""

import argparse
import json
import time
import tomllib
import warnings
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from embeddings import ENCODER_FILES, REVISION, TABLES, generation_contract, read_prepared
from prepare import SEED, SPLIT_VERSION, fingerprint
from sklearn.exceptions import ConvergenceWarning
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
CLASSIFIER_C = 1.0
CLASSIFIER_MAX_ITER = 300


@dataclass(frozen=True)
class Dataset:
    tables: dict[str, pd.DataFrame]
    embeddings: dict[str, np.ndarray]
    manifest_hash: str
    encoder: dict[str, str]
    revision: str


HISTORICAL_CACHE = "87c042093f0c414c69f7e9ad3ee896c39f41b9731bef63c1b899133dd00929c5"


def load_dataset(comp: Path, *, historical: bool = False) -> Dataset:
    prepared, tables = read_prepared(comp / "outputs" / "prepared")
    for name, expected in json.loads(prepared)["inputs"].items():
        if file_sha256(comp / "data" / name) != expected:
            raise ValueError(f"Official file changed: {name}")
    cache = comp / "outputs" / ("review-cache" if historical else "embedding-cache")
    manifest_bytes = (cache / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["prepared"] != fingerprint(prepared):
        raise ValueError("Embeddings do not match the prepared input snapshot")
    if manifest.get("revision") != REVISION:
        raise ValueError("Encoder revision does not match preregistration")
    if historical:
        if fingerprint(manifest_bytes) != HISTORICAL_CACHE:
            raise ValueError("Historical cache differs from the sealed run")
    elif manifest.get("generation") != generation_contract():
        raise ValueError("Embedding generation contract mismatch")
    for name in ENCODER_FILES:
        if file_sha256(comp / "data" / "encoder" / name) != manifest["encoder"][name]:
            raise ValueError(f"Encoder fingerprint mismatch: {name}")
    values: dict[str, np.ndarray] = {}
    for name in TABLES:
        values[name] = np.load(
            BytesIO(checked_bytes(cache / f"{name}.npy", manifest["embeddings"][name])),
            allow_pickle=False,
        )
        if not historical and manifest["arrays"][name] != {
            "dtype": str(values[name].dtype),
            "shape": list(values[name].shape),
        }:
            raise ValueError(f"Embedding array contract mismatch: {name}")
        if values[name].dtype != np.float32:
            raise ValueError(f"Unexpected embedding dtype: {name}")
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


def fit_classifier(
    data: Dataset,
    variant: str,
    adaptation_rows: np.ndarray,
    labels: np.ndarray,
    *,
    max_iter: int = CLASSIFIER_MAX_ITER,
    normalize_weight: bool = False,
    diagnostics: dict[str, object] | None = None,
):
    train = data.tables["train"]
    mask = train["mixed" if variant == "E02" else "base"].to_numpy(dtype=bool)
    y = train.loc[mask, "toxic"].to_numpy(dtype=int)
    classifier = LogisticRegression(
        C=CLASSIFIER_C, solver="lbfgs", max_iter=max_iter, random_state=SEED
    )
    if variant == "E01":
        tfidf = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=3,
            max_features=200_000,
            sublinear_tf=True,
        )
        x = tfidf.fit_transform(train.loc[mask, "text"])
        _fit_head(classifier, x, y, np.ones(len(y)), None, diagnostics)
        return make_pipeline(tfidf, classifier)
    if variant not in RECIPES:
        raise ValueError(f"Unexpected model recipe: {variant}")
    x = data.embeddings["train"][mask]
    weights = np.ones(len(y))
    if variant == "E03":
        targets = adaptation_labels(labels, adaptation_rows)
        if not len(targets):
            raise ValueError("Adaptation rows are missing")
        total = len(y) if normalize_weight else len(y) + len(targets)
        weights = np.concatenate(
            (
                np.full(len(y), total / (2 * len(y))),
                np.full(len(targets), total / (2 * len(targets))),
            )
        )
        x = np.concatenate((x, data.embeddings["dev"][adaptation_rows]))
        y = np.concatenate((y, targets))
    _fit_head(classifier, x, y, weights, weights if variant == "E03" else None, diagnostics)
    return classifier


def _fit_head(
    classifier: LogisticRegression,
    x,
    y: np.ndarray,
    weights: np.ndarray,
    sample_weight: np.ndarray | None,
    diagnostics: dict[str, object] | None,
) -> None:
    if diagnostics is None:
        classifier.fit(x, y, sample_weight=sample_weight)
        return
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        classifier.fit(x, y, sample_weight=sample_weight)
    margin = classifier.decision_function(x)
    loss = np.average(np.logaddexp(0, margin) - y * margin, weights=weights)
    penalty = np.square(classifier.coef_).sum() / (2 * classifier.C * weights.sum())
    diagnostics.update(
        n_iter=int(classifier.n_iter_.max()),
        convergence_warning=any(issubclass(w.category, ConvergenceWarning) for w in caught),
        objective=float(loss + penalty),
        total_weight=float(weights.sum()),
    )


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
            "C": CLASSIFIER_C,
            "solver": "lbfgs",
            "max_iter": CLASSIFIER_MAX_ITER,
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
            fit_info: dict[str, object] = {}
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
                fixed_model = fit_classifier(
                    data, components[0], np.empty(0, dtype=int), labels, diagnostics=fit_info
                )
                fixed = predict(data, fixed_model, components[0], "dev", np.arange(len(dev)))

            def fold(train: np.ndarray, valid: np.ndarray) -> FoldOutput:
                if fixed is not None:
                    return FoldOutput(fixed[valid], np.empty(0), fit_info)
                changed = labels.copy()
                changed[valid] = 1 - changed[valid]
                check_label_independence(lambda y: (adaptation_labels(y, train),), labels, changed)
                info: dict[str, object] = {}
                fitted = fit_classifier(data, "E03", train, labels, diagnostics=info)
                return FoldOutput(predict(data, fitted, "E03", "dev", valid), np.empty(0), info)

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
