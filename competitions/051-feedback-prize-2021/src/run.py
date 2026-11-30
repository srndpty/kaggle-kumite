"""区間 OOF の CV・選定を共通 Quality Gate に接続する。"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import sklearn
from corpus import COMP, SPLIT, Essay, counts, macro_f1, read_corpus, splits
from sequence import (
    ALPHA,
    BATCH,
    DIM,
    EPOCHS,
    SEED,
    Span,
    featurize,
    fit,
    infer_spans,
    tags_for,
)

from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version, file_sha256
from kumite.quality_gates import (
    Artifact,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_cv_run,
    write_selection,
)
from kumite.runs import RunStore

MODELS = tuple(f"fold-{i}.npz" for i in range(3))
HYPOTHESES = {
    "E00": "前後の単語で談話区間を抽出",
    "E01": "BIO 制約で余分な区間を減らす",
    "E02": "接頭・接尾文字で語形の変化に対応",
    "E03": "文書と段落の位置で談話区間を抽出",
    "E04": "冒頭・立場・結論は作文ごとに最も確信度の高い区間だけを保持",
}


def source(trial: str) -> SourceSpec:
    relative = (COMP / "src").relative_to(REPO_ROOT).as_posix()
    shared = (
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
    return SourceSpec(
        REPO_ROOT,
        (
            *(f"{relative}/{name}.py" for name in ("corpus", "sequence", "run")),
            *(f"src/kumite/{name}.py" for name in shared),
            (COMP / "quality-gates.toml").relative_to(REPO_ROOT).as_posix(),
            "pyproject.toml",
            "uv.lock",
        ),
        {"trial": trial, "seed": SEED, "dim": DIM, "epoch": EPOCHS, "batch": BATCH, "alpha": ALPHA},
        import_roots=("src", relative),
    )


def saved_predictions(path: Path, essays: list[Essay]) -> list[list[Span]]:
    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("OOF 作文 ID が重複しています")
        return data

    output = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if list(output) != [essay.key for essay in essays]:
        raise ValueError("OOF 作文 ID または順序が一致しません")
    result = []
    for essay in essays:
        spans = output[essay.key]
        if any(len(span) != 3 or any(type(v) is not int for v in span) for span in spans):
            raise ValueError("OOF 区間の型が不正です")
        tags_for(len(essay.labels), spans)
        result.append([tuple(span) for span in spans])
    return result


def score(essays: list[Essay], predictions: list[list[Span]], folds: np.ndarray):
    rows = np.stack(
        [counts(essay.spans, pred) for essay, pred in zip(essays, predictions, strict=True)]
    )
    return [macro_f1(rows[folds == i].sum(0)) for i in range(3)], macro_f1(rows.sum(0))


def assessor(essays: list[Essay], identity: str, folds: np.ndarray):
    def assess(artifact: Artifact, record: ExperimentRecord) -> tuple[list[float], float]:
        if (record.data_hash, record.split_hash, record.split_version) != (
            identity,
            array_sha256(folds),
            SPLIT,
        ):
            raise ValueError("OOF の入力または分割が異なります")
        return score(essays, saved_predictions(artifact("oof.json"), essays), folds)

    return assess


def write_model(path: Path, coef: np.ndarray, intercept: np.ndarray) -> None:
    np.savez_compressed(path, coef=coef, intercept=intercept)


def predict(matrix, model: Path, starts: np.ndarray, indices: np.ndarray, trial: str):
    with np.load(model, allow_pickle=False) as data:
        coef, intercept = data["coef"], data["intercept"]
    return {
        int(i): infer_spans(matrix[starts[i] : starts[i + 1]] @ coef.T + intercept, trial)
        for i in indices
    }


def training_contract(identity: str, folds: np.ndarray) -> dict[str, object]:
    return {
        "data": identity,
        "split": array_sha256(folds),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "source": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in ("sequence.py", "run.py", "corpus.py")
        },
        "lock": file_sha256(REPO_ROOT / "uv.lock"),
        "seed": SEED,
        "dim": DIM,
        "epoch": EPOCHS,
        "batch": BATCH,
        "alpha": ALPHA,
    }


def require_training_contract(record: ExperimentRecord, expected: dict[str, object]) -> None:
    if record.params.get("training_contract") != expected:
        raise ValueError("記録済みの学習契約と実行環境が一致しません")


def cv(
    store: RunStore,
    essays: list[Essay],
    identity: str,
    folds: np.ndarray,
    plan: SelectionPlan,
    run_ids: list[str],
    reuse: str | None,
):
    starts = np.r_[0, np.cumsum([len(essay.labels) for essay in essays])]
    labels = np.concatenate([essay.labels for essay in essays])
    assess = assessor(essays, identity, folds)
    base_matrix = None
    contract = training_contract(identity, folds)
    for run_id in run_ids:
        if run_id not in plan.candidates:
            raise ValueError(f"候補計画にありません: {run_id}")
        trial = run_id.split("-")[0]
        spec = source(trial)
        parent = (
            "E00" + run_id[3:] if trial in {"E01", "E04"} else reuse if trial == "E00" else None
        )
        inputs = {}
        if parent:
            record = verify_cv_run(store, parent, assess)
            require_training_contract(record, contract)
            if record.params.get("trial") != "E00":
                raise ValueError("親 run は E00 が必要です")
            inputs = store.input_hashes(parent, *MODELS)
        with reserve_cv(store, run_id, spec, inputs, plan) as (reservation, evidence):
            start = perf_counter()
            if trial in {"E00", "E01", "E04"}:
                if base_matrix is None:
                    base_matrix = featurize([e.text for e in essays], "E00")
                matrix = base_matrix
            else:
                matrix = featurize([e.text for e in essays], trial)
            with TemporaryDirectory(dir=COMP / "outputs") as temporary:
                root = Path(temporary)

                def fold_predict(
                    job: tuple[int, str],
                    temporary: Path = root,
                    parent_id: str | None = parent,
                    label: str = run_id,
                    actual_trial: str = trial,
                    features=matrix,
                    dependencies: dict[str, str] = inputs,
                ):
                    fold, name = job
                    model_path = temporary / name
                    if parent_id:
                        payload = store.artifact_path(parent_id, name).read_bytes()
                        if sha256(payload).hexdigest() != dependencies[f"{parent_id}/{name}"]:
                            raise ValueError("読み込み時に親重みが変更されました")
                        model_path.write_bytes(payload)
                    else:
                        model = fit(features, starts, labels, np.flatnonzero(folds != fold))
                        write_model(
                            model_path, np.asarray(model.coef_), np.asarray(model.intercept_)
                        )
                    result = predict(
                        features,
                        model_path,
                        starts,
                        np.flatnonzero(folds == fold),
                        actual_trial,
                    )
                    print(label, "fold", fold, flush=True)
                    return result

                predicted = {}
                with ThreadPoolExecutor(max_workers=1 if trial == "E01" else 3) as pool:
                    for result in pool.map(fold_predict, enumerate(MODELS)):
                        predicted.update(result)
                predictions = [predicted[i] for i in range(len(essays))]
                fold_scores, oof = score(essays, predictions, folds)

                def write(
                    out: Path, root: Path = root, predictions: list[list[Span]] = predictions
                ) -> None:
                    for path in root.iterdir():
                        (out / path.name).write_bytes(path.read_bytes())
                    (out / "oof.json").write_text(
                        json.dumps(
                            {
                                item.key: value
                                for item, value in zip(essays, predictions, strict=True)
                            },
                            separators=(",", ":"),
                        ),
                        encoding="utf-8",
                    )

                record = ExperimentRecord(
                    competition_id="051",
                    run_id=run_id,
                    metric="span macro F1",
                    greater_is_better=True,
                    data_version="official-text-v1",
                    data_hash=identity,
                    split_version=SPLIT,
                    split_hash=array_sha256(folds),
                    seed=SEED,
                    hypothesis=HYPOTHESES[trial],
                    changed_one_thing=trial,
                    model="hashed word BIO SGD",
                    params={**spec.settings, "training_contract": contract},
                    fold_scores=fold_scores,
                    oof_score=oof,
                    runtime_sec=perf_counter() - start,
                    code_version=code_version(REPO_ROOT),
                    inputs=inputs,
                )
                publish_gated_cv(
                    store,
                    reservation,
                    record,
                    write,
                    source=spec,
                    before_training=evidence,
                    assess=assess,
                )
            print(run_id, oof, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "cv", "select"))
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--run-ids", nargs="+")
    parser.add_argument("--reuse-baseline")
    args = parser.parse_args()
    essays, identity, summary = read_corpus()
    folds = splits(essays)
    if args.action == "prepare":
        target = COMP / "outputs"
        target.mkdir(exist_ok=True)
        (target / "eda.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (target / "folds.json").write_text(
            json.dumps(
                {
                    "data": identity,
                    "split": SPLIT,
                    "folds": dict(zip([e.key for e in essays], folds.tolist(), strict=True)),
                }
            ),
            encoding="utf-8",
        )
        print(len(essays), np.bincount(folds).tolist(), identity)
        return
    raw = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    plan = SelectionPlan(tuple(raw["candidates"]), raw["tolerance"])
    store = RunStore(COMP)
    if args.action == "cv":
        cv(
            store,
            essays,
            identity,
            folds,
            plan,
            args.run_ids or list(plan.candidates),
            args.reuse_baseline,
        )
    else:
        result = select_runs(store, plan, assessor(essays, identity, folds))
        write_selection(args.receipt, result)
        print(result)


if __name__ == "__main__":
    main()
