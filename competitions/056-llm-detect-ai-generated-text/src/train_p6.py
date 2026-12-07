"""E00 と同じ文字 n-gram に、記号除去だけを足して課題分割で学習する。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from features import char_matrices
from model import fit_probabilities, model_settings
from reproduce import normalize_essay
from train import (
    COMP,
    FULL_REFIT,
    SHARED,
    ExecutionContract,
    SourceSpec,
    Trial,
    load_cv,
    publish_cv_run,
    reserve_cv,
)

from kumite.crossfit import FoldOutput, cross_fit_splits
from kumite.paths import REPO_ROOT
from kumite.quality_gates import SelectionPlan
from kumite.runs import RunStore


def _no_extra_artifacts(_output: Path) -> None:
    return None


PLAN_NAME = "selection-plan-p6.json"
RUN_ID = "S00"
CHANGE = "strip-nonletters"
HYPOTHESIS = "記号を除いたあとの文字 3–5 gram は、課題をまたぐと E00 より残らない"


def read_p6_plan(path: Path) -> SelectionPlan:
    raw = json.loads(path.read_text(encoding="utf-8"))
    configuration = raw["configuration"]
    if not isinstance(configuration, dict):
        raise ValueError("選定計画に実効設定がありません")
    return SelectionPlan(tuple(raw["candidates"]), float(raw["tolerance"]), configuration)


def source_spec(plan_file: Path, data_hash: str) -> SourceSpec:
    local = (
        Path(__file__),
        COMP / "src" / "reproduce.py",
        COMP / "src" / "train.py",
        COMP / "src" / "data.py",
        COMP / "src" / "features.py",
        COMP / "src" / "model.py",
        COMP / "src" / "split.py",
        COMP / "quality-gates.toml",
        plan_file,
    )
    training = {
        **model_settings("char", "prompt-v1"),
        "normalize": "lowercase, drop non-letters, collapse whitespace",
        "full_refit": FULL_REFIT,
    }
    return SourceSpec(
        REPO_ROOT,
        (
            *(path.relative_to(REPO_ROOT).as_posix() for path in local),
            *(f"src/kumite/{name}.py" for name in SHARED),
            "pyproject.toml",
            "uv.lock",
        ),
        training,
        ("src", (COMP / "src").relative_to(REPO_ROOT).as_posix()),
        ExecutionContract(data_hash, training),
    )


def run(plan_file: Path) -> None:
    if plan_file.name != PLAN_NAME:
        raise ValueError(f"S00 の計画ファイルは {PLAN_NAME} です")
    texts, labels, splits, evaluation = load_cv("prompt-v1")
    normalized = [normalize_essay(text) for text in texts]
    source = source_spec(plan_file, evaluation.data_hash)
    store = RunStore(COMP)

    def fit_fold(train_idx, valid_idx) -> FoldOutput:
        x_train, x_valid, _ = char_matrices(
            [normalized[i] for i in train_idx],
            [normalized[i] for i in valid_idx],
        )
        scores = fit_probabilities(x_train, labels[train_idx], x_valid)
        info = {"valid": len(valid_idx)}
        return FoldOutput(scores, np.empty(0, dtype=np.float64), info)

    with reserve_cv(store, RUN_ID, source, {}, read_p6_plan(plan_file)) as (reservation, evidence):
        start = perf_counter()
        result = cross_fit_splits(len(labels), splits, fit_fold)
        publish_cv_run(
            store,
            reservation,
            evaluation,
            Trial(
                HYPOTHESIS,
                CHANGE,
                "LogisticRegression",
                "official-prompts-v1",
                {
                    **model_settings("char", "prompt-v1"),
                    "normalize": "lowercase, drop non-letters, collapse whitespace",
                },
            ),
            labels,
            splits,
            result,
            perf_counter() - start,
            _no_extra_artifacts,
            save_query=False,
            gate=(source, evidence, (len(labels),)),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    run((args.plan or (COMP / PLAN_NAME)).resolve())


if __name__ == "__main__":
    main()
