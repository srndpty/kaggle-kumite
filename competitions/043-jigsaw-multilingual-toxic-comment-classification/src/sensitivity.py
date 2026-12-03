"""固定済み OOF と同一入力で、反復予算と重み総和を診断する。"""

import argparse
import time
from dataclasses import replace

import numpy as np
from experiment import COMP, adaptation_labels, fit_classifier, load_dataset, predict, score, source
from prepare import SEED, SPLIT_VERSION

from kumite.checks import check_label_independence
from kumite.crossfit import FoldOutput, cross_fit_splits, folds_to_splits, split_roles
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.provenance import array_sha256
from kumite.quality_gates import ExecutionContract, SelectionPlan, reserve_cv
from kumite.runs import RunStore

CONFIG = {
    "D00": ("E00", 1000, False),
    "D02": ("E02", 1000, False),
    "D03": ("E03", 1000, False),
    "D04": ("E03", 1000, True),
    "D03-replay": ("E03", 300, False),
    "D00-replay": ("E00", 300, False),
    "D01-replay": ("E01", 300, False),
    "D02-replay": ("E02", 300, False),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", choices=tuple(CONFIG), default=tuple(CONFIG))
    args = parser.parse_args()
    data = load_dataset(COMP, historical=True)
    dev = data.tables["dev"]
    y = dev["toxic"].to_numpy(dtype=int)
    splits = folds_to_splits(dev["fold"].to_numpy(dtype=int))
    evaluation = Evaluation(
        "043",
        "roc_auc",
        True,
        score,
        data.manifest_hash,
        SPLIT_VERSION,
        array_sha256(split_roles(len(dev), splits)),
        SEED,
    )
    plan = SelectionPlan(tuple(CONFIG), configuration=CONFIG)
    store = RunStore(COMP)
    for run in args.runs:
        variant, max_iter, normalized = CONFIG[run]
        base = source(data, (variant,), None)
        assert base.execution is not None
        params = {**base.execution.training, "max_iter": max_iter, "normalize_weight": normalized}
        spec = replace(
            base,
            files=(
                *base.files,
                COMP.joinpath("src/sensitivity.py").relative_to(base.root).as_posix(),
            ),
            execution=ExecutionContract(data.manifest_hash, params),
        )
        started = time.perf_counter()
        with reserve_cv(store, run, spec, {}, plan) as (reservation, evidence):
            fixed = None
            fixed_info: dict[str, object] = {}
            if variant != "E03":
                model = fit_classifier(
                    data,
                    variant,
                    np.empty(0, dtype=int),
                    y,
                    max_iter=max_iter,
                    diagnostics=fixed_info,
                )
                fixed = predict(data, model, variant, "dev", np.arange(len(y)))

            def fold(
                train: np.ndarray,
                valid: np.ndarray,
                variant: str = variant,
                max_iter: int = max_iter,
                normalized: bool = normalized,
                fixed: np.ndarray | None = fixed,
                fixed_info: dict[str, object] = fixed_info,
            ) -> FoldOutput:
                if fixed is not None:
                    return FoldOutput(fixed[valid], np.empty(0), fixed_info)
                changed = y.copy()
                changed[valid] = 1 - changed[valid]
                check_label_independence(
                    lambda labels: (adaptation_labels(labels, train),), y, changed
                )
                info: dict[str, object] = {}
                model = fit_classifier(
                    data,
                    variant,
                    train,
                    y,
                    max_iter=max_iter,
                    normalize_weight=normalized,
                    diagnostics=info,
                )
                return FoldOutput(predict(data, model, variant, "dev", valid), np.empty(0), info)

            result = cross_fit_splits(len(y), splits, fold)
            publish_cv_run(
                store,
                reservation,
                evaluation,
                Trial("感度分析", "反復予算または重み総和", variant, "official", params=params),
                y,
                splits,
                result,
                time.perf_counter() - started,
                lambda _: None,
                save_query=False,
                gate=(spec, evidence, y.shape),
            )


if __name__ == "__main__":
    main()
