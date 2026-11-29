"""比較ペアの CV、選定、CPU Notebook の export。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from model import SEED, SETTINGS, TFIDF, fit, load_pairs, margins, submission
from split import assign_folds, pair_keys

from kumite.crossfit import FoldOutput, cross_fit_splits, split_roles
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.kaggle_notebook import validate_cpu_notebook, write_cpu_notebook
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, file_sha256, files_sha256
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
SLUG = "jigsaw-toxic-severity-rating"
HYPOTHESES = {
    "E00": "単語特徴の個別分類で有害度順を推定する",
    "E01": "相対差の直接学習で比較順序が改善する",
    "E02": "文字 n-gram が表記や綴りの変化を拾う",
    "E03": "注釈者の逆頻度重みで比較の偏りを弱める",
    "E04": "コメント単位の有害側選択率で繰り返し出現の偏りを弱める",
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
    "kaggle_notebook",
)


def trial_for(run_id: str) -> str:
    trials = {
        **{name: name for name in ("E00", "E01", "E02", "E03")},
        "E00-baseline": "E00",
        **{f"{name}-{suffix}": name for name in HYPOTHESES for suffix in ("final", "repro")},
    }
    if run_id not in trials:
        raise ValueError(f"未知の run ID: {run_id}")
    return trials[run_id]


def spec_for(plan: Path, trial: str) -> SourceSpec:
    return SourceSpec(
        REPO_ROOT,
        (
            *(
                (COMP / path).relative_to(REPO_ROOT).as_posix()
                for path in ("src/train.py", "src/model.py", "src/split.py", "quality-gates.toml")
            ),
            plan.relative_to(REPO_ROOT).as_posix(),
            *(f"src/kumite/{name}.py" for name in SHARED),
            "pyproject.toml",
            "uv.lock",
        ),
        {"trial": trial, "model": SETTINGS, "tfidf": TFIDF, "seed": SEED},
        import_roots=("src", (COMP / "src").relative_to(REPO_ROOT).as_posix()),
    )


def agreement(labels: np.ndarray, predictions: np.ndarray) -> float:
    return float(np.mean(labels * predictions > 0))


def load_inputs() -> tuple[pd.DataFrame, str]:
    path = DATA / "validation_data.csv"
    digest = file_sha256(path)
    pairs = load_pairs(path)
    check_input(digest)
    return pairs, digest


def check_input(digest: str) -> None:
    if file_sha256(DATA / "validation_data.csv") != digest:
        raise ValueError("処理中に比較ラベルの入力が変更されました")


def evaluate(pairs: pd.DataFrame, digest: str):
    folds, _ = assign_folds(pair_keys(pairs))
    splits = [(np.flatnonzero(folds != i), np.flatnonzero(folds == i)) for i in range(3)]
    labels = np.ones(len(pairs))
    evaluation = Evaluation(
        "044",
        "Average Agreement",
        True,
        agreement,
        digest,
        "comment-component-v1",
        array_sha256(split_roles(len(labels), splits)),
        SEED,
    )
    return labels, splits, evaluation


def run_cv(
    store: RunStore,
    path: Path,
    plan: SelectionPlan,
    pairs: pd.DataFrame,
    digest: str,
) -> None:
    labels, splits, evaluation = evaluate(pairs, digest)

    def check_before_publish(_: Path) -> None:
        check_input(digest)

    for run_id in plan.candidates:
        check_input(digest)
        trial = trial_for(run_id)
        spec = spec_for(path, trial)

        def fold(train: np.ndarray, valid: np.ndarray, trial: str = trial) -> FoldOutput:
            return FoldOutput(
                margins(fit(pairs.iloc[train], trial), pairs.iloc[valid]), np.empty(0)
            )

        with reserve_cv(store, run_id, spec, {}, plan) as (reservation, evidence):
            start = perf_counter()
            result = cross_fit_splits(len(labels), splits, fold)
            publish_cv_run(
                store,
                reservation,
                evaluation,
                Trial(
                    HYPOTHESES[trial],
                    trial,
                    "TF-IDF + LogisticRegression",
                    "official-v1",
                    {"trial": trial},
                ),
                labels,
                splits,
                result,
                perf_counter() - start,
                check_before_publish,
                save_query=False,
                gate=(spec, evidence, labels.shape),
            )


def notebook_source(
    trial: str,
    digest: str,
    *,
    input_root: Path = Path("/kaggle/input"),
    output: Path = Path("/kaggle/working/submission.csv"),
) -> str:
    model_source = (COMP / "src/model.py").read_text(encoding="utf-8")
    return (
        model_source
        + f"""
import hashlib

root, = (file.parent for file in Path({input_root.as_posix()!r}).rglob('validation_data.csv')
         if file.parent.name == {SLUG!r})
pair_file = root / 'validation_data.csv'
if hashlib.sha256(pair_file.read_bytes()).hexdigest() != {digest!r}:
    raise ValueError('Unexpected training data')
result = submission(root, fit(load_pairs(pair_file), {trial!r}))
result.to_csv(Path({output.as_posix()!r}), index=False)
"""
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "export"))
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--export-id")
    parser.add_argument("--owner")
    args = parser.parse_args()
    path = args.plan.resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    plan = SelectionPlan(tuple(config["candidates"]), float(config["tolerance"]))
    pairs, digest = load_inputs()
    store = RunStore(COMP)
    if args.action == "cv":
        run_cv(store, path, plan, pairs, digest)
        return
    if not args.receipt:
        parser.error("--receipt が必要です")
    for run_id in plan.candidates:
        if store.record(run_id).params.get("trial") != trial_for(run_id):
            raise ValueError(f"候補と保存済み trial が一致しません: {run_id}")
    labels, splits, _ = evaluate(pairs, digest)
    assess = dense_oof(labels, splits, agreement, expected_shape=labels.shape, data_hash=digest)
    if args.action == "select":
        selection = select_runs(store, plan, assess)
        check_input(digest)
        write_selection(args.receipt, selection)
        return
    if not args.owner or not args.export_id:
        parser.error("--owner と --export-id が必要です")
    selection = verify_selection(store, plan, args.receipt, assess)
    trial = trial_for(selection.winner)
    code = notebook_source(trial, digest)
    kernel = f"{args.owner}/kumite-jigsaw-severity-{args.export_id}"
    title = f"Kumite Jigsaw Severity {args.export_id}"
    inputs = (DATA / "comments_to_score.csv", DATA / "sample_submission.csv")
    infer = files_sha256(inputs)

    def write(out: Path, _: object) -> None:
        write_cpu_notebook(out, code, kernel_id=kernel, title=title, competition=SLUG)
        submission(DATA, fit(pairs, trial)).to_csv(out / "submission.csv", index=False)
        (out / "input-provenance.json").write_text(
            json.dumps({"train": digest, "local_preview": infer}), encoding="utf-8"
        )

    def validate(out: Path) -> None:
        validate_cpu_notebook(out, code, kernel_id=kernel, title=title, competition=SLUG)
        check_input(digest)
        if files_sha256(inputs) != infer:
            raise ValueError("処理中にローカルの推論入力が変更されました")

    print(
        publish_export(
            store,
            args.export_id,
            plan=plan,
            receipt=args.receipt,
            assess=assess,
            source=spec_for(path, trial),
            write=write,
            validate_outputs=validate,
            required_outputs=(
                "submit.ipynb",
                "kernel-metadata.json",
                "submission.csv",
                "input-provenance.json",
            ),
        )
    )


if __name__ == "__main__":
    main()
