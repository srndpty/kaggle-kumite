"""公式2課題の GroupKFold で、特徴を1つだけ変えて比較する。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from data import CORPUS_NAME, load_training_table, table_sha256, verify_training_files
from model import SEED, fit_probabilities, fold_matrices, model_settings, nll_features, roc_auc
from split import prompt_splits, random_splits

from kumite.crossfit import FoldOutput, cross_fit_splits, split_roles
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256
from kumite.quality_gates import ExecutionContract, SelectionPlan, SourceSpec, reserve_cv
from kumite.runs import RunStore

COMP = Path(__file__).resolve().parents[1]
MODEL_DIR = COMP / "data" / "distilgpt2"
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
_ORIGINAL_TRIALS = {
    "E00": ("char", "prompt-v1", "char-ngram", "文字 3–5 gram を、課題を分けた分割の基準にする"),
    "E01": ("surface", "prompt-v1", "surface", "表面統計は課題が変わっても文字 n-gram より残る"),
    "E02": (
        "nll",
        "prompt-v1",
        "frozen-nll",
        "凍結した distilgpt2 の平均 NLL は課題をまたいで残る",
    ),
    "E03": (
        "char",
        "random-v1",
        "random-split",
        "同じ文字特徴でも、ランダム分割の AUC は課題分割より高い",
    ),
}
# r2 はクラウド実行の成果物が手元に無いため、重みをローカルの固定ファイルから読む版で E00–E02 をやり直したもの。
# r3 は表ハッシュの改行を LF に固定したあとのやり直し（r2 の data_hash は Windows の CRLF を含む）。
TRIALS = _ORIGINAL_TRIALS | {
    f"{run_id}-{retry}": _ORIGINAL_TRIALS[run_id]
    for run_id in ("E00", "E01", "E02")
    for retry in ("r2", "r3")
}
# d1 は選定後の診断提出用。E00 と同じ構成を、候補が自分だけの計画で学習し直す。
# E03 は分割だけが違い全量学習のモデルは E00 と同じなので、この1本の Late を両方に使う。
TRIALS["E00-d1"] = _ORIGINAL_TRIALS["E00"]
PLANS = {
    "E00": "selection-plan.json",
    "E01": "selection-plan.json",
    "E02": "selection-plan.json",
    "E03": "selection-plan-random.json",
    "E00-r2": "selection-plan-r2.json",
    "E01-r2": "selection-plan-r2.json",
    "E02-r2": "selection-plan-r2.json",
    "E00-r3": "selection-plan-r3.json",
    "E01-r3": "selection-plan-r3.json",
    "E02-r3": "selection-plan-r3.json",
    "E00-d1": "selection-plan-diagnostic.json",
}
FULL_REFIT = "all labeled rows, same seed and block, no extra iterations"


MANIFEST = COMP / "data-manifest.json"


def load_cv(split_version: str):
    verify_training_files(COMP / "data", MANIFEST)
    table = load_training_table(
        COMP / "data" / "train_essays.csv",
        COMP / "data" / "train_prompts.csv",
        COMP / "data" / "external" / CORPUS_NAME,
    )
    texts = table["text"].astype(str).tolist()
    labels = table["generated"].to_numpy(dtype=np.int64)
    prompts = table["prompt_id"].to_numpy(dtype=np.int64)
    splits = prompt_splits(prompts) if split_version == "prompt-v1" else random_splits(labels, SEED)
    roles = split_roles(len(labels), splits)
    evaluation = Evaluation(
        "056",
        "AUC",
        True,
        roc_auc,
        table_sha256(table),
        split_version,
        array_sha256(roles),
        SEED,
    )
    return texts, labels, splits, evaluation


def execution_contract(block: str, split_version: str, data_hash: str) -> ExecutionContract:
    return ExecutionContract(
        data_hash, {**model_settings(block, split_version), "full_refit": FULL_REFIT}
    )


def source_spec(block: str, split_version: str, plan_file: Path, data_hash: str) -> SourceSpec:
    local = (
        Path(__file__),
        COMP / "src" / "data.py",
        COMP / "src" / "features.py",
        COMP / "src" / "model.py",
        COMP / "src" / "split.py",
        COMP / "quality-gates.toml",
        MANIFEST,
        plan_file,
    )
    return SourceSpec(
        REPO_ROOT,
        (
            *(path.relative_to(REPO_ROOT).as_posix() for path in local),
            *(f"src/kumite/{name}.py" for name in SHARED),
            "pyproject.toml",
            "uv.lock",
        ),
        model_settings(block, split_version),
        ("src", (COMP / "src").relative_to(REPO_ROOT).as_posix()),
        execution_contract(block, split_version, data_hash),
    )


def read_plan(path: Path) -> SelectionPlan:
    raw = json.loads(path.read_text(encoding="utf-8"))
    configuration = raw["configuration"]
    if not isinstance(configuration, dict):
        raise ValueError("選定計画に実効設定がありません")
    return SelectionPlan(tuple(raw["candidates"]), float(raw["tolerance"]), configuration)


def run(trial: str, plan_file: Path) -> None:
    block, split_version, change, hypothesis = TRIALS[trial]
    if plan_file.name != PLANS[trial]:
        raise ValueError(f"{trial} の計画ファイルは {PLANS[trial]} です")
    texts, labels, splits, evaluation = load_cv(split_version)
    source = source_spec(block, split_version, plan_file, evaluation.data_hash)
    store = RunStore(COMP)
    nll: np.ndarray | None = None
    nll_record: dict[str, object] = {}

    def write_extra(output: Path) -> None:
        # NLL の run は、使ったキャッシュの生成契約・値のハッシュ・計算時間を成果物に残す。
        if block == "nll":
            (output / "nll-cache.json").write_text(json.dumps(nll_record), encoding="utf-8")

    def fit_fold(train_idx: np.ndarray, valid_idx: np.ndarray) -> FoldOutput:
        x_train, x_valid = fold_matrices(texts, train_idx, valid_idx, block, nll)
        scores = fit_probabilities(x_train, labels[train_idx], x_valid)
        return FoldOutput(scores, np.empty(0, dtype=np.float64), {"valid": len(valid_idx)})

    with reserve_cv(store, trial, source, {}, read_plan(plan_file)) as (reservation, evidence):
        if block == "nll":
            nll, nll_record = nll_features(texts, COMP / "data" / "nll-cache" / "train", MODEL_DIR)
        start = perf_counter()
        result = cross_fit_splits(len(labels), splits, fit_fold)
        publish_cv_run(
            store,
            reservation,
            evaluation,
            Trial(
                hypothesis,
                change,
                "LogisticRegression",
                "official-prompts-v1",
                model_settings(block, split_version),
            ),
            labels,
            splits,
            result,
            perf_counter() - start,
            write_extra,
            save_query=False,
            gate=(source, evidence, (len(labels),)),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=TRIALS)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    plan = args.plan or (COMP / PLANS[args.trial])
    run(args.trial, plan.resolve())


if __name__ == "__main__":
    main()
