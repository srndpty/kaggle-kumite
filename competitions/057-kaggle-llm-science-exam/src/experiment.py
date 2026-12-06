"""凍結モデルの比較、選定、最終出力を Quality Gate v2 で実行する。"""

import argparse
import json
import re
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import transformers
from prepare import COMP, FILES, OUTPUT, SEED, SPLIT, asset_record, file_hashes, provenance
from science import (
    MODEL_FILES,
    PROMPT_VERSION,
    Reader,
    Recipe,
    contributions,
    questions,
    ranks,
    score,
    submission,
    validate_retrieval,
)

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

P4 = {"E00": Recipe(), "E01": Recipe(1), "E02": Recipe(1, True), "E03": Recipe(3, True)}
DETAILS = {
    "E00": ("凍結モデルの基準順位を得る", "検索本文なし"),
    "E01": ("関連本文で正解順位が上がる", "問題文検索の1チャンクを追加"),
    "E02": ("選択肢の用語で検索が改善する", "検索クエリに選択肢を追加"),
    "E03": ("複数記述を使うと根拠がそろう", "取得数を3チャンクに変更"),
    "S00": ("P4 の予測を再認証する", "対照"),
    "S01": ("位置依存が小さくなる", "選択肢の5循環配置を平均"),
}


def verify_comparison_baseline(
    store: RunStore,
    stage: str,
    key: str,
    baseline: str,
    expected: ExecutionContract,
) -> None:
    """P4 の検索比較は、同じ実行契約で残っている E00 だけを対照にする。"""
    if stage == "p4" and key != "E00":
        verify_parent_execution(store, baseline, expected)


def pair(y: np.ndarray, groups: np.ndarray, base: np.ndarray, other: np.ndarray) -> dict:
    diff = contributions(y, other) - contributions(y, base)
    delta = ranks(y, other) - ranks(y, base)
    _, labels = np.unique(groups, return_inverse=True)
    size = np.bincount(labels)
    sums = np.bincount(labels, weights=diff)
    keys = np.random.default_rng(SEED).integers(len(size), size=(10_000, len(size)))
    simulated = sums[keys].sum(axis=1) / size[keys].sum(axis=1)
    return {
        "delta": float(diff.mean()),
        "bootstrap95": np.quantile(simulated, [0.025, 0.975]).tolist(),
        "rank_improved": int((delta < 0).sum()),
        "rank_worsened": int((delta > 0).sum()),
        "rank_unchanged": int((delta == 0).sum()),
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("cv", "select", "export"))
    cli.add_argument("--raw", type=Path, required=True)
    cli.add_argument("--attempt", required=True)
    cli.add_argument("--stage", choices=("p4", "p6"), default="p4")
    cli.add_argument("--recipe", choices=(*P4, "S00", "S01"))
    args = cli.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.attempt):
        cli.error("Invalid attempt")
    if args.action == "cv" and args.recipe not in (P4 if args.stage == "p4" else ("S00", "S01")):
        cli.error("Recipe must belong to the selected stage")
    if args.action != "cv" and args.recipe is not None:
        cli.error("--recipe is only for CV")
    if args.action == "export" and args.stage != "p6":
        cli.error("Export requires P6 selection")

    def name(recipe: str) -> str:
        return f"{recipe}-{args.attempt}"

    receipts = OUTPUT / "attempts" / f"attempt-{args.attempt}"
    p4_receipt, p6_receipt = receipts / "selection.json", receipts / "selection-p6.json"
    if args.stage == "p6" and not p4_receipt.is_file():
        raise FileNotFoundError(p4_receipt)
    prepared = OUTPUT / "prepared"
    manifest_path = prepared / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if (
        manifest["raw"] != provenance(args.raw)
        or manifest["files"] != file_hashes(prepared, (*FILES, "index.json", "split.npz"))
        or manifest["split"] != SPLIT
        or any(
            manifest[f"{m}_sha256"] != file_sha256(Path(__file__).with_name(f"{m}.py"))
            for m in ("prepare", "science")
        )
    ):
        raise ValueError("Prepared inputs differ from manifest")
    digest = file_sha256(manifest_path)
    with np.load(prepared / "split.npz", allow_pickle=False) as data:
        roles, answers, groups = data["roles"], data["y"], data["groups"]
    dev = np.flatnonzero(roles >= 0)
    splits = folds_to_splits(roles[dev])
    y = answers[dev]
    assessment = dense_oof(y, splits, score, expected_shape=(len(dev), 5), data_hash=digest)
    store = RunStore(COMP)
    parent = None
    recipes = P4
    receipt = p4_receipt
    settings = {
        "prompt": PROMPT_VERSION,
        "rank": "stable letter-order tie break",
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "final_fit": "reuse frozen weights and fixed retrieval index",
    }

    def contract(recipe: Recipe) -> ExecutionContract:
        return ExecutionContract(digest, {**settings, "recipe": asdict(recipe)})

    def plan_for(candidates: dict[str, Recipe], donor: str | None) -> SelectionPlan:
        return SelectionPlan(
            tuple(name(k) for k in candidates),
            0.005,
            {
                "parent": donor,
                "settings": settings,
                "recipes": {name(k): asdict(v) for k, v in candidates.items()},
            },
        )

    if args.stage == "p6":
        parent = verify_selection(store, plan_for(P4, None), p4_receipt, assessment).winner
        control = {name(k): v for k, v in P4.items()}[parent]
        verify_parent_execution(store, parent, contract(control))
        recipes = {"S00": control, "S01": replace(control, cycles=5)}
        receipt = p6_receipt
    plan = plan_for(recipes, parent)
    if args.action == "select":
        selected = select_runs(store, plan, assessment)
        receipts.mkdir(parents=True, exist_ok=True)
        write_selection(receipt, selected)
        return

    def source(recipe: Recipe) -> SourceSpec:
        here = Path(__file__).parent.relative_to(REPO_ROOT).as_posix()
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
        return SourceSpec(
            REPO_ROOT,
            (
                "uv.lock",
                *(f"src/kumite/{name}.py" for name in shared),
                *(f"{here}/{name}.py" for name in ("experiment", "science", "prepare", "acquire")),
            ),
            {"parent": parent, "split": SPLIT},
            ("src", here),
            execution=contract(recipe),
        )

    raw_model = args.raw / "model"
    index = json.loads((prepared / "index.json").read_bytes())
    train = questions(prepared / "train.csv", labelled=True)
    if args.action == "cv":
        key = args.recipe
        assert isinstance(key, str)
        recipe = recipes[key]
        verify_comparison_baseline(store, args.stage, key, name("E00"), contract(P4["E00"]))
        dependencies = (
            store.input_hashes(parent or name("E00"), "oof.npy", "retrieval.json")
            if (parent or key != "E00")
            else {}
        )
        clock = time.perf_counter()
        spec = source(recipe)
        with reserve_cv(store, name(key), spec, dependencies, plan) as (reservation, evidence):
            retrieved: list[list[int]] = [[] for _ in dev]
            reader = None if key == "S00" else Reader(raw_model)
            fixed_scores = None
            parent_hits = None
            if parent is not None:
                hits_file = store.artifact_path(parent, "retrieval.json")
                parent_hits = json.loads(
                    checked_bytes(hits_file, dependencies[f"{parent}/retrieval.json"])
                )
                if len(parent_hits) != len(dev):
                    raise ValueError("Parent retrieval rows differ")
                if key == "S00":
                    oof = store.artifact_path(parent, "oof.npy")
                    if file_sha256(oof) != dependencies[f"{parent}/oof.npy"]:
                        raise ValueError("Parent OOF fingerprint differs")
                    fixed_scores = np.load(oof, allow_pickle=False)

            def fold(_train: np.ndarray, valid: np.ndarray) -> FoldOutput:
                if reader is None:
                    assert fixed_scores is not None and parent_hits is not None
                    values, hits = fixed_scores[valid], [parent_hits[i] for i in valid]
                else:
                    values, hits = reader.infer([train[dev[i]] for i in valid], index, recipe)
                if parent_hits is not None and hits != [parent_hits[i] for i in valid]:
                    raise ValueError("P6 changed retrieval")
                for i, hit in zip(valid, hits, strict=True):
                    retrieved[i] = hit
                return FoldOutput(values, np.empty(0), {"map3": score(y[valid], values)})

            result = cross_fit_splits(len(dev), splits, fold)
            evaluation = Evaluation(
                "057",
                "map3",
                True,
                score,
                digest,
                SPLIT,
                array_sha256(split_roles(len(dev), splits)),
                SEED,
            )

            def write_cv(out: Path) -> None:
                (out / "retrieval.json").write_text(json.dumps(retrieved), encoding="utf-8")
                if dependencies:
                    ref = parent or name("E00")
                    file = store.artifact_path(ref, "oof.npy")
                    if file_sha256(file) != dependencies[f"{ref}/oof.npy"]:
                        raise ValueError("Comparison OOF fingerprint differs")
                    base = np.load(file, allow_pickle=False)
                    (out / "comparison.json").write_text(
                        json.dumps(pair(y, groups[dev], base, result.oof)), encoding="utf-8"
                    )

            publish_cv_run(
                store,
                reservation,
                evaluation,
                Trial(
                    *DETAILS[key],
                    "FLAN-T5-base",
                    "official + OpenStax",
                    params=asdict(recipe),
                    inputs=dependencies,
                ),
                y,
                splits,
                result,
                time.perf_counter() - clock,
                write_cv,
                save_query=False,
                gate=(spec, evidence, (len(dev), 5)),
            )
        return

    selected = verify_selection(store, plan, receipt, assessment)
    recipe = {name(k): v for k, v in recipes.items()}[selected.winner]
    hold = np.flatnonzero(roles == -1)
    test = questions(prepared / "test.csv", labelled=False)
    receipt_sha = file_sha256(receipt)
    notebook = Path(__file__).resolve().parents[1] / "notebooks" / "predict.py"

    def held(values: np.ndarray) -> dict:
        return {
            "map3": score(answers[hold], values),
            "rows": array_sha256(hold),
            "selection": receipt_sha,
        }

    def write(out: Path, _winner: object) -> None:
        shutil.copyfile(prepared / "index.json", out / "index.json")
        shutil.copyfile(Path(__file__).with_name("science.py"), out / "science.py")
        shutil.copyfile(notebook, out / "predict.py")
        for file in MODEL_FILES:
            shutil.copyfile(raw_model / file, out / file)
        (out / "science-assets.json").write_text(json.dumps(asdict(recipe)), encoding="utf-8")
        (out / "asset-provenance.json").write_text(
            json.dumps(asset_record(manifest["raw"])),
            encoding="utf-8",
        )
        reader = Reader(out)
        values, hits = reader.infer([train[i] for i in hold], index, recipe)
        np.save(out / "holdout.npy", values)
        (out / "holdout.json").write_text(json.dumps(held(values)), encoding="utf-8")
        prediction, test_hits = reader.infer(test, index, recipe)
        (out / "retrieval.json").write_text(
            json.dumps({"holdout": hits, "test": test_hits}), encoding="utf-8"
        )
        submission(out / "submission.csv", prepared / "sample_submission.csv", test, prediction)

    def validate(out: Path) -> None:
        if (
            json.loads((out / "holdout.json").read_bytes())
            != held(np.load(out / "holdout.npy", allow_pickle=False))
            or file_sha256(receipt) != receipt_sha
            or file_hashes(out, MODEL_FILES) != manifest["raw"]["model"]
            or file_sha256(out / "index.json") != manifest["files"]["index.json"]
            or file_sha256(out / "predict.py") != file_sha256(notebook)
            or file_sha256(out / "science.py")
            != file_sha256(Path(__file__).with_name("science.py"))
            or json.loads((out / "science-assets.json").read_bytes()) != asdict(recipe)
            or json.loads((out / "asset-provenance.json").read_bytes())
            != asset_record(manifest["raw"])
        ):
            raise ValueError("Export evidence differs")
        validate_retrieval(
            json.loads((out / "retrieval.json").read_bytes()),
            json.loads((out / "index.json").read_bytes()),
            [train[i] for i in hold],
            test,
            recipe,
        )
        reloaded = Reader(out)
        values, hits = reloaded.infer(test, json.loads((out / "index.json").read_bytes()), recipe)
        if hits != json.loads((out / "retrieval.json").read_bytes())["test"]:
            raise ValueError("Reloaded retrieval differs")
        replay = out / "replay.csv"
        submission(replay, prepared / "sample_submission.csv", test, values)
        if file_sha256(replay) != file_sha256(out / "submission.csv"):
            raise ValueError("Reloaded submission differs")
        replay.unlink()

    publish_export(
        store,
        name("F00"),
        plan=plan,
        receipt=receipt,
        assess=assessment,
        source=source(recipe),
        write=write,
        validate_outputs=validate,
        export_files=(notebook.relative_to(REPO_ROOT).as_posix(),),
        required_outputs=(
            "submission.csv",
            "holdout.json",
            "holdout.npy",
            "index.json",
            "retrieval.json",
            "science-assets.json",
            "asset-provenance.json",
            "science.py",
            "predict.py",
            *MODEL_FILES,
        ),
    )


if __name__ == "__main__":
    main()
