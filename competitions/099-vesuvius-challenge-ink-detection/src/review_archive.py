"""LF checkout から封印時のバイト列を隔離して再監査する。"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import analyze
import finalize
import torch
from experiment import COMP, DATA, REPO, STORE, CVData, load_plan, recipe_for, source_for
from finalize import CSV, EVIDENCE, MODEL, PRED, PROFILE
from fragments import cv_sources
from review_chain import holdout_digest, nominated_paths, verify_chain
from review_diagnostics import bundle
from review_parity import compare_reload, compare_submission
from submission import restored

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    JsonSchema,
    ReconcilerContract,
    TableSchema,
    ValidatorContract,
    verify_analysis_bundle,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import SourceSpec, audit_export, verify_cv_run
from kumite.runs import RunStore

FINAL = "final-099"


def json_file(path: Path) -> dict:
    return json.loads(path.read_bytes())


def sealed_bytes(current: bytes, digest: str) -> bytes:
    """内容の編集は許さず、期待値に一致する改行表現だけを返す。"""
    lf = current.replace(b"\r\n", b"\n")
    tail_crlf = lf[:-1] + b"\r\n" if lf.endswith(b"\n") else lf
    for possible in (current, lf, lf.replace(b"\n", b"\r\n"), tail_crlf):
        if sha256(possible).hexdigest() == digest:
            return possible
    raise ValueError("封印済み SHA-256 に一致する改行表現がありません")


def histories(comp: Path) -> tuple[dict[str, str], dict]:
    cv = RunStore(comp)
    exports = RunStore(comp / "outputs/exports")
    old = json_file(comp / "analysis-manifest.json")
    files: dict[str, str] = {}

    def include(mapping: dict[str, str]) -> None:
        for path, digest in mapping.items():
            if files.setdefault(path, digest) != digest:
                raise ValueError(f"封印済みソース間でハッシュが一致しません: {path}")

    for run_id in old["parameters"]["run_ids"]:
        include(
            json.loads(json_file(cv.artifact_path(run_id, "cv_evidence.json"))["source"])["files"]
        )
    include(
        json.loads(json_file(exports.artifact_path(FINAL, "export_evidence.json"))["source"])[
            "files"
        ]
    )
    include(old["code_files"])
    return files, old


def checkout(root: Path, directory: Path, names: set[str]) -> Path:
    """独立 Git リポジトリの index から .gitattributes に従った LF 版を取り出す。"""
    index_repo = directory / "index"
    index_repo.mkdir()
    for name in (*sorted(names), ".gitattributes"):
        source = (root / name).resolve()
        if not source.is_relative_to(root):
            raise ValueError(f"ソースがリポジトリ外を参照しています: {name}")
        target = index_repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    target = directory / "checkout"
    target.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=index_repo, check=True)
    subprocess.run(["git", "-c", "core.autocrlf=false", "add", "--all"], cwd=index_repo, check=True)
    subprocess.run(
        ["git", "checkout-index", "--all", f"--prefix={target.as_posix()}/"],
        cwd=index_repo,
        check=True,
    )
    return target


def projection(comp: Path, mode: str) -> None:
    files, old = histories(comp)
    relative = comp.relative_to(REPO)
    extra = {
        (relative / "src" / name).as_posix()
        for name in (
            "review_archive.py",
            "review_chain.py",
            "review_diagnostics.py",
            "review_parity.py",
        )
    }
    with TemporaryDirectory(dir=comp / "outputs", prefix="review-lf-") as temp:
        working = Path(temp)
        clean = checkout(REPO, working, set(files) | extra)
        projected = working / "sealed"
        transformed = []
        for name, digest in files.items():
            raw = (clean / name).read_bytes()
            try:
                candidate = sealed_bytes(raw, digest)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
            if raw != candidate:
                transformed.append(name)
            target = projected / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(candidate)
        for name in extra:
            shutil.copyfile(clean / name, projected / name)
        experiment_files = tuple(old["code_files"])
        if not all(name in transformed for name in experiment_files):
            raise ValueError("旧分析の改行差を LF checkout で再現できません")
        print(f"LF checkout: {len(transformed)} 件を封印時の改行表現に隔離復元", flush=True)
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(projected / "src")
        script = projected / relative / "src/review_archive.py"
        subprocess.run(
            [sys.executable, str(script), "--projected", str(comp), "--mode", mode],
            env=environment,
            check=True,
        )


def audit_existing(real: Path, mode: str) -> None:
    store = RunStore(real)
    exports = RunStore(real / "outputs/exports")
    outputs = real / "outputs"
    raw = real / "data/train"
    data = CVData(cv_sources(raw, 0))
    p4_plan, _, p6_plan, _ = nominated_paths()
    _, selected = verify_chain(
        data,
        p4_plan,
        outputs / "p4-selection.json",
        p6_plan,
        outputs / "p6-selection.json",
        store=store,
    )
    assert selected is not None
    ids = (*load_plan(p4_plan).candidates, *load_plan(p6_plan).candidates)
    for run_id in ids:
        verify_cv_run(
            store,
            run_id,
            data.assess,
            artifact_contract=data.contract(),
            require_level="semantic_reverified",
        )
        print(f"CV 意味再監査: {run_id}", flush=True)

    recipe = recipe_for(selected.winner, load_plan(p6_plan))
    source = source_for(recipe, p6_plan)
    cv_evidence = json_file(store.artifact_path(selected.winner, "cv_evidence.json"))
    if source.snapshot() != cv_evidence["source"]:
        raise ValueError("選定モデルの封印済みソースが一致しません")
    digest = holdout_digest(
        raw / "3/inklabels.png", outputs / "official-holdout-label.sha256", store=exports
    )
    finalize.DATA = raw
    analyze.STORE = store
    valid = finalize.holdout_fragment(digest).read_valid()
    source = SourceSpec(
        REPO,
        (*source.files, *finalize.EXPORT_FILES),
        source.settings,
        source.import_roots,
        source.execution,
    )
    reconciliation = ReconcilerContract(
        "vesuvius_holdout_v1",
        source,
        finalize.evidence,
        settings={"labels_sha256": digest},
    )
    contract = ArtifactContract(
        {
            MODEL: ValidatorContract("vesuvius_model_v1", source, finalize.validate_checkpoint),
            PRED: ArraySchema((int(valid.sum()),), "float32", min_value=0.0, max_value=1.0),
            EVIDENCE: JsonSchema(
                required_keys=(
                    "fragment",
                    "labels_sha256",
                    "prediction_sha256",
                    "counts",
                    "f05",
                    "precision",
                    "recall",
                    "positive_rate",
                )
            ),
            PROFILE: JsonSchema(required_keys=("training_sec", "peak_vram_mib", "parameters")),
            CSV: TableSchema(
                ("Id", "Predicted"), id_column="Id", expected_ids=("a", "b"), expected_rows=2
            ),
        },
        roles={
            MODEL: "model",
            PRED: "holdout_prediction",
            EVIDENCE: "holdout_evidence",
            CSV: "submission",
        },
    )
    audit = audit_export(
        exports,
        FINAL,
        artifact_contract=contract,
        reconcilers={EVIDENCE: reconciliation},
        require_level="semantic_reverified",
        expected_selection=selected,
    )
    final = exports.artifact_path(FINAL, EVIDENCE).parent
    old = verify_analysis_bundle(
        real / "analysis-manifest.json",
        cv_store=store,
        export_store=exports,
        repo_root=REPO,
        recompute=lambda _: analyze.recompute(data, ids, final),
        require_level="analysis_reproduced",
    )
    torch.set_num_threads(2)
    with TemporaryDirectory(dir=outputs, prefix="review-parity-") as temp:
        root = Path(temp)
        checkpoint = exports.artifact_path(FINAL, MODEL)
        parity = compare_submission(root / "portable", recipe, restored(checkpoint, recipe, "cpu"))
        reload = compare_reload(root / "reload", checkpoint, recipe)
    evidence = {
        "phase": "posthoc",
        "cv_semantic_reverified": list(ids),
        "p4_selection_sha256": file_sha256(outputs / "p4-selection.json"),
        "p6_selection_sha256": file_sha256(outputs / "p6-selection.json"),
        "winner": selected.winner,
        "historical_export": audit.level,
        "historical_analysis": old.analysis_id,
        "historical_export_sha256": file_sha256(
            exports.artifact_path(FINAL, "export_evidence.json")
        ),
        "official_holdout_sha256": digest,
        "execution_path_parity": parity,
        "export_reload": reload,
    }
    print(json.dumps(evidence, ensure_ascii=False, indent=2), flush=True)
    if mode != "audit":
        bundle(data, ids, real.parents[1], store=store, verify=mode == "verify")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projected", type=Path)
    parser.add_argument("--mode", choices=("audit", "record", "verify"), default="audit")
    parser.add_argument("--preflight-p6", type=Path)
    args = parser.parse_args()
    if args.preflight_p6:
        p4, receipt, _, _ = nominated_paths()
        verify_chain(CVData(cv_sources(DATA, 0)), p4, receipt, args.preflight_p6, store=STORE)
        print("学習前検証: P4 再照合と P6 対照契約を確認。学習は未実行。")
    elif args.projected:
        audit_existing(args.projected.resolve(), args.mode)
    else:
        projection(COMP, args.mode)


if __name__ == "__main__":
    main()
