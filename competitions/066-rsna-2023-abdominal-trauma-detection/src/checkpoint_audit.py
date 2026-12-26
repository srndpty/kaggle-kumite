"""提出に使う fold チェックポイントを、後から観測した値として記録する。

**なぜ別 ID の監査になるのか。**
E06 の実行契約は `export_retrain_policy = "cv_fold_ensemble_from_sealed_checkpoints"` を
宣言しているが、`experiment.py` の `ArtifactContract` は `oof.csv` /
`raw_patient_probs.npy` / `fold_metrics.json` の 3 件しか成果物に入れていない。
つまり **チェックポイントは学習時に封印されていない**。宣言と実態が食い違っている。

この記録は「学習時に封印した値」ではなく、**公開後にローカルで観測した値**である
（AGENTS.md の用語でいう `local_observed`）。ファイルが E06 の学習で作られたものである
ことの証明にはならない。提出 Notebook はここに記録したハッシュを照合するので、
**この記録より後の差し替え**は検出できるが、**記録より前の差し替え**は検出できない。

E06 の記録は追記のみなので書き換えず、別 ID の監査として残す。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from data import COMPETITION_DIR
from inputs import COMPETITION_REL

from kumite.contracts import AnalysisManifest, audit_analysis_bundle, write_analysis_bundle
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.runs import RunStore

ANALYSIS_ID = "p7_checkpoint_audit_v3"
N_FOLDS = 5
SEALED_CHECKPOINT_NAMES = tuple(f"fold{fold}.pt" for fold in range(N_FOLDS))
CHECKPOINT_DIR = COMPETITION_DIR / "outputs" / "checkpoints"
ANALYSIS_DIR = COMPETITION_DIR / "analysis"
AUDIT_CODE_FILES = (
    f"{COMPETITION_REL}/src/checkpoint_audit.py",
    f"{COMPETITION_REL}/src/inference_core.py",
)
TRACKED_RUN_ARTIFACTS = ("oof.csv", "fold_metrics.json")


def sealed_checkpoint_paths(run_id: str, store: RunStore) -> list[Path] | None:
    """RunStore に封印されたチェックポイントがあれば、ハッシュ照合済みのパス列を返す。

    新規 run（`experiment.py` が CV 公開と一緒に `fold0.pt`〜`fold4.pt` を封印した run）では
    **RunStore 内の封印済みファイルを正本とする**（レビュー指摘 P2-1）。
    `store.artifact_path()` は毎回ログの封印ハッシュと実ファイルの SHA-256 を照合するため、
    外部の `outputs/checkpoints/<run_id>/` を後から差し替えても一切参照されない。

    既存 E06 のように学習時に封印していない run は `None` を返す。
    一部の fold だけ封印されている半端な状態は異常として落とす。
    """
    try:
        record = store.record(run_id)
    except LookupError:
        return None
    present = [name for name in SEALED_CHECKPOINT_NAMES if name in record.artifacts]
    if not present:
        return None
    if len(present) != N_FOLDS:
        missing = [name for name in SEALED_CHECKPOINT_NAMES if name not in record.artifacts]
        raise ValueError(f"run {run_id} の封印済みチェックポイントが揃っていません: {missing}")
    return [store.artifact_path(run_id, name) for name in SEALED_CHECKPOINT_NAMES]


def checkpoint_provenance(run_id: str, *, store: RunStore | None = None) -> str:
    """その run のチェックポイントが学習時封印か事後観測かを返す。"""
    active_store = RunStore(COMPETITION_DIR) if store is None else store
    return (
        "sealed" if sealed_checkpoint_paths(run_id, active_store) is not None else "local_observed"
    )


def resolve_recipe_name(run_id: str, *, store: RunStore | None = None) -> str:
    """`run_id` からレシピ名を解決する（`--attempt` で `E06-r2` → `E06` を分離する）。

    RunStore に記録があれば `record.params["recipe"]` を正本とし、未記録のときだけ
    `run_id` 自体をレシピ名として扱う。
    """
    active_store = RunStore(COMPETITION_DIR) if store is None else store
    try:
        record = active_store.record(run_id)
    except LookupError:
        return run_id
    recipe = record.params.get("recipe")
    return str(recipe) if isinstance(recipe, str) and recipe else run_id


def checkpoint_paths(run_id: str, *, store: RunStore | None = None) -> list[Path]:
    """その run の fold チェックポイントを fold 順に返す。欠けていれば落とす。

    **新規 run は RunStore の封印済みファイルを正本とする**（レビュー指摘 P2-1）。
    封印済みファイルが存在する run では、外部の `outputs/checkpoints/<run_id>/` を
    一切参照しない。

    学習時に封印していない既存 run（E06 など）に限り、事後観測の外部パス
    （`checkpoints/<run_id>/fold<N>.pt` または `checkpoints/<run_id>_fold<N>.pt`）を返す。
    両方あるときは、どちらを使うべきか決められないので落とす。
    """
    active_store = RunStore(COMPETITION_DIR) if store is None else store
    sealed = sealed_checkpoint_paths(run_id, active_store)
    if sealed is not None:
        return sealed

    nested = [CHECKPOINT_DIR / run_id / f"fold{fold}.pt" for fold in range(N_FOLDS)]
    legacy = [CHECKPOINT_DIR / f"{run_id}_fold{fold}.pt" for fold in range(N_FOLDS)]
    has_nested = all(path.is_file() for path in nested)
    has_legacy = all(path.is_file() for path in legacy)
    if has_nested and has_legacy:
        raise ValueError(
            f"チェックポイントが 2 か所にあります: {nested[0].parent} と {legacy[0].parent}。"
            "どちらを提出に使うか決められないので止めます"
        )
    if has_nested:
        return nested
    if has_legacy:
        return legacy
    missing = [str(p.relative_to(CHECKPOINT_DIR)) for p in nested if not p.is_file()]
    missing += [p.name for p in legacy if not p.is_file()]
    raise FileNotFoundError(f"チェックポイントがありません: {missing}")


def checkpoint_dataset_name(run_id: str, path: Path) -> str:
    """Kaggle Dataset と Notebook が使う安定した名前（`<run_id>_fold<N>.pt`）。

    保存場所が RunStore 内の `fold<N>.pt` でも、`checkpoints/<run_id>/fold<N>.pt` でも
    `checkpoints/<run_id>_fold<N>.pt` でも、この名前は変わらない。
    """
    name = path.name
    return name if name.startswith(f"{run_id}_") else f"{run_id}_{name}"


def checkpoint_external_key(path: Path) -> str:
    """`external_outputs` に書く相対パス。実体（退避先）を基準に取る。"""
    return path.resolve().relative_to(external_root()).as_posix()


def observe(run_id: str, *, store: RunStore | None = None) -> dict[str, str]:
    """チェックポイントの SHA-256 を返す（新規 run は封印済み正本、既存 E06 は事後観測）。"""
    return {
        checkpoint_dataset_name(run_id, p): file_sha256(p)
        for p in checkpoint_paths(run_id, store=store)
    }


def build_manifest(store: RunStore, run_id: str) -> AnalysisManifest:
    record = store.record(run_id)
    paths = checkpoint_paths(run_id, store=store)
    provenance = checkpoint_provenance(run_id, store=store)
    observed = {checkpoint_dataset_name(run_id, p): file_sha256(p) for p in paths}
    note = (
        "RunStore に学習時封印されたチェックポイントを参照している。"
        if provenance == "sealed"
        else (
            "学習時の封印ではない。E06 の ArtifactContract にチェックポイントが"
            "含まれていないため、公開後にローカルで観測した値として記録する。"
        )
    )
    return AnalysisManifest(
        analysis_id=ANALYSIS_ID,
        competition_id=record.competition_id,
        input_runs={
            run_id: {
                artifact: file_sha256(store.artifact_path(run_id, artifact))
                for artifact in TRACKED_RUN_ARTIFACTS
            }
        },
        code_files={rel: file_sha256(REPO_ROOT / rel) for rel in AUDIT_CODE_FILES},
        parameters={
            "run_id": run_id,
            "n_folds": N_FOLDS,
            "provenance": provenance,
            "note": note,
        },
        results={
            "oof_score": record.oof_score,
            "checkpoint_count": len(observed),
            "total_bytes": sum(p.stat().st_size for p in paths),
        },
        external_outputs={checkpoint_external_key(path): file_sha256(path) for path in paths},
    )


def external_root() -> Path:
    """`external_outputs` の基準。

    `dev storage relocate` により `outputs` は退避先ドライブへのリンクなので、
    `COMPETITION_DIR` を基準にすると `resolve()` 後に基準の外へ出てしまい
    `is_relative_to` が通らない。実体側の親を基準にする。
    """
    return (COMPETITION_DIR / "outputs").resolve().parent


def audit_path() -> Path:
    return ANALYSIS_DIR / f"{ANALYSIS_ID}.json"


def load_expected(run_id: str, *, store: RunStore | None = None) -> dict[str, str]:
    """チェックポイントの期待ハッシュを返す。提出 Notebook の生成が使う。

    新規 run（封印済み）は RunStore の封印ハッシュをそのまま正本として返す。
    既存 E06（未封印）は記録済みの事後観測監査から読む。
    """
    active_store = RunStore(COMPETITION_DIR) if store is None else store
    sealed = sealed_checkpoint_paths(run_id, active_store)
    if sealed is not None:
        record = active_store.record(run_id)
        return {
            checkpoint_dataset_name(run_id, path): str(record.artifacts[path.name])
            for path in sealed
        }
    data: dict[str, Any] = json.loads(audit_path().read_text(encoding="utf-8"))
    if data["parameters"]["run_id"] != run_id:
        raise ValueError(f"監査記録の run が違います: {data['parameters']['run_id']} != {run_id}")
    return {
        checkpoint_dataset_name(run_id, Path(rel)): sha
        for rel, sha in data["external_outputs"].items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "verify"))
    parser.add_argument("--run", default="E06")
    args = parser.parse_args()

    store = RunStore(COMPETITION_DIR)
    manifest = build_manifest(store, args.run)
    path = audit_path()
    if args.action == "write":
        ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
        write_analysis_bundle(path, manifest)
        print(json.dumps(dict(manifest.external_outputs), ensure_ascii=False, indent=2))
    else:
        report = audit_analysis_bundle(
            path,
            cv_store=store,
            repo_root=REPO_ROOT,
            external_root=external_root(),
            recompute=lambda _: dict(manifest.results),
            require_level="analysis_reproduced",
        )
        print(
            json.dumps(
                {"level": report.level, "unverified": report.unverified_aspects},
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
