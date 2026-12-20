"""正式 export と Kaggle の採点結果を結合する外部評価 receipt。

ローカル側（最終採用記録・正式 export・正本チェックポイント）は毎回再検証する。
Kaggle 側（Notebook バージョン・Dataset・Submission）は API で観測した値として記録し、
採点済み Submission の URL・取り直した Notebook のセル・実行ログ・Dataset 参照が
正式 export と矛盾しないことを照合する。Kaggle の値そのものは再取得しない（観測値）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from export import EXPORT_KERNEL_META, EXPORT_NOTEBOOK, audit_official_export
from final_selection import FINAL_SELECTION_REL
from inputs import COMPETITION_DIR, COMPETITION_SLUG, OUTPUTS_DIR

from kumite.provenance import file_sha256
from kumite.runs import RunStore

RECEIPT_DIR = COMPETITION_DIR / "external_eval"
EVIDENCE_DIR = OUTPUTS_DIR / "external_eval"
RECEIPT_VERSION = 1
EXPECTED_ENSEMBLE_LINE = "ensemble: fold_sigmoid_mean_then_k083"


def _canonical_sha(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def notebook_cell_sources_sha256(path: Path) -> str:
    """Kaggle は ipynb を再直列化するので、セル種別とソースだけを比較対象にする。"""
    nb = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    cells: list[list[str]] = []
    for cell in cast(list[dict[str, Any]], nb["cells"]):
        raw = cell["source"]
        src = "".join(cast(list[str], raw)) if isinstance(raw, list) else str(raw)
        cells.append([str(cell["cell_type"]), src])
    return _canonical_sha(cells)


def _kernel_stdout(log_path: Path) -> str:
    entries = cast(list[dict[str, Any]], json.loads(log_path.read_text(encoding="utf-8")))
    return "".join(str(e["data"]) for e in entries if e.get("stream_name") == "stdout")


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


def bind_kaggle_evidence(
    *,
    export_id: str,
    export_notebook: Path,
    export_kernel_meta: Path,
    pulled_notebook: Path,
    pulled_kernel_meta: Path,
    kernel_log: Path,
    observation: Path,
    kernel_version: int,
) -> dict[str, object]:
    """Kaggle 側の観測値が正式 export と矛盾しないことを照合し、receipt の Kaggle 部分を返す。"""
    obs = cast(dict[str, dict[str, Any]], json.loads(observation.read_text(encoding="utf-8")))
    sub, kernel, dataset = obs["submission"], obs["kernel"], obs["model_dataset"]
    exp_meta = cast(dict[str, Any], json.loads(export_kernel_meta.read_text(encoding="utf-8")))
    pulled_meta = cast(dict[str, Any], json.loads(pulled_kernel_meta.read_text(encoding="utf-8")))

    kernel_ref = str(kernel["ref"])
    if pulled_meta["id"] != kernel_ref:
        raise ValueError(f"取り直した Notebook の ID が観測値と一致しません: {pulled_meta['id']}")
    for key in ("dataset_sources", "kernel_sources", "competition_sources"):
        if sorted(pulled_meta[key]) != sorted(exp_meta[key]):
            raise ValueError(f"Kaggle 側の {key} が正式 export と一致しません")
    if pulled_meta["enable_internet"] or not pulled_meta["enable_gpu"]:
        raise ValueError("Kaggle 側の実行設定（インターネット無効・GPU）が export と一致しません")
    if exp_meta["competition_sources"] != [COMPETITION_SLUG]:
        raise ValueError("export の競技ソースが不正です")

    export_cells = notebook_cell_sources_sha256(export_notebook)
    pulled_cells = notebook_cell_sources_sha256(pulled_notebook)
    if export_cells != pulled_cells:
        raise ValueError("Kaggle 上の Notebook のセルが正式 export の Notebook と一致しません")

    url = str(sub["url"])
    prefix = f"/code/{kernel_ref}?scriptVersionId="
    if not url.startswith(prefix) or not url[len(prefix) :].isdigit():
        raise ValueError(f"採点済み Submission の参照先が対象 Notebook ではありません: {url}")
    if sub["status"] != "SubmissionStatus.COMPLETE":
        raise ValueError(f"Submission が採点完了していません: {sub['status']}")
    if export_id not in str(sub["description"]):
        raise ValueError("Submission の説明に export ID がありません")

    model_ref = str(dataset["ref"])
    if model_ref not in exp_meta["dataset_sources"]:
        raise ValueError(f"モデル Dataset {model_ref} が Notebook の入力にありません")
    if _parse_time(str(dataset["last_updated"])) >= _parse_time(str(kernel["last_run_time"])):
        raise ValueError(
            "モデル Dataset が Notebook 実行後に更新されています（実行時の版を特定できません）"
        )

    stdout = _kernel_stdout(kernel_log)
    for needle in (EXPECTED_ENSEMBLE_LINE, "target_mode:", "wrote submission.csv"):
        if needle not in stdout:
            raise ValueError(f"Kaggle 実行ログに {needle!r} がありません")
    target_mode = stdout.split("target_mode:", 1)[1].split()[0]

    return {
        "kernel_ref": kernel_ref,
        "kernel_id_no": int(pulled_meta["id_no"]),
        "kernel_version": kernel_version,
        "script_version_id": url[len(prefix) :],
        "metadata_id_in_export": str(exp_meta["id"]),
        "pulled_notebook_sha256": file_sha256(pulled_notebook),
        "notebook_cell_sources_sha256": pulled_cells,
        "kernel_log_sha256": file_sha256(kernel_log),
        "kernel_log_target_mode": target_mode,
        "model_dataset_ref": model_ref,
        "model_dataset_version": int(dataset["current_version_number"]),
        "submission_ref": str(sub["ref"]),
        "submission_status": "COMPLETE",
        "submitted_at": str(sub["date"]),
        "public_score": float(sub["public_score"]),
        "private_score": float(sub["private_score"]),
        "observation_sha256": file_sha256(observation),
        "observed_at": str(obs["observed_at"]) if "observed_at" in obs else "",
    }


def _evidence_paths(export_id: str) -> dict[str, Path]:
    slug = "kumite-rsna-cspine-065-submit-e01-" + export_id.replace("_", "-")
    return {
        "pulled_notebook": EVIDENCE_DIR / f"{slug}.ipynb",
        "pulled_kernel_meta": EVIDENCE_DIR / "kernel-metadata.json",
        "kernel_log": OUTPUTS_DIR / "submissions" / f"{export_id}_out" / f"{slug}.log",
        "observation": EVIDENCE_DIR / f"kaggle_observation_{export_id}.json",
    }


def build_late_receipt(export_id: str, *, kernel_version: int) -> dict[str, object]:
    audit = audit_official_export(export_id)
    export_store = RunStore(COMPETITION_DIR / "outputs" / "exports")
    artifacts = cast(Mapping[str, str], audit["artifacts"])
    kaggle = bind_kaggle_evidence(
        export_id=export_id,
        export_notebook=export_store.artifact_path(export_id, EXPORT_NOTEBOOK),
        export_kernel_meta=export_store.artifact_path(export_id, EXPORT_KERNEL_META),
        kernel_version=kernel_version,
        **_evidence_paths(export_id),
    )
    return {
        "receipt_version": RECEIPT_VERSION,
        "export_id": export_id,
        "final_winner": audit["final_winner"],
        "adopted_phase": audit["adopted_phase"],
        "final_selection_sha256": file_sha256(COMPETITION_DIR / FINAL_SELECTION_REL),
        "adopted_selection_sha256": artifacts["selection.json"],
        "export_audit_level": audit["level"],
        "export_evidence_sha256": artifacts["export_evidence.json"],
        "export_notebook_sha256": artifacts[EXPORT_NOTEBOOK],
        "export_kernel_metadata_sha256": artifacts[EXPORT_KERNEL_META],
        "canonical_weights_run": audit["weights_run"],
        "canonical_model_sha256": audit["canonical_model_sha256"],
        "kaggle": kaggle,
        "verification_scope": (
            "ローカル側（最終採用記録・選定・export 監査・正本チェックポイント・Notebook 埋め込みハッシュ）は"
            "再検証する。Kaggle 側は API の観測値で、Submission URL の scriptVersionId・取り直した Notebook の"
            "セル一致・実行ログ・Dataset 参照と更新時刻の整合までを照合する。Kaggle 上のモデルファイル自体は"
            "Notebook がロード時に埋め込みハッシュで照合して実行を完了したことで間接的に確認する。"
        ),
    }


def receipt_path(export_id: str) -> Path:
    return RECEIPT_DIR / f"{export_id}_late.json"


def write_late_receipt(export_id: str, *, kernel_version: int) -> Path:
    receipt = build_late_receipt(export_id, kernel_version=kernel_version)
    path = receipt_path(export_id)
    if path.exists():
        raise FileExistsError(f"{path} は既にあります（追記専用。検証は verify を使う）")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def verify_late_receipt(export_id: str) -> dict[str, object]:
    path = receipt_path(export_id)
    stored = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    rebuilt = build_late_receipt(export_id, kernel_version=int(stored["kaggle"]["kernel_version"]))
    if rebuilt != stored:
        diff = sorted(k for k in set(stored) | set(rebuilt) if stored.get(k) != rebuilt.get(k))
        raise ValueError(f"外部評価 receipt が再構築結果と一致しません: {diff}")
    return {
        "receipt": str(path),
        "sha256": file_sha256(path),
        "level": "local_reverified_kaggle_observed",
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_w = sub.add_parser("write")
    p_w.add_argument("--export-id", required=True)
    p_w.add_argument("--kernel-version", type=int, required=True)
    p_v = sub.add_parser("verify")
    p_v.add_argument("--export-id", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "write":
        result: object = str(write_late_receipt(args.export_id, kernel_version=args.kernel_version))
    else:
        result = verify_late_receipt(args.export_id)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
