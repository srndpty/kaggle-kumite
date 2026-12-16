"""#097 の成果物契約（CV OOF・固定プローブ予測・モデル束・全行検証付き提出 ZIP）。"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import polars as pl
from inputs import REPO, ROOT, SUBMISSION_COLUMNS, kumite_source_files

from kumite.contracts import ArraySchema, ArtifactContract, JsonSchema, ValidatorContract
from kumite.provenance import file_sha256
from kumite.quality_gates import SourceSpec

OOF_EVAL = "oof_eval.npy"
PROBE_PREDS = "probe_preds.npy"
MODELS_BUNDLE = "models.npz"
FOLD_TRAIN_EVIDENCE = "fold_train_evidence.npz"
SUMMARY_JSON = "summary.json"
SUBMISSION_ZIP = "submission.csv.zip"
SUBMISSION_CSV = "submission.csv"
EXPORT_SUMMARY = "export_summary.json"

# 全行検証時の 1 チャンクあたり行数（約 40MB バイト塊で Polars 厳密パース）
_SUBMISSION_VERIFY_CHUNK_LINES = 2_000_000


def validate_model_bundle(path: Path, settings: Mapping[str, object]) -> Mapping[str, str]:
    """保存された全 fold モデル束 (.npz) の構成・有限性・fold 数を検証する。"""
    n_folds = int(str(settings["n_folds"]))
    expected_arch = str(settings["arch"])
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        if "meta_json" not in keys:
            raise ValueError("models.npz に meta_json が含まれていません")
        meta = json.loads(str(data["meta_json"].item()))
        if meta.get("arch") != expected_arch:
            raise ValueError(f"models.npz の arch 不一致: {meta.get('arch')} != {expected_arch}")
        if int(meta.get("n_folds", -1)) != n_folds:
            raise ValueError(f"models.npz の n_folds 不一致: {meta.get('n_folds')} != {n_folds}")
        for f in range(n_folds):
            prefix = f"fold{f}__"
            fold_keys = [k for k in keys if k.startswith(prefix)]
            if not fold_keys:
                raise ValueError(f"models.npz に fold {f} の重みが存在しません")
            for k in fold_keys:
                arr = data[k]
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"models.npz の重み {k} に NaN/Inf が含まれています")
    return {path.name: file_sha256(path)}


def _validate_csv_chunk_bytes(chunk_bytes: bytes, *, start_row: int) -> int:
    """1 チャンク分の CSV バイト列に対し、全行 3 列・連番 ID・数値有限・[0,1] 範囲を厳密検証する。"""
    if not chunk_bytes:
        return 0
    # 空行や列数不正 (2 カンマ以外) を明示検出してから Polars で全行ベクトル検証する
    lines = chunk_bytes.splitlines()
    for offset, raw_line in enumerate(lines):
        if not raw_line or raw_line.count(b",") != 2:
            raise ValueError(f"列数不正または空行 (row={start_row + offset}): {raw_line[:64]!r}")

    try:
        df = pl.read_csv(
            io.BytesIO(chunk_bytes),
            has_header=False,
            new_columns=list(SUBMISSION_COLUMNS),
            schema={
                "id": pl.Int64,
                "reactivity_DMS_MaP": pl.Float64,
                "reactivity_2A3_MaP": pl.Float64,
            },
            truncate_ragged_lines=False,
            ignore_errors=False,
        )
    except Exception as exc:
        raise ValueError(
            f"提出 CSV チャンクの数値パースに失敗しました (start_row={start_row}): {exc}"
        ) from exc

    n = df.height
    if n != len(lines):
        raise ValueError(f"パース行数が入力行数と不一致です: parsed={n}, lines={len(lines)}")
    if df.null_count().to_numpy().sum() > 0:
        raise ValueError(f"提出 CSV に欠損値 (null) が含まれています (start_row={start_row})")

    ids = df["id"].to_numpy()
    expected_ids = np.arange(start_row, start_row + n, dtype=np.int64)
    if not np.array_equal(ids, expected_ids):
        bad_pos = int(np.flatnonzero(ids != expected_ids)[0])
        raise ValueError(
            f"id 連番不一致: row={start_row + bad_pos}, got={ids[bad_pos]}, expected={expected_ids[bad_pos]}"
        )

    for col in ("reactivity_DMS_MaP", "reactivity_2A3_MaP"):
        vals = df[col].to_numpy()
        if not np.all(np.isfinite(vals)):
            raise ValueError(
                f"非有限値 (NaN/Inf) が含まれています: col={col}, start_row={start_row}"
            )
        if float(vals.min()) < 0.0 or float(vals.max()) > 1.0:
            raise ValueError(
                f"[0, 1] 範囲外の予測値があります: col={col}, range=[{vals.min()}, {vals.max()}]"
            )
    return n


def validate_submission_zip(path: Path, settings: Mapping[str, object]) -> Mapping[str, str]:
    """submission.csv.zip の全行・全列についてヘッダ・行数・id 連番・有限性・[0, 1] 範囲を検証する。"""
    expected_rows = int(str(settings["n_test_positions"]))
    expected_header = (",".join(SUBMISSION_COLUMNS)).encode("ascii")
    if not zipfile.is_zipfile(path):
        raise ValueError(f"有効な ZIP ファイルではありません: {path}")

    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        if names != [SUBMISSION_CSV]:
            raise ValueError(f"ZIP エントリが期待と異なります: {names} != [{SUBMISSION_CSV}]")
        with zf.open(SUBMISSION_CSV, "r") as raw:
            header = raw.readline().strip()
            if header != expected_header:
                raise ValueError(f"ヘッダ不一致: {header!r} != {expected_header!r}")

            row_count = 0
            chunk_lines: list[bytes] = []
            for line in raw:
                chunk_lines.append(line)
                if len(chunk_lines) >= _SUBMISSION_VERIFY_CHUNK_LINES:
                    row_count += _validate_csv_chunk_bytes(
                        b"".join(chunk_lines), start_row=row_count
                    )
                    chunk_lines.clear()
            if chunk_lines:
                row_count += _validate_csv_chunk_bytes(b"".join(chunk_lines), start_row=row_count)
                chunk_lines.clear()

    if row_count != expected_rows:
        raise ValueError(f"提出行数が不一致です: got={row_count}, expected={expected_rows}")
    return {path.name: file_sha256(path)}


def _artifact_validator_source(
    *,
    root: Path,
    repo: Path,
    settings: Mapping[str, object],
) -> SourceSpec:
    rel_prefix = root.relative_to(repo).as_posix()
    files = tuple(
        sorted(
            [
                f"{rel_prefix}/src/artifacts.py",
                f"{rel_prefix}/src/inputs.py",
                *kumite_source_files(repo),
            ]
        )
    )
    return SourceSpec(
        repo,
        files,
        dict(settings),
        import_roots=("src", f"{rel_prefix}/src"),
    )


def validate_fold_train_evidence_npz(
    path: Path, settings: Mapping[str, object]
) -> Mapping[str, str]:
    """fold_train_evidence.npz の全 fold キー・int32 dtype・メタデータ整合を検証する。"""
    n_folds = int(str(settings["n_folds"]))
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        if "meta_json" not in keys:
            raise ValueError("fold_train_evidence.npz に meta_json がありません")
        meta = json.loads(str(data["meta_json"].item()))
        if not isinstance(meta, list) or len(meta) != n_folds:
            raise ValueError(f"fold_train_evidence.npz の fold 数不一致: expected={n_folds}")
        for f in range(n_folds):
            for suffix in ("inner_train_indices", "inner_val_indices", "active_fit_indices"):
                k = f"fold{f}__{suffix}"
                if k not in keys:
                    raise ValueError(f"fold_train_evidence.npz に {k} がありません")
                arr = data[k]
                if arr.ndim != 1 or arr.dtype != np.int32 or arr.size == 0:
                    raise ValueError(f"{k} の形状/dtype 不正: {arr.shape}, {arr.dtype}")
    return {path.name: file_sha256(path)}


def cv_artifact_contract(
    *,
    n_eval_sequences: int,
    max_train_len: int,
    n_probe_positions: int,
    n_folds: int,
    arch: str,
    root: Path = ROOT,
    repo: Path = REPO,
) -> ArtifactContract:
    """CV run が公開する全成果物のスキーマ・役割契約を構築する。"""
    model_validator = ValidatorContract(
        validator_id="ribonanza_model_bundle_v2",
        validate=validate_model_bundle,
        source=_artifact_validator_source(
            root=root,
            repo=repo,
            settings={"kind": "ribonanza_model_bundle_v2", "arch": arch, "n_folds": n_folds},
        ),
        settings={"n_folds": n_folds, "arch": arch},
    )
    evidence_validator = ValidatorContract(
        validator_id="ribonanza_fold_train_evidence_v1",
        validate=validate_fold_train_evidence_npz,
        source=_artifact_validator_source(
            root=root,
            repo=repo,
            settings={"kind": "ribonanza_fold_train_evidence_v1", "n_folds": n_folds},
        ),
        settings={"n_folds": n_folds},
    )
    return ArtifactContract(
        rules={
            OOF_EVAL: ArraySchema(
                shape=(n_eval_sequences, max_train_len, 2),
                dtype="float32",
                finite="all",
                min_value=0.0,
                max_value=1.0,
            ),
            PROBE_PREDS: ArraySchema(
                shape=(n_probe_positions, 2),
                dtype="float32",
                finite="all",
                min_value=0.0,
                max_value=1.0,
            ),
            MODELS_BUNDLE: model_validator,
            FOLD_TRAIN_EVIDENCE: evidence_validator,
            SUMMARY_JSON: JsonSchema(
                required_keys=(
                    "fold_scores",
                    "oof_score",
                    "dms_mae",
                    "two_a3_mae",
                    "by_length",
                    "n_eval_sequences",
                    "n_eval_positions",
                    "training_budget",
                ),
                root_type="object",
            ),
        },
        allow_extra=False,
        roles={
            OOF_EVAL: "oof",
            MODELS_BUNDLE: "model",
        },
    )


def export_artifact_contract(
    *,
    n_test_positions: int,
    n_folds: int,
    arch: str,
    root: Path = ROOT,
    repo: Path = REPO,
) -> ArtifactContract:
    """export が公開する提出 ZIP・モデル束・サマリーの成果物契約を構築する。"""
    sub_validator = ValidatorContract(
        validator_id="ribonanza_submission_zip_v2",
        validate=validate_submission_zip,
        source=_artifact_validator_source(
            root=root,
            repo=repo,
            settings={"kind": "ribonanza_submission_zip_v2", "n_test_positions": n_test_positions},
        ),
        settings={"n_test_positions": n_test_positions},
    )
    model_validator = ValidatorContract(
        validator_id="ribonanza_model_bundle_v2",
        validate=validate_model_bundle,
        source=_artifact_validator_source(
            root=root,
            repo=repo,
            settings={"kind": "ribonanza_model_bundle_v2", "arch": arch, "n_folds": n_folds},
        ),
        settings={"n_folds": n_folds, "arch": arch},
    )
    return ArtifactContract(
        rules={
            SUBMISSION_ZIP: sub_validator,
            MODELS_BUNDLE: model_validator,
            EXPORT_SUMMARY: JsonSchema(
                required_keys=(
                    "winner_id",
                    "arch",
                    "n_folds",
                    "n_test_sequences",
                    "n_test_positions",
                    "probe_max_abs_diff",
                    "submission_sha256",
                    "raw_stream_sha256",
                    "n_raw_chunks",
                ),
                root_type="object",
            ),
        },
        allow_extra=False,
        roles={
            SUBMISSION_ZIP: "submission",
            MODELS_BUNDLE: "model",
        },
    )
