"""#065 入力データ・PinnedAsset・DerivedAssetStore・SourceSpec の定義。"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from kumite.contracts import PinnedAsset
from kumite.paths import REPO_ROOT
from kumite.provenance import checked_bytes, file_sha256, files_sha256
from kumite.quality_gates import ExecutionContract, SelectionPlan, SourceSpec

COMPETITION_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = COMPETITION_DIR / "data"
OUTPUTS_DIR = COMPETITION_DIR / "outputs"

COMPETITION_SLUG = "rsna-2022-cervical-spine-fracture-detection"
DATA_VERSION = "kaggle_rsna_cspine_2022_v1"

# 2026-12-19 に Kaggle CLI から取得したメタデータ CSV の SHA-256
TRAIN_CSV_SHA256 = "fae0d25a9b9a1dcbf06a54555fde48648177df4504ebfde242554d471e10e555"
BBOX_CSV_SHA256 = "6620c76b8bfd5259a62aa5eac889307816884f95af285e9428286a49cf9d4a03"
TEST_CSV_SHA256 = "65fe3b0ecf9cb0b3fbb5e0ddc0393137e0313c15839dc8ddf89fd337a3cfb5a3"
SAMPLE_SUB_SHA256 = "dde31b76e691135fab9c8fd6f92c246bde311ae13f536f365cf7125b55d121c5"

TARGET_COLUMNS = ("patient_overall", "C1", "C2", "C3", "C4", "C5", "C6", "C7")
VERTEBRA_COLUMNS = ("C1", "C2", "C3", "C4", "C5", "C6", "C7")

# P2 で事前固定する選定計画（P4 までの候補・優先順・同点許容差）
DEFAULT_TIE_TOLERANCE = 0.005
P4_SELECTION_CANDIDATES = ("E00", "E01", "E02", "E03", "E04")
P6_SELECTION_CANDIDATES = ("P6A", "P6B")


@dataclass(frozen=True)
class LoadedTables:
    """ハッシュ照合済みバイト列から復元した CSV テーブル。"""

    train: pd.DataFrame
    bounding_boxes: pd.DataFrame
    test: pd.DataFrame
    sample_submission: pd.DataFrame
    data_hash: str
    pinned_assets: PinnedAsset


def load_verified_tables(
    data_dir: Path = DATA_DIR,
    *,
    expected_hashes: dict[str, str] | None = None,
) -> LoadedTables:
    """正本 CSV 4 ファイルを SHA-256 照合済みバイト列から読み込む。"""
    expected = expected_hashes or {
        "train.csv": TRAIN_CSV_SHA256,
        "train_bounding_boxes.csv": BBOX_CSV_SHA256,
        "test.csv": TEST_CSV_SHA256,
        "sample_submission.csv": SAMPLE_SUB_SHA256,
    }
    frames: dict[str, pd.DataFrame] = {}
    paths: list[Path] = []
    for name, sha in expected.items():
        path = data_dir / name
        raw = checked_bytes(path, sha)
        frames[name] = pd.read_csv(io.BytesIO(raw))
        paths.append(path)

    pinned = PinnedAsset(
        name="rsna_065_metadata_csv",
        source_url=f"https://www.kaggle.com/competitions/{COMPETITION_SLUG}",
        revision=DATA_VERSION,
        files=expected,
        hash_origin="local_observed",
    )

    train_df = frames["train.csv"].copy()
    bbox_df = frames["train_bounding_boxes.csv"].copy()
    test_df = frames["test.csv"].copy()
    sub_df = frames["sample_submission.csv"].copy()

    expected_train_cols = ["StudyInstanceUID", *TARGET_COLUMNS]
    if list(train_df.columns) != expected_train_cols:
        raise ValueError(f"train.csv の列が不正です: {list(train_df.columns)}")
    if train_df["StudyInstanceUID"].duplicated().any():
        raise ValueError("train.csv に重複した StudyInstanceUID が存在します")
    for col in TARGET_COLUMNS:
        vals = set(train_df[col].dropna().unique().tolist())
        if not vals.issubset({0, 1}) or train_df[col].isna().any():
            raise ValueError(f"train.csv の {col} に 0/1 以外の値または欠損があります")
    c_max = train_df[list(VERTEBRA_COLUMNS)].max(axis=1)
    if (train_df["patient_overall"] != c_max).any():
        raise ValueError("patient_overall と max(C1..C7) が一致しない行があります")

    if list(test_df.columns) != ["row_id", "StudyInstanceUID", "prediction_type"]:
        raise ValueError(f"test.csv の列が不正です: {list(test_df.columns)}")
    if list(sub_df.columns) != ["row_id", "fractured"]:
        raise ValueError(f"sample_submission.csv の列が不正です: {list(sub_df.columns)}")

    return LoadedTables(
        train=train_df,
        bounding_boxes=bbox_df,
        test=test_df,
        sample_submission=sub_df,
        data_hash=files_sha256(paths),
        pinned_assets=pinned,
    )


def kumite_source_files(repo: Path = REPO_ROOT) -> tuple[str, ...]:
    """`SourceSpec` で共通基盤 (`src/kumite/*.py`) を追跡するための POSIX 相対パス一覧。"""
    kumite_dir = repo / "src" / "kumite"
    if not kumite_dir.is_dir():
        raise FileNotFoundError(f"共通基盤ディレクトリが見つかりません: {kumite_dir}")
    return tuple(sorted(p.relative_to(repo).as_posix() for p in kumite_dir.glob("*.py")))


def default_source_files() -> tuple[str, ...]:
    """`SourceSpec.files` に含めるリポジトリ相対 POSIX パス一覧。"""
    rel_comp = "competitions/065-rsna-2022-cervical-spine-fracture-detection"
    return (
        "uv.lock",
        f"{rel_comp}/quality-gates.toml",
        f"{rel_comp}/src/cache.py",
        f"{rel_comp}/src/ct_prep.py",
        f"{rel_comp}/src/folds.py",
        f"{rel_comp}/src/inputs.py",
        f"{rel_comp}/src/metric.py",
        *kumite_source_files(),
    )


def build_source_spec(
    *,
    extra_files: tuple[str, ...] = (),
    settings: dict[str, Any],
    execution: ExecutionContract | None = None,
) -> SourceSpec:
    """#065 用の `SourceSpec` を構築する。"""
    files = tuple(dict.fromkeys((*default_source_files(), *extra_files)))
    return SourceSpec(
        root=REPO_ROOT,
        files=files,
        settings=settings,
        import_roots=("src", "competitions/065-rsna-2022-cervical-spine-fracture-detection/src"),
        execution=execution,
    )


def build_p4_selection_plan(configuration: dict[str, Any]) -> SelectionPlan:
    """P4 比較実験の事前固定 `SelectionPlan` を返す（pooled OOF に固定）。"""
    return SelectionPlan(
        candidates=P4_SELECTION_CANDIDATES,
        tolerance=DEFAULT_TIE_TOLERANCE,
        score_basis="pooled",
        configuration=configuration,
    )


def build_p6_selection_plan(configuration: dict[str, Any]) -> SelectionPlan:
    """P6 比較実験の事前固定 `SelectionPlan` を返す。"""
    return SelectionPlan(
        candidates=P6_SELECTION_CANDIDATES,
        tolerance=DEFAULT_TIE_TOLERANCE,
        score_basis="pooled",
        configuration=configuration,
    )


def file_digest_or_none(path: Path) -> str | None:
    return file_sha256(path) if path.is_file() else None


def validate_submission_alignment(
    test_df: pd.DataFrame, sample_sub_df: pd.DataFrame
) -> dict[str, int]:
    """`test.csv` と `sample_submission.csv` の `row_id`・重複・対応関係を厳密検査する。"""
    if list(test_df.columns) != ["row_id", "StudyInstanceUID", "prediction_type"]:
        raise ValueError(f"test.csv の列が不正です: {list(test_df.columns)}")
    if list(sample_sub_df.columns) != ["row_id", "fractured"]:
        raise ValueError(f"sample_submission.csv の列が不正です: {list(sample_sub_df.columns)}")
    if test_df.isna().any().any():
        raise ValueError("test.csv に欠損値が含まれます")
    if sample_sub_df["row_id"].isna().any():
        raise ValueError("sample_submission.csv の row_id に欠損値が含まれます")

    test_ids = test_df["row_id"].astype(str).tolist()
    sub_ids = sample_sub_df["row_id"].astype(str).tolist()
    if len(test_ids) != len(set(test_ids)):
        raise ValueError("test.csv に重複した row_id が存在します")
    if len(sub_ids) != len(set(sub_ids)):
        raise ValueError("sample_submission.csv に重複した row_id が存在します")
    if test_ids != sub_ids:
        raise ValueError("test.csv と sample_submission.csv の row_id 順序または集合が一致しません")

    valid_types = set(TARGET_COLUMNS)
    for row_id, sid, ptype in zip(
        test_ids,
        test_df["StudyInstanceUID"].astype(str).tolist(),
        test_df["prediction_type"].astype(str).tolist(),
        strict=True,
    ):
        if ptype not in valid_types:
            raise ValueError(f"未知の prediction_type です: {ptype!r} (row_id={row_id!r})")
        expected_row_id = f"{sid}_{ptype}"
        if row_id != expected_row_id:
            raise ValueError(
                f"row_id と StudyInstanceUID/prediction_type の対応が不一致です: "
                f"{row_id!r} != {expected_row_id!r}"
            )
    return {
        "n_rows": len(test_ids),
        "n_studies": int(test_df["StudyInstanceUID"].astype(str).nunique()),
    }


def format_submission_rows(
    test_df: pd.DataFrame,
    study_ids: list[str],
    probs: Any,
) -> pd.DataFrame:
    """症例別予測確率 `(N_studies, 8)` を `test.csv` の `row_id` 順へ割り当てる共通関数。"""
    import numpy as np

    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != (len(study_ids), len(TARGET_COLUMNS)):
        raise ValueError(
            f"予測確率の形状が不正です: {arr.shape} != ({len(study_ids)}, {len(TARGET_COLUMNS)})"
        )
    if not np.isfinite(arr).all() or float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
        raise ValueError("提出用予測確率に非有限値または [0, 1] 範囲外の値があります")
    if len(study_ids) != len(set(study_ids)):
        raise ValueError("study_ids に重複があります")

    study_to_idx = {sid: i for i, sid in enumerate(study_ids)}
    col_to_idx = {col: j for j, col in enumerate(TARGET_COLUMNS)}

    out_rows: list[tuple[str, float]] = []
    for row_id, sid, ptype in zip(
        test_df["row_id"].astype(str).tolist(),
        test_df["StudyInstanceUID"].astype(str).tolist(),
        test_df["prediction_type"].astype(str).tolist(),
        strict=True,
    ):
        if sid not in study_to_idx:
            raise KeyError(f"予測結果に StudyInstanceUID が存在しません: {sid!r}")
        if ptype not in col_to_idx:
            raise ValueError(f"未知の prediction_type です: {ptype!r}")
        expected_row_id = f"{sid}_{ptype}"
        if row_id != expected_row_id:
            raise ValueError(f"row_id 不一致: {row_id!r} != {expected_row_id!r}")
        out_rows.append((row_id, float(arr[study_to_idx[sid], col_to_idx[ptype]])))

    return pd.DataFrame(out_rows, columns=["row_id", "fractured"])
