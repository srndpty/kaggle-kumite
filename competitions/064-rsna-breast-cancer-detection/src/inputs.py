"""#064 入力データ・PinnedAsset・DerivedAssetStore・SourceSpec の定義。"""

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
SHARDS_512_DIR = OUTPUTS_DIR / "shards_512"

COMPETITION_SLUG = "rsna-breast-cancer-detection"
DATA_VERSION = "kaggle_rsna_breast_2022_v1"

# 2026-12-18 に Kaggle CLI から取得し展開した CSV の SHA-256
TRAIN_CSV_SHA256 = "35408731b67b87272f85874ee3c4c9d5cea7a2c4fbcaeac3fbe415ba1a5817c1"
TEST_CSV_SHA256 = "647704e90aadc42866972292f0fbf8f4c2993f9ec3cef5e781480a804ecb3aea"
SAMPLE_SUB_SHA256 = "37e6e0b892e8d7a105914fd3ff34fb825edf2ae078831c16bfe4f8c94d7c27aa"

TRAIN_ONLY_COLUMNS = frozenset(
    {"cancer", "biopsy", "invasive", "BIRADS", "density", "difficult_negative_case"}
)
INFERENCE_METADATA_COLUMNS = (
    "site_id",
    "patient_id",
    "image_id",
    "laterality",
    "view",
    "age",
    "implant",
    "machine_id",
    "prediction_id",
)

# P2 で事前固定する選定計画（P4 までの候補・優先順・同点許容差）
DEFAULT_TIE_TOLERANCE = 0.002
P4_SELECTION_CANDIDATES = ("E00", "E01", "E02", "E03", "E04")
# P6 新規実行用の 2 候補計画
P6_SELECTION_CANDIDATES = ("P6A", "P6B")
# 既公開 P6A / P6B 封印時に使われた 7 候補計画（既存証跡の読み取り専用監査のみに使用）
P6_LEGACY_SEALED_CANDIDATES = ("E00", "E01", "E02", "E03", "E04", "P6A", "P6B")


@dataclass(frozen=True)
class LoadedTables:
    """ハッシュ照合済みバイト列から復元した CSV テーブル。"""

    train: pd.DataFrame
    test: pd.DataFrame
    sample_submission: pd.DataFrame
    data_hash: str
    pinned_assets: PinnedAsset


def load_verified_tables(
    data_dir: Path = DATA_DIR,
    *,
    expected_hashes: dict[str, str] | None = None,
) -> LoadedTables:
    """`train.csv` / `test.csv` / `sample_submission.csv` を SHA-256 照合済みバイト列から読む。"""
    expected = expected_hashes or {
        "train.csv": TRAIN_CSV_SHA256,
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
        name="rsna_064_metadata_csv",
        source_url=f"https://www.kaggle.com/competitions/{COMPETITION_SLUG}",
        revision=DATA_VERSION,
        files=expected,
        hash_origin="local_observed",
    )

    train_df = frames["train.csv"].copy()
    test_df = frames["test.csv"].copy()
    sub_df = frames["sample_submission.csv"].copy()

    # prediction_id 列を生成し、一貫性を検査
    train_df["prediction_id"] = (
        train_df["patient_id"].astype(str) + "_" + train_df["laterality"].astype(str)
    )
    inconsistent = train_df.groupby("prediction_id")["cancer"].nunique()
    if (inconsistent > 1).any():
        raise ValueError("同一 prediction_id 内に異なる cancer ラベルが存在します")

    if list(sub_df.columns) != ["prediction_id", "cancer"]:
        raise ValueError(f"sample_submission.csv の列が不正です: {list(sub_df.columns)}")
    if set(test_df.columns) != set(INFERENCE_METADATA_COLUMNS):
        raise ValueError(f"test.csv の列が不正です: {list(test_df.columns)}")

    return LoadedTables(
        train=train_df,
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
    rel_comp = "competitions/064-rsna-breast-cancer-detection"
    return (
        "uv.lock",
        f"{rel_comp}/quality-gates.toml",
        f"{rel_comp}/src/cache.py",
        f"{rel_comp}/src/dicom_prep.py",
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
    """#064 用の `SourceSpec` を構築する。"""
    files = tuple(dict.fromkeys((*default_source_files(), *extra_files)))
    return SourceSpec(
        root=REPO_ROOT,
        files=files,
        settings=settings,
        import_roots=("src", "competitions/064-rsna-breast-cancer-detection/src"),
        execution=execution,
    )


def build_p4_selection_plan(configuration: dict[str, Any]) -> SelectionPlan:
    """P4 比較実験の事前固定 `SelectionPlan` を返す（非線形 pF1 のため pooled OOF に固定）。"""
    return SelectionPlan(
        candidates=P4_SELECTION_CANDIDATES,
        tolerance=DEFAULT_TIE_TOLERANCE,
        score_basis="pooled",
        configuration=configuration,
    )


def build_p6_selection_plan(configuration: dict[str, Any]) -> SelectionPlan:
    """P6 新規実行用の事前固定 `SelectionPlan`（2 候補）を返す。"""
    return SelectionPlan(
        candidates=P6_SELECTION_CANDIDATES,
        tolerance=DEFAULT_TIE_TOLERANCE,
        score_basis="pooled",
        configuration=configuration,
    )


def build_p6_legacy_sealed_selection_plan(configuration: dict[str, Any]) -> SelectionPlan:
    """既公開 P6A / P6B の `cv_evidence.json` が封印している 7 候補計画を返す（監査専用）。"""
    return SelectionPlan(
        candidates=P6_LEGACY_SEALED_CANDIDATES,
        tolerance=DEFAULT_TIE_TOLERANCE,
        score_basis="pooled",
        configuration=configuration,
    )


def file_digest_or_none(path: Path) -> str | None:
    return file_sha256(path) if path.is_file() else None
