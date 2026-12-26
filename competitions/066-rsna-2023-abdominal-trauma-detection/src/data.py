"""#066 の公式配布物のうち、ローカルに置く小さなラベル・メタデータの読み込み。

生 CT（約 460GB・150 万ファイル）はローカルに置かない。
[大容量データコンペの進め方](../../../docs/large-data-strategy.md) の方式A に従い、
Kaggle Notebook で縮小した派生データだけを手元に持つ。
"""

from pathlib import Path

import pandas as pd

COMPETITION_SLUG = "rsna-2023-abdominal-trauma-detection"
COMPETITION_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = COMPETITION_DIR / "data"
OUTPUT_DIR = COMPETITION_DIR / "outputs"
ANALYSIS_DIR = COMPETITION_DIR / "analysis"

# 2024 年に差し替えられた版を使う。`deprecated_files/` の旧版は使わない。
TRAIN_LABELS = "train_2024.csv"
TRAIN_DEMOGRAPHICS = "train_demographics_2024.csv"
IMAGE_LEVEL_LABELS = "image_level_labels_2024.csv"
TRAIN_SERIES_META = "train_series_meta.csv"
TEST_SERIES_META = "test_series_meta.csv"
SAMPLE_SUBMISSION = "sample_submission.csv"
LOCAL_FILES = (
    TRAIN_LABELS,
    TRAIN_DEMOGRAPHICS,
    IMAGE_LEVEL_LABELS,
    TRAIN_SERIES_META,
    TEST_SERIES_META,
    SAMPLE_SUBMISSION,
)


def read_csv(name: str, data_dir: Path | None = None) -> pd.DataFrame:
    path = (data_dir or DATA_DIR) / name
    if not path.is_file():
        raise FileNotFoundError(f"公式ファイルがありません（dev download 66 で取得）: {path}")
    return pd.read_csv(path)


def load_labels(data_dir: Path | None = None) -> pd.DataFrame:
    return read_csv(TRAIN_LABELS, data_dir)


def load_series_meta(data_dir: Path | None = None) -> pd.DataFrame:
    return read_csv(TRAIN_SERIES_META, data_dir)


def load_image_level_labels(data_dir: Path | None = None) -> pd.DataFrame:
    return read_csv(IMAGE_LEVEL_LABELS, data_dir)


def load_demographics(data_dir: Path | None = None) -> pd.DataFrame:
    return read_csv(TRAIN_DEMOGRAPHICS, data_dir)


def load_sample_submission(data_dir: Path | None = None) -> pd.DataFrame:
    return read_csv(SAMPLE_SUBMISSION, data_dir)
