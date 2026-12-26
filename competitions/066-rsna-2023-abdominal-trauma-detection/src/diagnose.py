"""提出 Notebook が隠しテストで踏みうる異常系を、train 側で洗い出す Notebook を作る。

**なぜ要るのか。** 提出 60440990 は `Notebook Threw Exception` で落ちた。
公開テストは 3 患者・各 1 系列・各 1 スライスしかないので、そこを通ったことは
隠しテスト（約 1,100 患者）で通ることを何も保証しない。

推論経路が置いている前提を列挙し、train の全 4,711 系列で破れるものがあるか数える。
**推測で防御を足す前に、実際に何が起きるかを測る。**

検査する前提:

1. `SeriesInstanceUID` の末尾セグメントが整数に変換できる
2. `ImagePositionPatient` が `[x, y, z]` 形式で、3 要素目が有限の float
3. `series_id` が患者をまたいで衝突しない
4. 系列のスライス数が 48 以上（`sample_slice_indices` の前提）
5. `<patient_id>/<series_id>/<InstanceNumber>.dcm` が実在する
6. `RescaleSlope` / `RescaleIntercept` が float に変換できる（空文字・MultiValue で落ちない）
7. `pixel_array` が追加ハンドラ無しで読める
8. `PhotometricInterpretation` が想定の値

5 は全系列、6〜8 はサンプルで見る（全 150 万ファイルを読むと時間が足りない）。
"""

from __future__ import annotations

import argparse

from data import COMPETITION_SLUG
from export import OWNER, WHEEL_DATASET, write_notebook
from inputs import COMPETITION_REL

from kumite.kaggle_notebook import NotebookSpec
from kumite.paths import REPO_ROOT

SAMPLE_SERIES = 300


def diagnose_source(*, split: str, sample_series: int) -> str:
    """診断 Notebook のソース。モデルも wheel の推論コアも要らない。"""
    return f"""
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

SPLIT = {split!r}
COMPETITION_SLUG = {COMPETITION_SLUG!r}
SAMPLE_SERIES = {sample_series}
NUM_SLICES = 48

T0 = time.time()


def log(message):
    print(f"{{time.time() - T0:7.1f}}s  {{message}}", flush=True)


def resolve_competition_root():
    candidates = [
        Path("/kaggle/input/competitions") / COMPETITION_SLUG,
        Path("/kaggle/input") / COMPETITION_SLUG,
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(f"コンペのデータが見つかりません: {{candidates}}")


root = resolve_competition_root()
log(f"competition root: {{root}}")

findings = {{}}

# --- 1. タグ表を読む ---------------------------------------------------------
columns = ["SeriesInstanceUID", "ImagePositionPatient", "InstanceNumber", "PatientID"]
tags = pd.read_parquet(root / f"{{SPLIT}}_dicom_tags.parquet", columns=columns)
log(f"{{SPLIT}}_dicom_tags.parquet: {{len(tags)}} rows")
findings["rows"] = int(len(tags))

# --- 2. SeriesInstanceUID の末尾が整数か -------------------------------------
tail = tags["SeriesInstanceUID"].astype(str).str.rsplit(".", n=1).str[-1]
numeric = tail.str.fullmatch(r"\\d+")
bad_uid = int((~numeric.fillna(False)).sum())
findings["uid_tail_not_integer"] = bad_uid
if bad_uid:
    findings["uid_tail_examples"] = tail[~numeric.fillna(False)].head(5).tolist()
log(f"UID 末尾が整数でない行: {{bad_uid}}")

# --- 3. ImagePositionPatient のパース ----------------------------------------
ipp = tags["ImagePositionPatient"]
findings["ipp_null"] = int(ipp.isna().sum())
parts = ipp.astype(str).str.strip("[]").str.split(",")
findings["ipp_wrong_arity"] = int((parts.str.len() != 3).sum())
third = parts.str[2]
z = pd.to_numeric(third, errors="coerce")
findings["ipp_z_not_numeric"] = int(z.isna().sum() - ipp.isna().sum())
findings["ipp_z_not_finite"] = int((~np.isfinite(z.fillna(np.nan).to_numpy(dtype="float64"))).sum())
log(
    f"ImagePositionPatient: 欠損 {{findings['ipp_null']}} / "
    f"要素数不正 {{findings['ipp_wrong_arity']}} / "
    f"Z が数値でない {{findings['ipp_z_not_numeric']}} / 非有限 {{findings['ipp_z_not_finite']}}"
)
if findings["ipp_wrong_arity"]:
    findings["ipp_arity_examples"] = ipp[parts.str.len() != 3].head(5).tolist()

# --- 4. series_id の患者間衝突 ------------------------------------------------
work = tags.loc[numeric.fillna(False)].copy()
work["series_id"] = tail[numeric.fillna(False)].astype("int64")
pairs = work[["PatientID", "series_id"]].drop_duplicates()
per_series = pairs.groupby("series_id")["PatientID"].nunique()
collisions = per_series[per_series > 1]
findings["series_id_collisions"] = int(len(collisions))
findings["series_total"] = int(len(per_series))
findings["patients_total"] = int(pairs["PatientID"].nunique())
log(
    f"系列 {{findings['series_total']}} / 患者 {{findings['patients_total']}} / "
    f"series_id 衝突 {{findings['series_id_collisions']}}"
)
if len(collisions):
    findings["collision_examples"] = [int(s) for s in collisions.index[:5]]

# --- 5. 系列ごとのスライス数 --------------------------------------------------
counts = work.groupby("series_id").size()
findings["slices_min"] = int(counts.min())
findings["slices_max"] = int(counts.max())
findings["slices_median"] = float(counts.median())
findings["series_under_num_slices"] = int((counts < NUM_SLICES).sum())
log(
    f"スライス数: min {{findings['slices_min']}} / median {{findings['slices_median']}} / "
    f"max {{findings['slices_max']}} / {{NUM_SLICES}} 未満の系列 {{findings['series_under_num_slices']}}"
)

# --- 6. ディレクトリとファイルの実在 ------------------------------------------
images_root = root / f"{{SPLIT}}_images"
by_patient = defaultdict(list)
for patient_id, series_id in zip(pairs["PatientID"].astype("int64"), pairs["series_id"], strict=True):
    by_patient[int(patient_id)].append(int(series_id))

missing_dirs = []
listing_sizes = {{}}
for patient_id, series_ids in by_patient.items():
    for series_id in series_ids:
        directory = images_root / str(patient_id) / str(series_id)
        if not directory.is_dir():
            missing_dirs.append(f"{{patient_id}}/{{series_id}}")
        else:
            listing_sizes[(patient_id, series_id)] = len(os.listdir(directory))
findings["missing_series_dirs"] = len(missing_dirs)
findings["missing_series_dir_examples"] = missing_dirs[:5]
log(f"系列ディレクトリが無い: {{len(missing_dirs)}}")

# タグ表のスライス数とディレクトリ内のファイル数が食い違う系列
mismatch = []
for (patient_id, series_id), on_disk in listing_sizes.items():
    expected = int(counts.get(series_id, -1))
    if expected != on_disk:
        mismatch.append({{"patient": patient_id, "series": series_id, "tags": expected, "files": on_disk}})
findings["slice_count_mismatch"] = len(mismatch)
findings["slice_count_mismatch_examples"] = mismatch[:5]
log(f"タグ表とファイル数が食い違う系列: {{len(mismatch)}}")

# --- 7. InstanceNumber.dcm の実在（全系列の先頭・中央・末尾） -------------------
ordered = work.sort_values(["series_id", "InstanceNumber"])
missing_files = []
checked_files = 0
for series_id, block in ordered.groupby("series_id"):
    patient_id = int(block["PatientID"].iloc[0])
    numbers = block["InstanceNumber"].tolist()
    picks = {{numbers[0], numbers[len(numbers) // 2], numbers[-1]}}
    base = images_root / str(patient_id) / str(series_id)
    for number in picks:
        checked_files += 1
        if not (base / f"{{int(number)}}.dcm").is_file():
            missing_files.append(f"{{patient_id}}/{{series_id}}/{{int(number)}}.dcm")
findings["checked_files"] = checked_files
findings["missing_files"] = len(missing_files)
findings["missing_file_examples"] = missing_files[:10]
log(f"InstanceNumber.dcm が無い: {{len(missing_files)}} / {{checked_files}} 件中")

# --- 8. DICOM ヘッダと画素（サンプル） ----------------------------------------
rng = np.random.default_rng(42)
all_series = sorted(listing_sizes)
picked = [all_series[i] for i in rng.choice(len(all_series), size=min(SAMPLE_SERIES, len(all_series)), replace=False)]

transfer_syntaxes = Counter()
photometric = Counter()
bits = Counter()
slope_types = Counter()
header_errors = []
pixel_errors = []
for patient_id, series_id in picked:
    block = ordered.loc[ordered["series_id"] == series_id]
    number = int(block["InstanceNumber"].iloc[len(block) // 2])
    path = images_root / str(patient_id) / str(series_id) / f"{{number}}.dcm"
    try:
        dataset = pydicom.dcmread(str(path))
    except Exception as error:
        header_errors.append({{"path": str(path), "error": f"{{type(error).__name__}}: {{error}}"}})
        continue
    transfer_syntaxes[str(getattr(dataset.file_meta, "TransferSyntaxUID", "?"))] += 1
    photometric[str(getattr(dataset, "PhotometricInterpretation", "?"))] += 1
    bits[int(getattr(dataset, "BitsStored", -1))] += 1
    for attribute in ("RescaleSlope", "RescaleIntercept"):
        value = getattr(dataset, attribute, None)
        slope_types[f"{{attribute}}:{{type(value).__name__}}"] += 1
        try:
            float(value) if value is not None else 1.0
        except Exception as error:
            header_errors.append(
                {{"path": str(path), "error": f"{{attribute}} を float にできない: {{value!r}} ({{error}})"}}
            )
    try:
        array = dataset.pixel_array
        if not np.isfinite(np.asarray(array, dtype="float64")).all():
            pixel_errors.append({{"path": str(path), "error": "pixel_array に非有限値"}})
    except Exception as error:
        pixel_errors.append({{"path": str(path), "error": f"{{type(error).__name__}}: {{error}}"}})

findings["sampled_series"] = len(picked)
findings["transfer_syntaxes"] = dict(transfer_syntaxes)
findings["photometric"] = dict(photometric)
findings["bits_stored"] = {{str(k): v for k, v in bits.items()}}
findings["rescale_types"] = dict(slope_types)
findings["header_errors"] = len(header_errors)
findings["header_error_examples"] = header_errors[:10]
findings["pixel_errors"] = len(pixel_errors)
findings["pixel_error_examples"] = pixel_errors[:10]
log(f"サンプル {{len(picked)}} 系列: ヘッダ異常 {{len(header_errors)}} / 画素異常 {{len(pixel_errors)}}")
log(f"TransferSyntaxUID: {{dict(transfer_syntaxes)}}")
log(f"PhotometricInterpretation: {{dict(photometric)}}")
log(f"BitsStored: {{dict(bits)}}")

# --- 9. sample_submission との突き合わせ ---------------------------------------
sample_path = root / "sample_submission.csv"
if sample_path.is_file():
    sample = pd.read_csv(sample_path)
    sample_ids = set(int(p) for p in sample["patient_id"])
    tag_ids = set(int(p) for p in pairs["PatientID"])
    findings["sample_rows"] = int(len(sample))
    findings["in_sample_not_in_tags"] = sorted(sample_ids - tag_ids)[:20]
    findings["in_tags_not_in_sample"] = sorted(tag_ids - sample_ids)[:20]
    findings["sample_columns"] = list(sample.columns)
    log(
        f"sample_submission {{len(sample)}} 行 / "
        f"sample にあってタグ表に無い患者 {{len(sample_ids - tag_ids)}} / "
        f"タグ表にあって sample に無い患者 {{len(tag_ids - sample_ids)}}"
    )

Path("diagnosis.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
log("wrote diagnosis.json")
log("done")
"""


def notebook_spec(*, enable_gpu: bool = False) -> NotebookSpec:
    return NotebookSpec(
        kernel_id=f"{OWNER}/kumite-rsna-abdomen-066-diagnose",
        title="Kumite RSNA Abdomen 066 Diagnose",
        competition_sources=(COMPETITION_SLUG,),
        dataset_sources=(WHEEL_DATASET,),
        enable_gpu=enable_gpu,
        enable_internet=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train", choices=("train", "test"))
    parser.add_argument("--sample-series", type=int, default=SAMPLE_SERIES)
    args = parser.parse_args()

    source = diagnose_source(split=args.split, sample_series=args.sample_series)
    out_dir = REPO_ROOT / COMPETITION_REL / "notebooks" / "diagnose"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_notebook(out_dir, source, notebook_spec())
    print(f"notebook: {out_dir}")


if __name__ == "__main__":
    main()
