"""方式A: Kaggle Notebook で #066 の CT を縮小し、決定論的 tar シャードを作る。

460.34 GB / 1,500,872 ファイルの生データはローカルに置かない。Kaggle 側で
4,711 系列 × 48 スライス × 256×256 の JPEG に落とし、非公開 Dataset 経由で取り込む。

**並び順は `train_dicom_tags.parquet` から決める。** DICOM ヘッダを 150 万件読むと
4.8 時間かかるが、parquet なら 45.7 MiB・7 秒で全スライスの `ImagePositionPatient` が取れる
（`shion5/kumite-rsna-abdomen-066-tags-probe` で実測）。`test_dicom_tags.parquet` も
配布されているので、**学習と推論で同じ経路**を使える。

実測で確かめた前提（推測で組まない）:

- `SeriesInstanceUID` の末尾セグメント = `series_id`。4,711 件が `train_series_meta.csv` と完全一致
- `InstanceNumber` = DICOM ファイル名の番号。`SOPInstanceUID` の末尾も同じ
- Transfer Syntax は RLE Lossless のみ。pydicom 標準で読めるので追加 wheel が要らない
- `ImagePositionPatient` は parquet 上では文字列（`'[-240.55273, -378.05273, -1366.9]'`）
- ファイル番号順では向きが揃わない（6 本中 1 本が逆順）ので Z で並べる

実行（リポジトリの根で）:
`uv run python competitions/066-rsna-2023-abdominal-trauma-detection/src/preprocess_kernel.py --batch 0`
"""

import argparse
import json
from pathlib import Path

from ct_prep import CT_PREP_SPEC_VERSION, CtPrepSpec

from kumite.kaggle_notebook import NotebookSpec, validate_notebook, write_notebook

COMPETITION_SLUG = "rsna-2023-abdominal-trauma-detection"
OWNER = "shion5"
KERNEL_PREFIX = "kumite-rsna-abdomen-066-prep"
NOTEBOOK_ROOT = Path(__file__).resolve().parents[1] / "notebooks"

DEFAULT_SPEC = CtPrepSpec()
DEFAULT_NUM_SHARDS = 16
# 1 バッチあたりの系列数。実測（画素 48 枚で 0.6〜0.7 秒 / 系列）から 1 バッチ約 30 分。
DEFAULT_BATCH_SIZE = 1600

# 共通基盤を Notebook で import するための wheel。
# #064・#065 が使う v2 は `requires-python = ">=3.12,<3.13"` でビルドされており、
# **Kaggle の Python が 3.13.18 に上がったため pip が拒否する**（2026-12-24 に実測）。
# v3 として上限を <3.14 に広げたものを上げ直した。v2 は残っているので #064・#065 の証跡は動かない。
WHEEL_DATASET = "shion5/kumite-wheel"
PINNED_KUMITE_WHEEL = {
    "filename": "kumite-0.1.0-py3-none-any.whl",
    "sha256": "652069b6f57978a4615ba823a6bdfcdc722d40702e2915af19333705ba9ae7db",
    "dataset": WHEEL_DATASET,
    "revision": "v3",
}


def build_source(*, batch: int, batch_size: int, num_shards: int, spec: CtPrepSpec) -> str:
    """前処理 Notebook のコードを組み立てる。"""
    spec_json = json.dumps(spec.to_dict(), ensure_ascii=False, sort_keys=True)
    wheel_json = json.dumps(PINNED_KUMITE_WHEEL, ensure_ascii=False, sort_keys=True)
    return f'''"""#066 CT 縮小（バッチ {batch}）。並び順は train_dicom_tags.parquet から決める。"""

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from PIL import Image

START = time.time()


def mark(label):
    print(f"{{time.time() - START:7.1f}}s  {{label}}", flush=True)


BATCH = {batch}
BATCH_SIZE = {batch_size}
NUM_SHARDS = {num_shards}
SPEC = json.loads(r"""{spec_json}""")
WHEEL = json.loads(r"""{wheel_json}""")
SPEC_VERSION = {CT_PREP_SPEC_VERSION}

slug = "{COMPETITION_SLUG}"
candidates = [Path("/kaggle/input/competitions") / slug, Path("/kaggle/input") / slug]
root = next((p for p in candidates if (p / "train_series_meta.csv").is_file()), None)
if root is None:
    listing = sorted(p.name for p in Path("/kaggle/input").iterdir())
    raise FileNotFoundError(f"Competition input not found. /kaggle/input has: {{listing}}")
mark(f"input root {{root}}")

# 共通基盤 wheel を固定ハッシュで導入する（取得元固定の記録を残すため）。
# コンペ入力と同じく、dataset も /kaggle/input 直下か datasets/ 配下のどちらかに来る。
wheel_roots = [
    Path("/kaggle/input") / WHEEL["dataset"].split("/")[-1],
    Path("/kaggle/input/datasets") / WHEEL["dataset"],
]
wheel_path = next((r / WHEEL["filename"] for r in wheel_roots if (r / WHEEL["filename"]).is_file()), None)
if wheel_path is None:
    listing = sorted(p.name for p in Path("/kaggle/input").iterdir())
    raise FileNotFoundError(
        f"wheel が見つかりません。探した場所: {{[str(r) for r in wheel_roots]}}; "
        f"/kaggle/input has: {{listing}}"
    )
digest = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
if digest != WHEEL["sha256"]:
    raise ValueError(f"wheel の SHA-256 が一致しません: {{digest}} != {{WHEEL['sha256']}}")
# インターネット無効なので --no-index が要る（これが無いとインデックス参照で失敗する）。
result = subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--quiet",
        "--no-index",
        "--no-deps",
        str(wheel_path),
    ],
    check=False,
    capture_output=True,
    text=True,
)
if result.returncode != 0:
    raise RuntimeError(
        f"wheel の導入に失敗しました: stdout={{result.stdout!r}} stderr={{result.stderr!r}}"
    )
mark(f"kumite wheel installed from {{wheel_path}}")

from kumite.ct_volume import apply_ct_window_to_u8, encode_gray_jpeg, sample_slice_indices
from kumite.image_prep import ImagePrepSpec
from kumite.kaggle_assets import ShardRecord, shard_index, write_deterministic_tar, write_shard_manifest

image_spec = ImagePrepSpec(**SPEC["image"])

# --- 並び順を parquet から決める ---------------------------------------------
tags = pd.read_parquet(
    root / "train_dicom_tags.parquet",
    columns=[
        "PatientID",
        "SeriesInstanceUID",
        "InstanceNumber",
        "ImagePositionPatient",
        "RescaleSlope",
        "RescaleIntercept",
        "PhotometricInterpretation",
    ],
)
mark(f"tags {{len(tags)}} rows")

tags["series_id"] = tags["SeriesInstanceUID"].str.rsplit(".", n=1).str[-1].astype("int64")
tags["patient_id"] = tags["PatientID"].astype("int64")
# parquet 上では文字列なので、ここで Z を取り出す。非有限・欠損は後で拒否する。
tags["z"] = (
    tags["ImagePositionPatient"].str.strip("[]").str.split(",").str[2].astype("float64")
)
if not np.isfinite(tags["z"].to_numpy()).all():
    raise ValueError("ImagePositionPatient[2] に非有限値があります")

meta = pd.read_csv(root / "train_series_meta.csv")
pairs = set(zip(meta["patient_id"].astype("int64"), meta["series_id"].astype("int64")))
tag_pairs = set(zip(tags["patient_id"], tags["series_id"]))
if pairs != tag_pairs:
    raise ValueError(
        f"parquet と train_series_meta.csv の系列が一致しません: "
        f"meta_only={{len(pairs - tag_pairs)}} tags_only={{len(tag_pairs - pairs)}}"
    )
mark(f"series pairs match: {{len(pairs)}}")

# 系列 ID の昇順で並べてからバッチを切る（決定論的に分割するため）。
ordered = sorted(pairs, key=lambda pair: (pair[0], pair[1]))
batch_pairs = ordered[BATCH * BATCH_SIZE : (BATCH + 1) * BATCH_SIZE]
mark(f"batch {{BATCH}}: {{len(batch_pairs)}} of {{len(ordered)}} series")
if not batch_pairs:
    raise ValueError(f"バッチ {{BATCH}} に系列がありません（全 {{len(ordered)}} 件）")

grouped = {{
    key: group for key, group in tags.groupby(["patient_id", "series_id"], sort=False)
}}

# --- 系列ごとに縮小 -----------------------------------------------------------
shard_entries = {{index: {{}} for index in range(NUM_SHARDS)}}
processed = 0

for patient_id, series_id in batch_pairs:
    group = grouped[(patient_id, series_id)]
    ordered_group = group.sort_values(["z", "InstanceNumber"], ascending=[False, True])
    instance_numbers = ordered_group["InstanceNumber"].astype("int64").tolist()
    z_values = ordered_group["z"].tolist()
    for i in range(len(z_values) - 1):
        if z_values[i] < z_values[i + 1]:
            raise ValueError(f"Z が頭側->尾側に並んでいません: {{patient_id}}/{{series_id}}")

    indices = sample_slice_indices(len(instance_numbers), SPEC["num_slices"])
    series_dir = root / "train_images" / str(patient_id) / str(series_id)

    member_names = []
    members = {{}}
    for position, index in enumerate(indices):
        number = instance_numbers[index]
        dataset = pydicom.dcmread(str(series_dir / f"{{number}}.dcm"))
        gray = apply_ct_window_to_u8(
            dataset.pixel_array,
            rescale_slope=float(ordered_group["RescaleSlope"].iloc[index]),
            rescale_intercept=float(ordered_group["RescaleIntercept"].iloc[index]),
            window_center=SPEC["window_center"],
            window_width=SPEC["window_width"],
            photometric_interpretation=str(
                ordered_group["PhotometricInterpretation"].iloc[index]
            ),
        )
        name = f"{{series_id}}/{{position:03d}}.jpg"
        members[name] = encode_gray_jpeg(gray, image_spec)
        member_names.append(name)

    series_meta = {{
        "spec_version": SPEC_VERSION,
        "patient_id": int(patient_id),
        "series_id": int(series_id),
        "total_slices": len(instance_numbers),
        "sampled_indices": indices,
        "sampled_instance_numbers": [int(instance_numbers[i]) for i in indices],
        "z_first": float(z_values[0]),
        "z_last": float(z_values[-1]),
        "duplicate_z": sum(1 for i in range(len(z_values) - 1) if z_values[i] == z_values[i + 1]),
        "order_source": "train_dicom_tags.parquet",
    }}
    members[f"{{series_id}}/meta.json"] = json.dumps(
        series_meta, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")

    shard = shard_index(str(series_id), NUM_SHARDS)
    shard_entries[shard].update(members)
    processed += 1
    if processed % 100 == 0:
        mark(f"processed {{processed}}/{{len(batch_pairs)}}")

mark(f"processed {{processed}} series")

# --- 決定論的 tar に書き出す ---------------------------------------------------
out_dir = Path("/kaggle/working")
records = {{}}
for shard, members in sorted(shard_entries.items()):
    if not members:
        continue
    name = f"shard_{{shard:03d}}_batch{{BATCH:02d}}.tar"
    path = out_dir / name
    digest = write_deterministic_tar(path, members)
    records[name] = ShardRecord(
        sha256=digest,
        size_bytes=path.stat().st_size,
        num_items=len(members),
    )
    mark(f"{{name}}: {{len(members)}} members, {{path.stat().st_size / 1024**2:.1f}} MiB")

manifest_path, manifest_sha = write_shard_manifest(
    out_dir,
    records,
    num_shards=NUM_SHARDS,
    kind="partial",
    metadata={{
        "competition": slug,
        "batch": BATCH,
        "batch_size": BATCH_SIZE,
        "spec": SPEC,
        "spec_version": SPEC_VERSION,
        "series_in_batch": [[int(p), int(s)] for p, s in batch_pairs],
        "order_source": "train_dicom_tags.parquet",
    }},
    file_name=f"manifest_batch{{BATCH:02d}}.json",
)
mark(f"manifest {{manifest_path.name}} sha256={{manifest_sha}}")
mark("done")
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-shards", type=int, default=DEFAULT_NUM_SHARDS)
    args = parser.parse_args()

    source = build_source(
        batch=args.batch,
        batch_size=args.batch_size,
        num_shards=args.num_shards,
        spec=DEFAULT_SPEC,
    )
    directory = NOTEBOOK_ROOT / f"prep-batch{args.batch:02d}"
    spec = NotebookSpec(
        kernel_id=f"{OWNER}/{KERNEL_PREFIX}-batch{args.batch:02d}",
        title=f"Kumite RSNA Abdomen 066 Prep Batch{args.batch:02d}",
        competition_sources=(COMPETITION_SLUG,),
        dataset_sources=(WHEEL_DATASET,),
        enable_gpu=False,
        enable_internet=False,
    )
    write_notebook(directory, source, spec)
    validate_notebook(directory, source, spec)
    print(f"written: {directory}")
    print(f"cache_id: {DEFAULT_SPEC.cache_id()}")


if __name__ == "__main__":
    main()
