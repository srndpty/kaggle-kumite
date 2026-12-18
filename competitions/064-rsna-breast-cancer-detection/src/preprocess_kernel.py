"""方式A: Kaggle Notebook で #064 DICOM を縮小し決定論的 tar シャード（partial）を生成する。"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from collections.abc import Mapping
from pathlib import Path

from dicom_prep import (
    PREP_SPEC_VERSION,
    DicomPrepSpec,
    crop_breast_region,
    decode_dicom_to_u8,
    dicom_to_jpeg_bytes,
    normalize_mammogram_array,
)
from inputs import COMPETITION_SLUG, TRAIN_CSV_SHA256

from kumite.image_prep import ImagePrepSpec
from kumite.kaggle_notebook import NotebookSpec, validate_notebook, write_notebook

WHEEL_DATASET = "shion5/kumite-wheel"
WHEEL_DATASET_REVISION = "v2"
PINNED_KUMITE_WHEEL = {
    "filename": "kumite-0.1.0-py3-none-any.whl",
    "sha256": "2bf903ec836900a6dbf78f09ce4e976b86ec59d2a02d46f6518e8ad4a8d90727",
    "dataset": WHEEL_DATASET,
    "revision": WHEEL_DATASET_REVISION,
}

DICOM_WHEELS_KERNEL = "shion5/kumite-dicom-wheels-cp313"
DICOM_WHEELS_REVISION = "v1"
PINNED_DICOM_WHEELS: dict[str, str] = {
    "pylibjpeg-2.1.0-py3-none-any.whl": (
        "25df9496a69e64e98c887fddee12a1271e275b5f74ba804f9bf98a08bb80993e"
    ),
    "pylibjpeg_libjpeg-2.5.0-cp313-cp313-manylinux_2_31_x86_64.manylinux_2_34_x86_64.whl": (
        "0c0cd959c4a806acbb6623b0efc2c67f3236a35721d5f9123243aacce3ea0f90"
    ),
    "pylibjpeg_openjpeg-2.6.0-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl": (
        "3e8ee9e5bd3b62766ca98fc143cd340633e60bb14450162426f32688908ad9e8"
    ),
    "python_gdcm-3.2.6-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl": (
        "69c987d3f1b3a2a9936288f312f1ea2192e39fa6c0be28159b06a1906b8d56ed"
    ),
}

DEFAULT_SPEC = DicomPrepSpec()
DEFAULT_NUM_SHARDS = 16


def expected_remote_metadata(
    *,
    spec: DicomPrepSpec,
    prep_code_sha256: str,
    runtime_versions: Mapping[str, str],
    cache_id: str | None = None,
    kumite_wheel: Mapping[str, str] = PINNED_KUMITE_WHEEL,
    dicom_wheels: Mapping[str, str] = PINNED_DICOM_WHEELS,
) -> dict[str, object]:
    """`cache.py` の `verify_complete_shard_cache` と共有する期待リモートメタデータ。"""
    return {
        "cache_id": cache_id or spec.cache_id(),
        "competition": COMPETITION_SLUG,
        "train_csv_sha256": TRAIN_CSV_SHA256,
        "prep_code_sha256": prep_code_sha256,
        "spec": spec.to_dict(),
        "kumite_wheel": dict(kumite_wheel),
        "dicom_wheels": {
            "kernel": DICOM_WHEELS_KERNEL,
            "revision": DICOM_WHEELS_REVISION,
            "files": dict(sorted(dicom_wheels.items())),
        },
        "runtime_versions": dict(sorted(runtime_versions.items())),
    }


def _kernel_body(
    *,
    num_shards: int,
    shard_start: int,
    shard_end: int,
    spec: DicomPrepSpec,
    cache_id: str,
    prep_code_sha256: str,
    kumite_wheel: Mapping[str, str],
    dicom_wheels: Mapping[str, str],
) -> str:
    spec_json = json.dumps(spec.to_dict(), sort_keys=True)
    kumite_json = json.dumps(dict(kumite_wheel), sort_keys=True)
    dicom_json = json.dumps(dict(sorted(dicom_wheels.items())), sort_keys=True)
    return f"""from __future__ import annotations

import csv
import hashlib
import importlib
import io
import json
import math
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

EXPECTED_TRAIN_CSV_SHA256 = {TRAIN_CSV_SHA256!r}
EXPECTED_KUMITE_WHEEL = json.loads({kumite_json!r})
EXPECTED_DICOM_WHEELS = json.loads({dicom_json!r})


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _resolve_pinned_wheels(dirs: list[Path], expected: dict[str, str]) -> list[Path]:
    found_dir = next((d for d in dirs if d.is_dir() and list(d.glob("*.whl"))), None)
    if found_dir is None:
        raise FileNotFoundError(f"wheel ディレクトリが見つかりません: {{dirs}}")
    actual_files = {{p.name: p for p in sorted(found_dir.glob("*.whl"))}}
    if set(actual_files.keys()) != set(expected.keys()):
        raise ValueError(
            f"wheel 集合がピン留め契約と一致しません: "
            f"missing={{sorted(set(expected) - set(actual_files))}}, "
            f"extra={{sorted(set(actual_files) - set(expected))}}"
        )
    resolved: list[Path] = []
    for name in sorted(expected):
        path = actual_files[name]
        digest = _sha256(path)
        if digest != expected[name]:
            raise ValueError(
                f"wheel SHA-256 が一致しません: {{name}} ({{digest}} != {{expected[name]}})"
            )
        resolved.append(path)
    return resolved


wheel_paths = _resolve_pinned_wheels(
    [
        Path("/kaggle/input/{WHEEL_DATASET.split("/")[-1]}"),
        Path("/kaggle/input/datasets/{WHEEL_DATASET}"),
    ],
    {{EXPECTED_KUMITE_WHEEL["filename"]: EXPECTED_KUMITE_WHEEL["sha256"]}},
)
wheel_path = wheel_paths[0]
sys.path.insert(0, str(wheel_path))
print("verified kumite wheel:", wheel_path.name, EXPECTED_KUMITE_WHEEL["sha256"][:12])

dicom_wheels = _resolve_pinned_wheels(
    [
        Path("/kaggle/input/{DICOM_WHEELS_KERNEL.split("/")[-1]}"),
        Path("/kaggle/input/notebooks/{DICOM_WHEELS_KERNEL}"),
    ],
    EXPECTED_DICOM_WHEELS,
)
print("installing verified DICOM wheels:", [p.name for p in dicom_wheels])
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", *[str(p) for p in dicom_wheels]],
    check=True,
)

import numpy as np
from PIL import Image
from pydicom import dcmread
from pydicom.pixels.processing import apply_voi_lut

from kumite.image_prep import ImagePrepSpec, resize_image
from kumite.kaggle_assets import (
    ShardRecord,
    shard_index,
    verify_shard_manifest,
    write_deterministic_tar,
    write_shard_manifest,
)


def _collect_runtime_versions() -> dict[str, str]:
    versions: dict[str, str] = {{"python": platform.python_version()}}
    for pkg in ("numpy", "PIL", "pydicom", "pylibjpeg", "gdcm"):
        mod = importlib.import_module(pkg)
        versions[pkg] = str(getattr(mod, "__version__", "unknown"))
    return versions


PREP_SPEC_VERSION = {PREP_SPEC_VERSION!r}
{inspect.getsource(DicomPrepSpec)}
{inspect.getsource(normalize_mammogram_array)}
{inspect.getsource(crop_breast_region)}
{inspect.getsource(decode_dicom_to_u8)}
{inspect.getsource(dicom_to_jpeg_bytes)}

SPEC_DICT = json.loads({spec_json!r})
SPEC = DicomPrepSpec(
    image=ImagePrepSpec(**SPEC_DICT["image"]),
    use_voi_lut=SPEC_DICT["use_voi_lut"],
    crop_breast_roi=SPEC_DICT["crop_breast_roi"],
    roi_threshold_frac=SPEC_DICT["roi_threshold_frac"],
    roi_margin_frac=SPEC_DICT["roi_margin_frac"],
)
CACHE_ID = {cache_id!r}
NUM_SHARDS = {num_shards}
SHARD_START = {shard_start}
SHARD_END = {shard_end}
PREP_CODE_SHA256 = {prep_code_sha256!r}


def _convert_one(task: tuple[str, str, str]) -> tuple[str, bytes]:
    patient_id, image_id, dcm_str = task
    key = f"{{patient_id}}_{{image_id}}.jpg"
    return key, dicom_to_jpeg_bytes(Path(dcm_str), SPEC)


def main() -> None:
    t0 = time.time()
    runtime_versions = _collect_runtime_versions()
    print("runtime_versions:", runtime_versions)

    candidates = [
        Path("/kaggle/input/{COMPETITION_SLUG}"),
        Path("/kaggle/input/competitions/{COMPETITION_SLUG}"),
    ]
    data_dir = next((p for p in candidates if p.is_dir()), None)
    if data_dir is None:
        raise FileNotFoundError(f"データディレクトリが見つかりません: {{candidates}}")

    train_csv = data_dir / "train.csv"
    train_csv_sha = _sha256(train_csv)
    if train_csv_sha != EXPECTED_TRAIN_CSV_SHA256:
        raise ValueError(
            f"train.csv SHA-256 が一致しません: {{train_csv_sha}} != {{EXPECTED_TRAIN_CSV_SHA256}}"
        )

    buckets: dict[int, list[tuple[str, str, str]]] = {{s: [] for s in range(SHARD_START, SHARD_END)}}
    with train_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid = row["patient_id"]
            iid = row["image_id"]
            s = shard_index(f"{{pid}}_{{iid}}", NUM_SHARDS)
            if s in buckets:
                buckets[s].append((pid, iid, str(data_dir / "train_images" / pid / f"{{iid}}.dcm")))

    # P2-3 スモークテスト: 先頭で各 shard の先頭 DICOM を 2 回変換し、JPEG 形式・サイズ・決定論性を検証
    if SHARD_START == 0:
        sample_tasks = [t for s in sorted(buckets) for t in buckets[s][:3]]
        seen_tsuid: set[str] = set()
        for pid, iid, dcm_str in sample_tasks:
            ds_hdr = dcmread(dcm_str, stop_before_pixels=True)
            tsuid = str(ds_hdr.file_meta.TransferSyntaxUID.name)
            b1 = dicom_to_jpeg_bytes(Path(dcm_str), SPEC)
            b2 = dicom_to_jpeg_bytes(Path(dcm_str), SPEC)
            if b1 != b2:
                raise ValueError(f"スモークテスト: 同一 DICOM の再変換結果が不一致: {{dcm_str}}")
            with Image.open(io.BytesIO(b1)) as im:
                if im.format != "JPEG" or im.mode != "RGB":
                    raise ValueError(f"スモークテスト: 予期しない形式 {{im.format}}/{{im.mode}}")
                if SPEC.image.mode == "square" and im.size != (SPEC.image.size, SPEC.image.size):
                    raise ValueError(f"スモークテスト: 予期しないサイズ {{im.size}}")
            seen_tsuid.add(tsuid)
        print("smoke test passed:", len(sample_tasks), "images, transfer_syntaxes:", sorted(seen_tsuid))

    out_dir = Path("/kaggle/working")
    out_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, ShardRecord] = {{}}

    for s in sorted(buckets):
        tasks = sorted(buckets[s])
        ts = time.time()
        print(f"shard {{s:03d}}: converting {{len(tasks)}} images...")
        with ProcessPoolExecutor(max_workers=4) as pool:
            entries = list(pool.map(_convert_one, tasks, chunksize=32))
        shard_name = f"shard_{{s:03d}}.tar"
        shard_path = out_dir / shard_name
        sha = write_deterministic_tar(shard_path, entries)
        size = shard_path.stat().st_size
        records[shard_name] = ShardRecord(sha256=sha, size_bytes=size, num_items=len(entries))
        print(f"  done {{shard_name}}: {{len(entries)}} items, {{size / 1e6:.1f}} MB, sha={{sha[:12]}}, {{time.time() - ts:.1f}}s")

    manifest_name = f"manifest_{{SHARD_START:03d}}_{{SHARD_END - 1:03d}}.json"
    manifest_path, manifest_sha = write_shard_manifest(
        out_dir,
        records,
        num_shards=NUM_SHARDS,
        kind="partial",
        file_name=manifest_name,
        metadata={{
            "cache_id": CACHE_ID,
            "competition": {COMPETITION_SLUG!r},
            "train_csv_sha256": train_csv_sha,
            "prep_code_sha256": PREP_CODE_SHA256,
            "spec": SPEC_DICT,
            "kumite_wheel": EXPECTED_KUMITE_WHEEL,
            "dicom_wheels": {{
                "kernel": {DICOM_WHEELS_KERNEL!r},
                "revision": {DICOM_WHEELS_REVISION!r},
                "files": EXPECTED_DICOM_WHEELS,
            }},
            "runtime_versions": runtime_versions,
            "shard_range": [SHARD_START, SHARD_END],
        }},
    )
    verify_shard_manifest(
        out_dir,
        file_name=manifest_name,
        expected_kind="partial",
        expected_manifest_sha256=manifest_sha,
        allow_extra_files=True,
    )
    print(f"verified {{manifest_path.name}}: sha={{manifest_sha}}, total={{time.time() - t0:.1f}}s")


if __name__ == "__main__":
    main()
"""


def write_preprocess_notebook(
    output: Path,
    *,
    kernel_id: str,
    title: str,
    num_shards: int = DEFAULT_NUM_SHARDS,
    shard_start: int = 0,
    shard_end: int = DEFAULT_NUM_SHARDS,
    spec: DicomPrepSpec = DEFAULT_SPEC,
    cache_id: str | None = None,
    kumite_wheel: Mapping[str, str] = PINNED_KUMITE_WHEEL,
    dicom_wheels: Mapping[str, str] = PINNED_DICOM_WHEELS,
) -> str:
    """方式A の前処理 Notebook を書き出して検証し、生成ソースを返す。"""
    if not (0 <= shard_start < shard_end <= num_shards):
        raise ValueError(
            f"shard_start..shard_end の範囲が不正です: [{shard_start}, {shard_end}) / {num_shards}"
        )
    prep_file = Path(__file__).with_name("dicom_prep.py")
    prep_sha = hashlib.sha256(prep_file.read_bytes()).hexdigest()
    resolved_cache_id = cache_id or spec.cache_id()
    source = _kernel_body(
        num_shards=num_shards,
        shard_start=shard_start,
        shard_end=shard_end,
        spec=spec,
        cache_id=resolved_cache_id,
        prep_code_sha256=prep_sha,
        kumite_wheel=kumite_wheel,
        dicom_wheels=dicom_wheels,
    )
    nb_spec = NotebookSpec(
        kernel_id=kernel_id,
        title=title,
        competition_sources=(COMPETITION_SLUG,),
        dataset_sources=(str(kumite_wheel["dataset"]),),
        kernel_sources=(DICOM_WHEELS_KERNEL,),
        code_file="preprocess.ipynb",
        is_private=True,
        enable_gpu=False,
        enable_internet=False,
    )
    write_notebook(output, source, nb_spec)
    return validate_notebook(output, source, nb_spec)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--kernel-id", default="shion5/kumite-rsna-064-prep-512")
    parser.add_argument("--title", default="Kumite RSNA 064 Prep 512")
    parser.add_argument("--num-shards", type=int, default=DEFAULT_NUM_SHARDS)
    parser.add_argument("--shard-start", type=int, default=0)
    parser.add_argument("--shard-end", type=int, default=DEFAULT_NUM_SHARDS)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument(
        "--crop-breast-roi", action="store_true", help="原寸 DICOM で乳房 ROI を先行クロップする"
    )
    parser.add_argument("--roi-threshold-frac", type=float, default=0.05)
    parser.add_argument("--roi-margin-frac", type=float, default=0.02)
    parser.add_argument("--cache-id", default=None, help="省略時は仕様から決定論的 ID を生成")
    args = parser.parse_args()
    spec = DicomPrepSpec(
        image=ImagePrepSpec(
            size=args.size, mode="square", interpolation="lanczos", jpeg_quality=90
        ),
        crop_breast_roi=args.crop_breast_roi,
        roi_threshold_frac=args.roi_threshold_frac,
        roi_margin_frac=args.roi_margin_frac,
    )
    write_preprocess_notebook(
        args.output,
        kernel_id=args.kernel_id,
        title=args.title,
        num_shards=args.num_shards,
        shard_start=args.shard_start,
        shard_end=args.shard_end,
        spec=spec,
        cache_id=args.cache_id,
    )


if __name__ == "__main__":
    main()
