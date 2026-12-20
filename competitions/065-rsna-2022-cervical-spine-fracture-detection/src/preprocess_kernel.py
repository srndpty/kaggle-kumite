"""方式A: Kaggle Notebook で #065 3D CT DICOM を縮小し決定論的 tar シャード（partial）を生成する。"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from collections.abc import Mapping
from pathlib import Path

from ct_prep import (
    CT_PREP_SPEC_VERSION,
    CtPrepSpec,
    apply_ct_window_to_u8,
    count_duplicate_z,
    decode_ct_dicom_to_jpeg,
    extract_study_slices,
    file_order_relation,
    parse_dicom_file_number,
    read_slice_z,
    resize_gray_u8,
    sample_slice_indices,
    sort_study_slices,
    validate_cranial_caudal_z,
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

DEFAULT_SPEC = CtPrepSpec()
DEFAULT_NUM_SHARDS = 16


def expected_remote_metadata(
    *,
    spec: CtPrepSpec,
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
    spec: CtPrepSpec,
    cache_id: str,
    prep_code_sha256: str,
    kumite_wheel: Mapping[str, str],
    dicom_wheels: Mapping[str, str],
) -> str:
    spec_json = json.dumps(spec.to_dict(), sort_keys=True)
    kumite_json = json.dumps(dict(kumite_wheel), sort_keys=True)
    dicom_json = json.dumps(dict(sorted(dicom_wheels.items())), sort_keys=True)
    embedded_funcs = "\n\n".join(
        [
            f"CT_PREP_SPEC_VERSION = {CT_PREP_SPEC_VERSION}",
            inspect.getsource(CtPrepSpec),
            inspect.getsource(sample_slice_indices),
            inspect.getsource(parse_dicom_file_number),
            inspect.getsource(read_slice_z),
            inspect.getsource(validate_cranial_caudal_z),
            inspect.getsource(file_order_relation),
            inspect.getsource(count_duplicate_z),
            inspect.getsource(sort_study_slices),
            inspect.getsource(apply_ct_window_to_u8),
            inspect.getsource(resize_gray_u8),
            inspect.getsource(decode_ct_dicom_to_jpeg),
            inspect.getsource(extract_study_slices),
        ]
    )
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
from typing import Any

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

from kumite.image_prep import ImagePrepSpec
from kumite.kaggle_assets import (
    ShardRecord,
    shard_index,
    verify_shard_manifest,
    write_deterministic_tar,
    write_shard_manifest,
)

{embedded_funcs}

COMPETITION = {COMPETITION_SLUG!r}
NUM_SHARDS = {num_shards}
SHARD_START = {shard_start}
SHARD_END = {shard_end}
CACHE_ID = {cache_id!r}
PREP_CODE_SHA256 = {prep_code_sha256!r}

spec_dict = json.loads({spec_json!r})
SPEC = CtPrepSpec(
    num_slices=int(spec_dict["num_slices"]),
    window_center=float(spec_dict["window_center"]),
    window_width=float(spec_dict["window_width"]),
    image=ImagePrepSpec(**spec_dict["image"]),
)


def _runtime_versions() -> dict[str, str]:
    versions = {{"python": platform.python_version()}}
    for pkg in ("numpy", "PIL", "pydicom", "pylibjpeg", "gdcm"):
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[pkg] = "missing"
    return dict(sorted(versions.items()))


def _convert_one_study(task: tuple[str, str]) -> tuple[str, list[tuple[str, bytes]]]:
    study_id, study_dir_str = task
    jpegs, meta = extract_study_slices(Path(study_dir_str), SPEC)
    entries: list[tuple[str, bytes]] = []
    for idx, jpg in enumerate(jpegs):
        entries.append((f"{{study_id}}/{{idx:03d}}.jpg", jpg))
    meta_bytes = json.dumps(
        meta, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    entries.append((f"{{study_id}}/meta.json", meta_bytes))
    return study_id, entries


def main() -> None:
    t0 = time.time()
    candidates = [
        Path(f"/kaggle/input/{{COMPETITION}}"),
        Path(f"/kaggle/input/competitions/{{COMPETITION}}"),
    ]
    data_dir = next((p for p in candidates if p.is_dir()), None)
    if data_dir is None:
        raise FileNotFoundError(f"データディレクトリが見つかりません: {{candidates}}")

    train_csv = data_dir / "train.csv"
    actual_train_sha = _sha256(train_csv)
    if actual_train_sha != EXPECTED_TRAIN_CSV_SHA256:
        raise ValueError(
            f"train.csv の SHA-256 が一致しません: {{actual_train_sha}} != {{EXPECTED_TRAIN_CSV_SHA256}}"
        )

    studies_by_shard: dict[int, list[tuple[str, str]]] = {{
        s: [] for s in range(SHARD_START, SHARD_END)
    }}
    total_train_studies = 0
    with train_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total_train_studies += 1
            sid = row["StudyInstanceUID"]
            s_idx = shard_index(sid, NUM_SHARDS)
            if SHARD_START <= s_idx < SHARD_END:
                studies_by_shard[s_idx].append((sid, str(data_dir / "train_images" / sid)))

    print(
        f"train.csv verified ({{total_train_studies}} studies). "
        f"batch shards {{SHARD_START}}..{{SHARD_END - 1}}: "
        f"{{sum(len(v) for v in studies_by_shard.values())}} studies"
    )

    out_dir = Path("/kaggle/working")
    shard_records: dict[str, ShardRecord] = {{}}
    for s_idx in range(SHARD_START, SHARD_END):
        tasks = sorted(studies_by_shard[s_idx], key=lambda item: item[0])
        t_s = time.time()
        all_entries: list[tuple[str, bytes]] = []
        with ProcessPoolExecutor(max_workers=4) as pool:
            for _, entries in pool.map(_convert_one_study, tasks, chunksize=4):
                all_entries.extend(entries)
        tar_name = f"shard_{{s_idx:03d}}.tar"
        tar_path = out_dir / tar_name
        sha = write_deterministic_tar(tar_path, all_entries)
        rec = ShardRecord(
            sha256=sha,
            size_bytes=tar_path.stat().st_size,
            num_items=len(all_entries),
        )
        shard_records[tar_name] = rec
        print(
            f"  {{tar_name}}: studies={{len(tasks)}} entries={{len(all_entries)}} "
            f"size={{rec.size_bytes / (1024 * 1024):.1f}}MB elapsed={{time.time() - t_s:.1f}}s"
        )

    metadata = {{
        "cache_id": CACHE_ID,
        "competition": COMPETITION,
        "train_csv_sha256": EXPECTED_TRAIN_CSV_SHA256,
        "prep_code_sha256": PREP_CODE_SHA256,
        "spec": SPEC.to_dict(),
        "kumite_wheel": EXPECTED_KUMITE_WHEEL,
        "dicom_wheels": {{
            "kernel": {DICOM_WHEELS_KERNEL!r},
            "revision": {DICOM_WHEELS_REVISION!r},
            "files": EXPECTED_DICOM_WHEELS,
        }},
        "runtime_versions": _runtime_versions(),
    }}
    manifest_path, manifest_sha = write_shard_manifest(
        out_dir,
        shard_records,
        num_shards=NUM_SHARDS,
        kind="partial",
        metadata=metadata,
    )
    verify_shard_manifest(
        out_dir,
        expected_kind="partial",
        expected_manifest_sha256=manifest_sha,
        allow_extra_files=True,
    )
    print(f"DONE: {{manifest_path}} sha={{manifest_sha[:12]}} total_elapsed={{time.time() - t0:.1f}}s")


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
    shard_end: int = 4,
    spec: CtPrepSpec = DEFAULT_SPEC,
) -> Path:
    """方式A 前処理バッチ用 Kaggle Notebook を生成・検証する。"""
    prep_code_sha = hashlib.sha256(Path(__file__).with_name("ct_prep.py").read_bytes()).hexdigest()
    source = _kernel_body(
        num_shards=num_shards,
        shard_start=shard_start,
        shard_end=shard_end,
        spec=spec,
        cache_id=spec.cache_id(),
        prep_code_sha256=prep_code_sha,
        kumite_wheel=PINNED_KUMITE_WHEEL,
        dicom_wheels=PINNED_DICOM_WHEELS,
    )
    nb_spec = NotebookSpec(
        kernel_id=kernel_id,
        title=title,
        competition_sources=(COMPETITION_SLUG,),
        dataset_sources=(WHEEL_DATASET,),
        kernel_sources=(DICOM_WHEELS_KERNEL,),
        enable_gpu=False,
        enable_internet=False,
    )
    write_notebook(output, source, nb_spec)
    validate_notebook(output, source, nb_spec)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--kernel-id", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--num-shards", type=int, default=DEFAULT_NUM_SHARDS)
    parser.add_argument("--shard-start", type=int, required=True)
    parser.add_argument("--shard-end", type=int, required=True)
    parser.add_argument("--num-slices", type=int, default=DEFAULT_SPEC.num_slices)
    parser.add_argument("--size", type=int, default=DEFAULT_SPEC.image.size)
    parser.add_argument("--window-center", type=float, default=DEFAULT_SPEC.window_center)
    parser.add_argument("--window-width", type=float, default=DEFAULT_SPEC.window_width)
    args = parser.parse_args()
    spec = CtPrepSpec(
        num_slices=args.num_slices,
        window_center=args.window_center,
        window_width=args.window_width,
        image=ImagePrepSpec(
            size=args.size, mode="square", interpolation="lanczos", jpeg_quality=90, subsampling=2
        ),
    )
    write_preprocess_notebook(
        args.output,
        kernel_id=args.kernel_id,
        title=args.title,
        num_shards=args.num_shards,
        shard_start=args.shard_start,
        shard_end=args.shard_end,
        spec=spec,
    )
    print(f"generated {args.output} (cache_id={spec.cache_id()})")


if __name__ == "__main__":
    main()
