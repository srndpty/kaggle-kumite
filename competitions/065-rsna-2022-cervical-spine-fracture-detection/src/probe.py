"""P0: 定数予測で #065 Kaggle Code Competition の採点経路と DICOM/CT 環境を確認する。"""

from __future__ import annotations

import argparse
import csv
import inspect
from pathlib import Path

from kumite.kaggle_notebook import validate_cpu_notebook, write_cpu_notebook

COMPETITION = "rsna-2022-cervical-spine-fracture-detection"
TITLE = "Kumite RSNA CSpine 065 P0"
CONST_PROB = "0.5"


def inspect_environment(data: Path) -> None:
    """Kaggle 実行環境で利用可能な DICOM デコーダと CT データ構成・メタデータを出力する。"""
    import importlib
    import os
    import sys
    from collections import Counter

    print("python:", sys.version)
    print("cpu_count:", os.cpu_count())
    for pkg in (
        "pydicom",
        "gdcm",
        "pylibjpeg",
        "openjpeg",
        "libjpeg",
        "cv2",
        "PIL",
        "nibabel",
    ):
        try:
            mod = importlib.import_module(pkg)
            print(f"  pkg {pkg}: OK ({getattr(mod, '__version__', 'no __version__')})")
        except Exception as exc:
            print(f"  pkg {pkg}: MISSING ({type(exc).__name__})")

    for child in sorted(data.iterdir()):
        kind = "dir" if child.is_dir() else f"file ({child.stat().st_size} bytes)"
        print(f"  {child.name}: {kind}")

    train_dir = data / "train_images"
    test_dir = data / "test_images"
    seg_dir = data / "segmentations"
    if seg_dir.is_dir():
        print(f"segmentations nii count: {len(list(seg_dir.glob('*.nii')))}")

    if train_dir.is_dir():
        study_dirs = sorted(p for p in train_dir.iterdir() if p.is_dir())
        print(f"train_images study count: {len(study_dirs)}")
        sample_studies = study_dirs[:40]
        counts = [sum(1 for p in s.iterdir() if p.suffix == ".dcm") for s in sample_studies]
        counts_sorted = sorted(counts)
        n = len(counts_sorted)
        if n > 0:
            print(
                f"sample {n} studies slices min={counts_sorted[0]} "
                f"median={counts_sorted[n // 2]} max={counts_sorted[-1]}"
            )

        import pydicom

        tsuids: Counter[str] = Counter()
        photos: Counter[str] = Counter()
        shapes: Counter[tuple[int, ...]] = Counter()
        has_ipp = 0
        has_slope = 0
        patient_ids: set[str] = set()
        for sdir in sample_studies:
            dcm_paths = sorted(
                (p for p in sdir.iterdir() if p.suffix == ".dcm"),
                key=lambda p: int(p.stem),
            )
            if not dcm_paths:
                continue
            mid_path = dcm_paths[len(dcm_paths) // 2]
            ds = pydicom.dcmread(str(mid_path))
            tsuids[str(ds.file_meta.TransferSyntaxUID.name)] += 1
            photos[str(getattr(ds, "PhotometricInterpretation", None))] += 1
            if getattr(ds, "ImagePositionPatient", None) is not None:
                has_ipp += 1
            if getattr(ds, "RescaleSlope", None) is not None:
                has_slope += 1
            pid = getattr(ds, "PatientID", None)
            if pid is not None:
                patient_ids.add(str(pid))
            try:
                arr = ds.pixel_array
                shapes[tuple(arr.shape)] += 1
            except Exception as exc:
                print(f"  decode error on {mid_path}: {type(exc).__name__}: {exc}")
        print("sample 40 studies tsuids:", dict(tsuids))
        print("sample 40 studies photos:", dict(photos))
        print("sample 40 studies shapes:", dict(shapes))
        print(
            f"sample 40 studies has_ipp={has_ipp} has_slope={has_slope} "
            f"unique_patient_ids={len(patient_ids)}"
        )

    if test_dir.is_dir():
        test_studies = sorted(p for p in test_dir.iterdir() if p.is_dir())
        print(f"test_images study count: {len(test_studies)}")


def write_probe(data: Path, output: Path, const_prob: str = CONST_PROB) -> None:
    """`sample_submission.csv` の全 `row_id` に定数確率を出力する。"""
    sample_path = data / "sample_submission.csv"
    with sample_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fieldnames = list(reader.fieldnames or [])
        if fieldnames != ["row_id", "fractured"]:
            raise ValueError(f"予期しない sample_submission 列です: {fieldnames}")
        ids = [row["row_id"] for row in reader]

    print(f"sample_submission rows: {len(ids)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row_id", "fractured"])
        for row_id in ids:
            writer.writerow([row_id, const_prob])


def write_probe_notebook(output: Path, kernel_id: str) -> None:
    """Kaggle 提出用の P0 疎通 Notebook を書き出し検証する。"""
    source = (
        "import csv\n"
        "from pathlib import Path\n\n"
        + f"CONST_PROB = {CONST_PROB!r}\n\n"
        + inspect.getsource(inspect_environment)
        + "\n"
        + inspect.getsource(write_probe)
        + "\n"
        + f"candidates = [Path('/kaggle/input/{COMPETITION}'), "
        f"Path('/kaggle/input/competitions/{COMPETITION}')]\n"
        "data_dir = next((p for p in candidates if p.is_dir()), None)\n"
        "if data_dir is None:\n"
        "    raise FileNotFoundError(f'データディレクトリが見つかりません: {candidates}')\n"
        "print(f'using data_dir: {data_dir}')\n"
        "inspect_environment(data_dir)\n"
        "write_probe(data_dir, Path('/kaggle/working/submission.csv'))\n"
    )
    write_cpu_notebook(output, source, kernel_id=kernel_id, title=TITLE, competition=COMPETITION)
    validate_cpu_notebook(output, source, kernel_id=kernel_id, title=TITLE, competition=COMPETITION)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("replay", help="ローカルのサンプルデータで再現する")
    replay.add_argument("data", type=Path)
    replay.add_argument("output", type=Path)
    notebook = commands.add_parser("notebook", help="Kaggle 提出用 Notebook を生成する")
    notebook.add_argument("output", type=Path)
    notebook.add_argument("--kernel-id", default="shion5/kumite-rsna-cspine-065-p0")
    args = parser.parse_args()
    if args.command == "replay":
        write_probe(args.data, args.output)
    else:
        write_probe_notebook(args.output, args.kernel_id)


if __name__ == "__main__":
    main()
