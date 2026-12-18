"""P0: 定数予測で #064 Kaggle Code Competition の採点経路と DICOM 環境を確認する。"""

from __future__ import annotations

import argparse
import csv
import inspect
from pathlib import Path

from kumite.kaggle_notebook import validate_cpu_notebook, write_cpu_notebook

COMPETITION = "rsna-breast-cancer-detection"
TITLE = "Kumite RSNA Breast 064 P0"
CONST_PROB = "0.0211676964135561"


def inspect_environment(data: Path) -> None:
    """Kaggle 実行環境で利用可能な DICOM デコーダとデータ構成を出力する。"""
    import importlib
    import os
    import sys

    print("python:", sys.version)
    print("cpu_count:", os.cpu_count())
    for pkg in ("pydicom", "gdcm", "pylibjpeg", "openjpeg", "libjpeg", "cv2", "PIL", "dicomsdl"):
        try:
            mod = importlib.import_module(pkg)
            print(f"  pkg {pkg}: OK ({getattr(mod, '__version__', 'no __version__')})")
        except Exception as exc:
            print(f"  pkg {pkg}: MISSING ({type(exc).__name__})")

    for child in sorted(data.iterdir()):
        kind = "dir" if child.is_dir() else f"file ({child.stat().st_size} bytes)"
        print(f"  {child.name}: {kind}")

    import pydicom

    test_dcms = sorted((data / "test_images").glob("*/*.dcm"))
    print(f"test_images dcm count: {len(test_dcms)}")
    for dcm_path in test_dcms[:4]:
        ds = pydicom.dcmread(str(dcm_path))
        arr = ds.pixel_array
        print(
            f"  {dcm_path.name}: shape={arr.shape} dtype={arr.dtype} "
            f"photo={getattr(ds, 'PhotometricInterpretation', None)} "
            f"tsuid={ds.file_meta.TransferSyntaxUID.name}"
        )


def write_probe(data: Path, output: Path, const_prob: str = CONST_PROB) -> None:
    """`test.csv` の一意 `prediction_id` に定数確率を出力する。"""
    sample_path = data / "sample_submission.csv"
    with sample_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fieldnames = list(reader.fieldnames or [])
        if fieldnames != ["prediction_id", "cancer"]:
            raise ValueError(f"予期しない sample_submission 列です: {fieldnames}")
        ids = [row["prediction_id"] for row in reader]

    print(f"sample_submission rows: {len(ids)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["prediction_id", "cancer"])
        for prediction_id in ids:
            writer.writerow([prediction_id, const_prob])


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
    notebook.add_argument("--kernel-id", default="shion5/kumite-rsna-breast-064-p0")
    args = parser.parse_args()
    if args.command == "replay":
        write_probe(args.data, args.output)
    else:
        write_probe_notebook(args.output, args.kernel_id)


if __name__ == "__main__":
    main()
