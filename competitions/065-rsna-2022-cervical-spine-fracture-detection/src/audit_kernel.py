"""P1-4 監査: 全 2,019 症例の PatientID 独立性を Kaggle 上で実測する。

全スライス Z 座標の順序は、v3 派生キャッシュの `meta.json`（全系列の整列済み Z 座標）を
ローカルで `cache.audit_cache_slice_metadata` が全件検証する。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from inputs import COMPETITION_SLUG, TRAIN_CSV_SHA256

from kumite.kaggle_notebook import NotebookSpec, validate_notebook, write_notebook

AUDIT_KERNEL_ID = "shion5/kumite-rsna-cspine-065-pid-audit"
AUDIT_TITLE = "Kumite RSNA CSpine 065 PID Audit"


def _patient_audit_source() -> str:
    return f"""from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pydicom

COMPETITION = {COMPETITION_SLUG!r}
EXPECTED_TRAIN_CSV_SHA256 = {TRAIN_CSV_SHA256!r}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _read_patient_id(task: tuple[str, str]) -> tuple[str, str | None]:
    sid, study_dir_str = task
    sdir = Path(study_dir_str)
    first_dcm = next((p for p in sdir.iterdir() if p.suffix == ".dcm"), None)
    if first_dcm is None:
        return sid, None
    ds = pydicom.dcmread(str(first_dcm), stop_before_pixels=True)
    raw_pid = getattr(ds, "PatientID", None)
    return sid, (str(raw_pid) if raw_pid is not None else None)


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
    if _sha256(train_csv) != EXPECTED_TRAIN_CSV_SHA256:
        raise ValueError("train.csv SHA-256 mismatch")

    tasks: list[tuple[str, str]] = []
    with train_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row["StudyInstanceUID"]
            tasks.append((sid, str(data_dir / "train_images" / sid)))

    pid_to_studies: dict[str, list[str]] = defaultdict(list)
    missing = 0
    with ProcessPoolExecutor(max_workers=4) as pool:
        for sid, pid in pool.map(_read_patient_id, tasks, chunksize=16):
            if pid is None:
                missing += 1
            else:
                pid_to_studies[pid].append(sid)

    multi = {{p: sids for p, sids in pid_to_studies.items() if len(sids) > 1}}
    summary = {{
        "total_studies": len(tasks),
        "patient_id_found": len(tasks) - missing,
        "patient_id_missing": missing,
        "unique_patient_ids": len(pid_to_studies),
        "multi_study_patient_count": len(multi),
        "multi_study_patients": multi,
        "elapsed_sec": round(time.time() - t0, 2),
    }}
    Path("/kaggle/working/patient_audit.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
"""


def write_audit_notebook(output: Path) -> Path:
    source = _patient_audit_source()
    spec = NotebookSpec(
        kernel_id=AUDIT_KERNEL_ID,
        title=AUDIT_TITLE,
        competition_sources=(COMPETITION_SLUG,),
        enable_gpu=False,
        enable_internet=False,
    )
    write_notebook(output, source, spec)
    validate_notebook(output, source, spec)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_audit_notebook(args.output)
    print(f"generated audit notebook at {args.output}")


if __name__ == "__main__":
    main()
