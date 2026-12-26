"""提出 Notebook がどの段階で止まるのかを、段階ごとに時間を測って切り分ける Notebook。

**なぜ要るのか。** 提出 Notebook の version 6 は 1 時間 50 分、version 7 は 4 時間 45 分
`RUNNING` のままで、`kaggle kernels output` は実行中のため何も返さない。
公開テストは 3 患者しかないので、推論そのものに数時間かかる作りではない。
つまり「キュー待ちで始まってすらいない」のか「どこかの段階で止まっている」のかが
手元から区別できない。**推測で作りを変える前に、段階ごとの経過時間を測る。**

提出 Notebook と違い、この Notebook は

- **GPU を要求しない**（既定）。GPU なしなら速く始まるなら、待ちは GPU 枠の順番待ちである
- 5 fold ではなく 1 fold ぶんのファイルハッシュだけを見る
- forward は**バックボーン単体にゼロ埋めのダミーを通すだけ**で、重みはロードしない
- 段階ごとに例外を捕まえて次へ進み、`stage_probe.json` に全段階の経過時間を残す

段階は提出 Notebook と同じ順序に並べてある。どこで時間を食っているかだけを見る。
前処理仕様（ウィンドウ・JPEG 品質・補間）は提出 Notebook と同じ `recipe_prep_spec`
から生成する。`stage_probe.json` には `all_stages_passed` と `failed_stages` を書くので、
例外を出さずに失敗した段階（pip の非ゼロ終了、ハッシュ不一致）も機械的に判定できる。
"""

from __future__ import annotations

import argparse
import json

from checkpoint_audit import load_expected, resolve_recipe_name
from data import COMPETITION_SLUG
from experiment import RECIPES
from export import (
    MODEL_DATASET,
    N_FOLDS,
    OWNER,
    WHEEL_DATASET,
    inference_core_source,
    recipe_prep_spec,
    resolve_weights_run,
    spec_constants_source,
    write_notebook,
)
from inputs import COMPETITION_REL
from preprocess_kernel import PINNED_KUMITE_WHEEL

from kumite.kaggle_notebook import NotebookSpec
from kumite.paths import REPO_ROOT

# 測る系列の数。公開テストは 3 患者・各 1 系列なので既定で全部通る。
PROBE_SERIES = 8


def probe_source(*, run_id: str, model_sha256s: dict[str, str], probe_series: int) -> str:
    """切り分け Notebook のソース。"""
    cfg = RECIPES[resolve_recipe_name(run_id)]
    fold0 = f"{run_id}_fold0.pt"
    if fold0 not in model_sha256s:
        raise ValueError(f"fold0 のハッシュがありません: {sorted(model_sha256s)}")
    # 前処理定数は提出 Notebook と同じ `recipe_prep_spec` から作る。
    # 手で書き写すと食い違う（レビュー指摘 P2-3 で実際に食い違っていた）。
    spec_constants = spec_constants_source(recipe_prep_spec(cfg))
    return f'''from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

COMPETITION_SLUG = {COMPETITION_SLUG!r}
WEIGHTS_RUN = {run_id!r}
BACKBONE = {cfg.backbone!r}
{spec_constants}
PROBE_SERIES = {probe_series}
EXPECTED_WHEEL = json.loads({json.dumps(dict(PINNED_KUMITE_WHEEL), sort_keys=True)!r})
FOLD0_NAME = {fold0!r}
FOLD0_SHA256 = {model_sha256s[fold0]!r}
MODEL_DATASET = {MODEL_DATASET!r}

T0 = time.time()
STAGES: list[dict[str, Any]] = []


def log(message: str) -> None:
    print(f"{{time.time() - T0:7.1f}}s  {{message}}", flush=True)


def record(
    name: str,
    started: float,
    detail: Any,
    error: BaseException | None = None,
    *,
    ok: bool | None = None,
) -> None:
    """段階の経過時間と合否を残す。例外が出ても止めず、次の段階へ進む。

    **合否を明示的に持つ**（レビュー指摘 P2-4）。例外が出なくても失敗している段階
    （pip の非ゼロ終了、チェックポイントのハッシュ不一致）があり、以前は
    Notebook 全体が正常終了してしまって機械的に判定できなかった。
    """
    passed = (error is None) if ok is None else (ok and error is None)
    entry = {{
        "stage": name,
        "elapsed_s": round(time.time() - started, 2),
        "at_s": round(time.time() - T0, 2),
        "detail": detail,
        "passed": bool(passed),
    }}
    if error is not None:
        entry["error"] = f"{{type(error).__name__}}: {{error}}"
        entry["traceback"] = traceback.format_exc()[-2000:]
    STAGES.append(entry)
    suffix = "" if passed else f" **FAILED** {{entry.get('error', '合否条件を満たしません')}}"
    log(f"[{{name}}] {{entry['elapsed_s']}}s {{json.dumps(detail, ensure_ascii=False, default=str)[:300]}}{{suffix}}")


def dump() -> None:
    failed = [str(entry["stage"]) for entry in STAGES if not entry.get("passed", False)]
    Path("stage_probe.json").write_text(
        json.dumps(
            {{
                "total_s": round(time.time() - T0, 2),
                "all_stages_passed": not failed,
                "failed_stages": failed,
                "scope": (
                    "前処理仕様は提出 Notebook と同一（recipe_prep_spec から生成）。"
                    "ただし forward はバックボーン単体のダミー入力で、"
                    "5 fold の重みをロードした推論ではない"
                ),
                "stages": STAGES,
            }},
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    if failed:
        log(f"**失敗した段階がある: {{failed}}**")
    else:
        log("all stages passed")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- 1. 実行環境と開始時刻 -------------------------------------------------
# push した時刻との差が、キューで待っていた時間になる。
started = time.time()
record(
    "env",
    started,
    {{
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "env_gpu": os.environ.get("KAGGLE_KERNEL_RUN_TYPE", ""),
    }},
)

# --- 2. 入力のマウント -----------------------------------------------------
started = time.time()
try:
    roots = sorted(str(p) for p in Path("/kaggle/input").glob("*"))
    record("input_mount", started, {{"entries": roots}})
except Exception as error:  # noqa: BLE001
    record("input_mount", started, None, error)

# --- 3. wheel のハッシュ照合と pip install ---------------------------------
started = time.time()
wheel = None
try:
    name = EXPECTED_WHEEL["filename"]
    dataset = EXPECTED_WHEEL["dataset"]
    candidates = [
        Path("/kaggle/input") / dataset.split("/")[-1] / name,
        Path("/kaggle/input/datasets") / dataset / name,
    ]
    for path in candidates:
        if path.is_file():
            actual = sha256_file(path)
            if actual != EXPECTED_WHEEL["sha256"]:
                raise ValueError(f"wheel のハッシュが違います: {{actual}}")
            wheel = path
            break
    if wheel is None:
        raise FileNotFoundError(f"wheel が見つかりません: {{[str(c) for c in candidates]}}")
    record("wheel_hash", started, {{"path": str(wheel)}})
except Exception as error:  # noqa: BLE001
    record("wheel_hash", started, None, error)

started = time.time()
try:
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", str(wheel)],
        capture_output=True,
        text=True,
        check=False,
    )
    record(
        "pip_install",
        started,
        {{"returncode": proc.returncode, "stderr": proc.stderr[-400:]}},
        ok=proc.returncode == 0,
    )
except Exception as error:  # noqa: BLE001
    record("pip_install", started, None, error)

# --- 4. import と GPU の有無 -----------------------------------------------
started = time.time()
import pydicom  # noqa: E402

record("import_pydicom", started, {{"version": pydicom.__version__}})

started = time.time()
import torch  # noqa: E402

record(
    "import_torch",
    started,
    {{
        "version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
    }},
)

started = time.time()
import timm  # noqa: E402

record("import_timm", started, {{"version": timm.__version__}})

started = time.time()
try:
    from kumite.ct_volume import (
        apply_ct_window_to_u8,
        encode_gray_jpeg,
        sample_slice_indices,
    )

    record("import_kumite", started, {{"ok": True}})
except Exception as error:  # noqa: BLE001
    record("import_kumite", started, None, error)
    dump()
    raise


class ImageSpec:
    size = IMAGE_SIZE
    mode = IMAGE_MODE
    interpolation = INTERPOLATION
    jpeg_quality = JPEG_QUALITY
    subsampling = SUBSAMPLING


class Spec:
    num_slices = NUM_SLICES
    window_center = WINDOW_CENTER
    window_width = WINDOW_WIDTH
    image = ImageSpec()


SPEC = Spec()

{inference_core_source()}

# --- 5. チェックポイントのマウントとハッシュ -------------------------------
started = time.time()
try:
    model_dir = None
    for candidate in (
        Path("/kaggle/input") / MODEL_DATASET.split("/")[-1],
        Path("/kaggle/input/datasets") / MODEL_DATASET,
    ):
        if candidate.is_dir():
            model_dir = candidate
            break
    if model_dir is None:
        raise FileNotFoundError("モデル Dataset が見つかりません")
    path = model_dir / FOLD0_NAME
    actual = sha256_file(path)
    record(
        "checkpoint_hash",
        started,
        {{
            "path": str(path),
            "size_mb": round(path.stat().st_size / 1e6, 1),
            "matches": actual == FOLD0_SHA256,
        }},
        ok=actual == FOLD0_SHA256,
    )
except Exception as error:  # noqa: BLE001
    record("checkpoint_hash", started, None, error)

# --- 6. バックボーン単体の構築とダミー入力 1 回の forward ---------------------
# **これは提出の推論ではない。** 重みのロードはしないし（5 fold ぶんのロードは
# 提出 Notebook にしかない）、入力はゼロ埋めのダミーである。
# ここで測りたいのは「計算そのものに時間がかかっているのか」だけ
# （レビュー指摘 P2-4: 5 モデルの実推論と取り違えないよう明示する）。
started = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
try:
    backbone = timm.create_model(BACKBONE, pretrained=False, num_classes=0).to(device).eval()
    record(
        "model_build",
        started,
        {{"device": str(device), "weights": "none (pretrained=False)"}},
    )
except Exception as error:  # noqa: BLE001
    record("model_build", started, None, error)
    dump()
    raise

started = time.time()
try:
    dummy = torch.zeros((NUM_SLICES, 3, IMAGE_SIZE, IMAGE_SIZE), device=device)
    with torch.no_grad():
        features = backbone(dummy)
    record(
        "forward_dummy",
        started,
        {{"shape": list(features.shape), "input": "zeros", "scope": "backbone_only"}},
    )
except Exception as error:  # noqa: BLE001
    record("forward_dummy", started, None, error)

# --- 7. タグ表の読み込みと解析 ---------------------------------------------
started = time.time()
root = None
try:
    for candidate in (
        Path("/kaggle/input/competitions") / COMPETITION_SLUG,
        Path("/kaggle/input") / COMPETITION_SLUG,
    ):
        if candidate.is_dir():
            root = candidate
            break
    if root is None:
        raise FileNotFoundError("コンペ入力が見つかりません")
    tags = pd.read_parquet(
        root / "test_dicom_tags.parquet",
        columns=["SeriesInstanceUID", "ImagePositionPatient", "InstanceNumber", "PatientID"],
    )
    record("read_tags", started, {{"rows": int(len(tags)), "root": str(root)}})
except Exception as error:  # noqa: BLE001
    record("read_tags", started, None, error)
    dump()
    raise

started = time.time()
try:
    order, tag_report = parse_tag_table(tags, strict=False)
    mapping = patient_series_map(order)
    record(
        "parse_tags",
        started,
        {{"patients": len(mapping), "series": sum(len(v) for v in mapping.values()), "report": tag_report}},
        ok=tag_report["dropped"] == 0 and tag_report["series_dropped"] == 0,
    )
except Exception as error:  # noqa: BLE001
    record("parse_tags", started, None, error)
    dump()
    raise

# --- 8. 系列ごとの DICOM 読みと JPEG 化 -------------------------------------
images_root = root / "test_images"
by_patient = {{int(pid): block for pid, block in order.groupby("PatientID")}}
done = 0
for patient_id, series_ids in sorted(mapping.items()):
    for series_id in series_ids:
        if done >= PROBE_SERIES:
            break
        started = time.time()
        try:
            paths, slice_report = resolve_series_slices(
                by_patient[int(patient_id)],
                series_id,
                images_root,
                patient_id,
                require_existing=True,
                read_dicom=pydicom.dcmread,
            )
            t_paths = time.time() - started
            jpegs, meta = prepare_series_jpegs(
                paths, SPEC, read_dicom=pydicom.dcmread, num_slices=NUM_SLICES
            )
            record(
                f"series_{{series_id}}",
                started,
                {{
                    "patient_id": int(patient_id),
                    "slices": len(paths),
                    "paths_s": round(t_paths, 2),
                    "jpegs": len(jpegs),
                    "sampled_indices": meta["sampled_indices"][:5],
                    "slice_report": slice_report,
                }},
                ok=slice_report["missing_slices"] == 0,
            )
        except Exception as error:  # noqa: BLE001
            record(f"series_{{series_id}}", started, {{"patient_id": int(patient_id)}}, error)
        done += 1
    if done >= PROBE_SERIES:
        break

dump()
log("wrote stage_probe.json")
log("done")
'''


def notebook_spec(*, enable_gpu: bool) -> NotebookSpec:
    return NotebookSpec(
        kernel_id=f"{OWNER}/kumite-rsna-abdomen-066-stage-probe",
        title="Kumite RSNA Abdomen 066 Stage Probe",
        competition_sources=(COMPETITION_SLUG,),
        dataset_sources=(WHEEL_DATASET, MODEL_DATASET),
        enable_gpu=enable_gpu,
        enable_internet=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="GPU を要求する（既定は要求しない）")
    parser.add_argument("--series", type=int, default=PROBE_SERIES)
    args = parser.parse_args()

    run_id = resolve_weights_run()
    expected = load_expected(run_id)
    if len(expected) != N_FOLDS:
        raise ValueError(f"チェックポイントの数が違います: {sorted(expected)}")
    source = probe_source(run_id=run_id, model_sha256s=expected, probe_series=args.series)
    out_dir = REPO_ROOT / COMPETITION_REL / "notebooks" / "stage_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_notebook(out_dir, source, notebook_spec(enable_gpu=args.gpu))
    print(f"notebook: {out_dir}")
    print(f"run: {run_id} / gpu: {args.gpu} / series: {args.series}")


if __name__ == "__main__":
    main()
