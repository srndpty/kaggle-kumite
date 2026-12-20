"""#065 Kaggle 推論 Notebook 生成・モデル Dataset 作成・実行経路パリティ検証・正式 export CLI。

- 推論 Notebook は生 DICOM から学習時と同一の前処理（`ct_prep`）・入力整形（`dataset.stack_slices_to_3ch`）・
  モデル定義（`models.CervicalSpineMILModel`）・後処理（`metric`）のソースを埋め込んで実行する。
- アンサンブルは「fold ごとに sigmoid → fold 平均 →（E01 系のみ）K083 補正」の順に固定する。
- 同じ推論コアを `mode="parity"` で実行すると、train の指定症例を生 DICOM から処理した JPEG SHA-256 と
  fold 別 logit を出力する。ローカルでは派生キャッシュの JPEG・学習時 Dataset 経路の logit と照合する。
- 合成 DICOM 症例でも、ローカル学習経路（ct_prep → tar シャード → `StudySliceDataset`）と
  Notebook 推論コアの端到端一致を CPU FP32 で検証する。
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import shutil
import sys
import tempfile
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import torch
from cache import RegisteredShardCache, audit_cache_slice_metadata, verify_registered_shard_cache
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
from dataset import StudySliceDataset, build_tar_offset_index, stack_slices_to_3ch
from experiment import (
    PARENT_RAW_LOGITS,
    STORE_ROOT,
    RecipeConfig,
    build_cv_artifact_contract,
    build_cv_source_spec,
    build_execution_contract,
    parent_run_of,
    record_derived_cache_check,
    resolve_recipe,
)
from folds import build_study_folds, validate_study_folds
from inputs import (
    COMPETITION_DIR,
    COMPETITION_SLUG,
    DATA_DIR,
    OUTPUTS_DIR,
    TARGET_COLUMNS,
    TEST_CSV_SHA256,
    format_submission_rows,
    load_verified_tables,
)
from metric import (
    apply_k083_weight_calibration,
    sigmoid_stable,
    validate_probabilities,
    validate_raw_logits,
)
from models import (
    CervicalSpineMILModel,
    load_checkpoint_strict,
    predict_study_logits,
    provenance_path_for,
    resolve_and_verify_pretrained_weights,
)
from preprocess_kernel import (
    DICOM_WHEELS_KERNEL,
    PINNED_DICOM_WHEELS,
    PINNED_KUMITE_WHEEL,
    WHEEL_DATASET,
)

from kumite.contracts import (
    ArtifactContract,
    ArtifactRole,
    ArtifactRule,
    CheckRecorder,
    JsonSchema,
    verify_pinned_asset,
)
from kumite.kaggle_assets import DatasetSpec, write_dataset_metadata, write_deterministic_tar
from kumite.kaggle_notebook import NotebookSpec, validate_notebook, write_notebook
from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import audit_export, publish_export
from kumite.runs import RunStore

NotebookMode = Literal["submit", "parity"]
CORE_BEGIN_MARKER = "# --- BEGIN_INFERENCE_CORE ---"
CORE_END_MARKER = "# --- END_INFERENCE_CORE ---"
ENSEMBLE_ORDER = "fold_sigmoid_mean_then_k083"
N_FOLDS = 5

# 実 DICOM パリティ用の train 症例（P1 監査で判明した順序パターンを網羅する）
PARITY_STUDY_IDS: tuple[str, ...] = (
    "1.2.826.0.1.3680043.20756",  # ファイル番号と Z が非単調・同一 Z 541 組（1,082 枚）
    "1.2.826.0.1.3680043.11401",  # ファイル番号昇順が尾側->頭側（反転）
    "1.2.826.0.1.3680043.10515",  # 正順
    "1.2.826.0.1.3680043.10579",  # 正順
)

# 許容誤差（単一ソース）。JPEG・入力テンソルは決定論的なので完全一致を要求する。
PARITY_TOLERANCE: dict[str, dict[str, float]] = {
    "same_host_cpu_fp32_logits": {"rtol": 1e-5, "atol": 1e-5},
    "cross_host_cpu_fp32_logits": {"rtol": 1e-3, "atol": 1e-3},
    "kaggle_cuda_fp16_vs_local_cpu_fp32_logits": {"rtol": 5e-2, "atol": 1e-1},
    "ensemble_probs": {"rtol": 0.0, "atol": 1e-9},
}

_CORE_SOURCES: tuple[Callable[..., Any] | type, ...] = (
    CtPrepSpec,
    sample_slice_indices,
    parse_dicom_file_number,
    read_slice_z,
    validate_cranial_caudal_z,
    file_order_relation,
    count_duplicate_z,
    sort_study_slices,
    apply_ct_window_to_u8,
    resize_gray_u8,
    decode_ct_dicom_to_jpeg,
    extract_study_slices,
    stack_slices_to_3ch,
    CervicalSpineMILModel,
    validate_raw_logits,
    validate_probabilities,
    sigmoid_stable,
    apply_k083_weight_calibration,
)


def _core_function_sources() -> str:
    parts = [inspect.getsource(obj) for obj in _CORE_SOURCES]
    # format_submission_rows は関数内 import を持つため、そのまま埋め込める
    parts.append(inspect.getsource(format_submission_rows))
    return "\n\n".join(parts)


def build_inference_source(
    *,
    cfg: RecipeConfig,
    model_sha256s: dict[str, str],
    model_dataset: str,
    mode: NotebookMode,
) -> str:
    """生 DICOM 推論 Notebook のソースを生成する（submit / parity で推論コアは同一）。"""
    if sorted(model_sha256s) != [f"model_fold_{f}.pt" for f in range(N_FOLDS)]:
        raise ValueError(f"モデルファイル集合が不正です: {sorted(model_sha256s)}")
    spec = cfg.ct_spec()
    spec_json = json.dumps(spec.to_dict(), sort_keys=True, allow_nan=False)
    kumite_json = json.dumps(dict(PINNED_KUMITE_WHEEL), sort_keys=True)
    dicom_json = json.dumps(dict(sorted(PINNED_DICOM_WHEELS.items())), sort_keys=True)
    model_json = json.dumps(dict(sorted(model_sha256s.items())), sort_keys=True)
    return f"""from __future__ import annotations

import hashlib
import io
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

EXPECTED_KUMITE_WHEEL = json.loads({kumite_json!r})
EXPECTED_DICOM_WHEELS = json.loads({dicom_json!r})
EXPECTED_MODEL_SHA256 = json.loads({model_json!r})
MODE = {mode!r}
PARITY_STUDY_IDS = {list(PARITY_STUDY_IDS)!r}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _resolve_pinned_wheels(dirs: list[Path], expected: dict[str, str]) -> list[Path]:
    found = next((d for d in dirs if d.is_dir() and list(d.glob("*.whl"))), None)
    if found is None:
        raise FileNotFoundError(f"wheel dir not found: {{dirs}}")
    actual = {{p.name: p for p in sorted(found.glob("*.whl"))}}
    if set(actual) != set(expected):
        raise ValueError(f"wheel set mismatch: {{sorted(actual)}} != {{sorted(expected)}}")
    for name, digest in expected.items():
        if _sha256(actual[name]) != digest:
            raise ValueError(f"wheel sha256 mismatch: {{name}}")
    return [actual[name] for name in sorted(expected)]


_kumite = _resolve_pinned_wheels(
    [Path("/kaggle/input/{WHEEL_DATASET.split("/")[-1]}"), Path("/kaggle/input/datasets/{WHEEL_DATASET}")],
    {{EXPECTED_KUMITE_WHEEL["filename"]: EXPECTED_KUMITE_WHEEL["sha256"]}},
)[0]
sys.path.insert(0, str(_kumite))
_dicom = _resolve_pinned_wheels(
    [
        Path("/kaggle/input/{DICOM_WHEELS_KERNEL.split("/")[-1]}"),
        Path("/kaggle/input/notebooks/{DICOM_WHEELS_KERNEL}"),
    ],
    EXPECTED_DICOM_WHEELS,
)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", *map(str, _dicom)],
    check=True,
)

{CORE_BEGIN_MARKER}
from collections.abc import Mapping

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from pydicom import dcmread
from torch import nn

from kumite.image_prep import ImagePrepSpec

CT_PREP_SPEC_VERSION = {CT_PREP_SPEC_VERSION!r}
TARGET_COLUMNS = {TARGET_COLUMNS!r}
NUM_TARGETS = len(TARGET_COLUMNS)
POS_NEG_RATIO = np.full(NUM_TARGETS, 2.0, dtype=np.float64)
DEFAULT_BACKBONE = {cfg.backbone!r}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

{_core_function_sources()}

_SPEC_DICT = json.loads({spec_json!r})
SPEC = CtPrepSpec(
    num_slices=int(_SPEC_DICT["num_slices"]),
    window_center=float(_SPEC_DICT["window_center"]),
    window_width=float(_SPEC_DICT["window_width"]),
    image=ImagePrepSpec(**_SPEC_DICT["image"]),
)
BACKBONE = {cfg.backbone!r}
POOL_MODE = {cfg.pool_mode!r}
SEQ_LEN = {cfg.seq_len!r}
INPUT_MODE = {cfg.input_mode!r}
CALIBRATE_K083 = {cfg.calibrate_k083!r}
ENSEMBLE_ORDER = {ENSEMBLE_ORDER!r}


def study_input_tensor(study_dir: Path) -> tuple[np.ndarray, list[str]]:
    \"\"\"生 DICOM 症例から学習時と同一の正規化入力 (S, 3, H, W) と抽出 JPEG の SHA-256 列を返す。\"\"\"
    jpegs, _ = extract_study_slices(study_dir, SPEC)
    slices = []
    for jpg in jpegs:
        with Image.open(io.BytesIO(jpg)) as img:
            slices.append(np.asarray(img.convert("L"), dtype=np.uint8))
    arr = stack_slices_to_3ch(np.stack(slices, axis=0), seq_len=SEQ_LEN, input_mode=INPUT_MODE)
    tensor = (torch.from_numpy(arr) - IMAGENET_MEAN) / IMAGENET_STD
    return tensor.numpy().astype(np.float32), [hashlib.sha256(j).hexdigest() for j in jpegs]


def load_fold_models(model_dir: Path, device: torch.device) -> list[CervicalSpineMILModel]:
    \"\"\"SHA-256 を照合しながら全 fold モデルを strict にロードする。\"\"\"
    models = []
    for name in sorted(EXPECTED_MODEL_SHA256):
        path = model_dir / name
        if _sha256(path) != EXPECTED_MODEL_SHA256[name]:
            raise ValueError(f"model sha256 mismatch: {{name}}")
        model = CervicalSpineMILModel(BACKBONE, pool_mode=POOL_MODE, pretrained=False, verify_pinned=False)
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        models.append(model.to(device).eval())
    return models


def predict_fold_logits(models: list[CervicalSpineMILModel], batch: torch.Tensor, device: torch.device) -> np.ndarray:
    \"\"\"(K, B, 8) の fold 別生 logit を返す。CUDA では FP16 autocast、CPU では FP32。\"\"\"
    out = []
    with torch.no_grad():
        for k, model in enumerate(models):
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(batch.to(device))
            arr = logits.float().cpu().numpy().astype(np.float64)
            if not np.isfinite(arr).all():
                raise ValueError(f"non-finite raw logits from fold model {{k}}")
            out.append(arr)
    return np.stack(out, axis=0)


def ensemble_probabilities(fold_logits: np.ndarray) -> np.ndarray:
    \"\"\"fold ごとに sigmoid → fold 平均 →（設定時のみ）K083 補正。\"\"\"
    probs = np.stack([sigmoid_stable(fold_logits[k]) for k in range(fold_logits.shape[0])], axis=0).mean(axis=0)
    validate_probabilities(probs)
    if CALIBRATE_K083:
        probs = apply_k083_weight_calibration(probs)
    validate_probabilities(probs)
    return probs


def build_submission(test_df: pd.DataFrame, sub_df: pd.DataFrame, study_ids: list[str], probs: np.ndarray) -> pd.DataFrame:
    \"\"\"test.csv の行へ予測を割り当て、sample_submission の row_id 集合と厳密照合して並べる。\"\"\"
    if list(test_df.columns) != ["row_id", "StudyInstanceUID", "prediction_type"]:
        raise ValueError(f"invalid test.csv columns: {{list(test_df.columns)}}")
    if list(sub_df.columns) != ["row_id", "fractured"]:
        raise ValueError(f"invalid sample_submission columns: {{list(sub_df.columns)}}")
    rows = format_submission_rows(test_df, study_ids, probs)
    if rows["row_id"].duplicated().any() or sub_df["row_id"].astype(str).duplicated().any():
        raise ValueError("duplicate row_id")
    if set(rows["row_id"]) != set(sub_df["row_id"].astype(str)):
        raise ValueError("row_id set mismatch between test.csv and sample_submission.csv")
    out = sub_df[["row_id"]].astype(str).merge(rows, on="row_id", how="left", validate="one_to_one")
    values = out["fractured"].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or values.min() < 0.0 or values.max() > 1.0:
        raise ValueError("invalid submission values")
    return out
PUBLIC_TEST_CSV_SHA256 = {TEST_CSV_SHA256!r}


def resolve_inference_targets(data_dir: Path, test_df: pd.DataFrame) -> tuple[str, list[str], list[Path]]:
    \"\"\"推論対象を決める。全症例が揃えば採点モード、既知の公開版 test.csv で全欠落なら公開コミットモード。\"\"\"
    study_ids = list(dict.fromkeys(test_df["StudyInstanceUID"].astype(str).tolist()))
    test_dir = data_dir / "test_images"
    present = [sid for sid in study_ids if (test_dir / sid).is_dir()]
    if len(present) == len(study_ids):
        return "scoring", study_ids, [test_dir / sid for sid in study_ids]
    if present or _sha256(data_dir / "test.csv") != PUBLIC_TEST_CSV_SHA256:
        missing = sorted(set(study_ids) - set(present))
        raise FileNotFoundError(f"test.csv の症例の DICOM がありません: {{missing[:5]}} ({{len(missing)}} 件)")
    probe_dirs = sorted(p for p in test_dir.iterdir() if p.is_dir())
    if not probe_dirs:
        raise FileNotFoundError(f"公開コミットモードで推論できる test_images がありません: {{test_dir}}")
    return "public_commit", study_ids, probe_dirs
{CORE_END_MARKER}


class _StudyDataset(torch.utils.data.Dataset):
    def __init__(self, study_dirs: list[Path]) -> None:
        self.study_dirs = study_dirs

    def __len__(self) -> int:
        return len(self.study_dirs)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(study_input_tensor(self.study_dirs[idx])[0])


def main() -> None:
    data_dir = next(
        p for p in [Path("/kaggle/input/{COMPETITION_SLUG}"), Path("/kaggle/input/competitions/{COMPETITION_SLUG}")]
        if p.is_dir()
    )
    model_dir = next(
        p for p in [Path("/kaggle/input/{model_dataset.split("/")[-1]}"), Path("/kaggle/input/datasets/{model_dataset}")]
        if p.is_dir()
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "mode:", MODE, "ensemble:", ENSEMBLE_ORDER, "timm:", timm.__version__, flush=True)
    models = load_fold_models(model_dir, device)

    if MODE == "parity":
        cpu_models = load_fold_models(model_dir, torch.device("cpu"))
        report = {{}}
        for sid in PARITY_STUDY_IDS:
            tensor, shas = study_input_tensor(data_dir / "train_images" / sid)
            batch = torch.from_numpy(tensor).unsqueeze(0)
            report[sid] = {{
                "jpeg_sha256": shas,
                "input_sha256": hashlib.sha256(tensor.tobytes()).hexdigest(),
                "logits_cpu_fp32": predict_fold_logits(cpu_models, batch, torch.device("cpu"))[:, 0].tolist(),
                "logits_device": predict_fold_logits(models, batch, device)[:, 0].tolist(),
                "device": str(device),
            }}
            print("parity", sid, flush=True)
        Path("/kaggle/working/parity.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        return

    test_df = pd.read_csv(data_dir / "test.csv")
    sub_df = pd.read_csv(data_dir / "sample_submission.csv")
    target_mode, study_ids, study_dirs = resolve_inference_targets(data_dir, test_df)
    print("target_mode:", target_mode, "n_dirs:", len(study_dirs), flush=True)
    loader = torch.utils.data.DataLoader(
        _StudyDataset(study_dirs),
        batch_size=2, shuffle=False, num_workers=4,
    )
    chunks = []
    for i, batch in enumerate(loader):
        chunks.append(predict_fold_logits(models, batch, device))
        if i % 50 == 0:
            print("batch", i, flush=True)
    fold_logits = np.concatenate(chunks, axis=1)
    probs = ensemble_probabilities(fold_logits)
    if target_mode == "public_commit":
        # 公開版は test.csv と test_images の症例が一致しない（採点時の再実行で隠しテストに差し替わる）。
        # 推論の全経路は test_images の実症例で通したうえで、採点されない仮の提出（0.5）を書く。
        print("public_commit probe probs:", probs.round(4).tolist(), flush=True)
        probs = np.full((len(study_ids), NUM_TARGETS), 0.5, dtype=np.float64)
    out = build_submission(test_df, sub_df, study_ids, probs)
    out.to_csv("/kaggle/working/submission.csv", index=False)
    print("wrote submission.csv", len(out), float(out["fractured"].mean()), flush=True)


if __name__ == "__main__":
    main()
"""


def write_inference_notebook(
    output: Path,
    *,
    cfg: RecipeConfig,
    model_sha256s: dict[str, str],
    model_dataset: str,
    kernel_id: str,
    title: str,
    mode: NotebookMode,
) -> Path:
    """推論 Notebook と `kernel-metadata.json` を書き出して構造検証する。"""
    source = build_inference_source(
        cfg=cfg, model_sha256s=model_sha256s, model_dataset=model_dataset, mode=mode
    )
    spec = NotebookSpec(
        kernel_id=kernel_id,
        title=title,
        competition_sources=(COMPETITION_SLUG,),
        dataset_sources=(WHEEL_DATASET, model_dataset),
        kernel_sources=(DICOM_WHEELS_KERNEL,),
        enable_gpu=True,
        enable_internet=False,
    )
    write_notebook(output, source, spec)
    validate_notebook(output, source, spec)
    return output


def weights_run_of(cv_store: RunStore, run_id: str) -> str:
    """チェックポイントを持つ run を返す（親予測再利用 run は親 run の重みを使う）。"""
    record = cv_store.record(run_id)
    if bool(record.params.get("reuse_parent_predictions", False)):
        parent = parent_run_of(record)
        if (
            record.inputs[f"{parent}/{PARENT_RAW_LOGITS}"]
            != cv_store.record(parent).artifacts[PARENT_RAW_LOGITS]
        ):
            raise ValueError(f"{run_id}: 親 run {parent} の生 logit ハッシュと一致しません")
        return parent
    return run_id


def canonical_model_sha256s(cv_store: RunStore, weights_run: str) -> dict[str, str]:
    """正本 run の封印済み成果物ハッシュと実ファイルを照合し、fold チェックポイントの SHA-256 を返す。"""
    artifacts = cv_store.record(weights_run).artifacts
    out: dict[str, str] = {}
    for f in range(N_FOLDS):
        name = f"model_fold_{f}.pt"
        expected = artifacts[name]
        actual = file_sha256(cv_store.artifact_path(weights_run, name))
        if actual != expected:
            raise ValueError(f"{weights_run}/{name}: 実ファイルが封印ハッシュと一致しません")
        out[name] = expected
    return out


def write_model_dataset(
    output: Path, *, cv_store: RunStore, weights_run: str, dataset_id: str, title: str
) -> dict[str, str]:
    """封印済み fold チェックポイントと provenance を Kaggle Dataset 用ディレクトリへ複製する。"""
    shas = canonical_model_sha256s(cv_store, weights_run)
    output.mkdir(parents=True, exist_ok=False)
    for name, sha in shas.items():
        src = cv_store.artifact_path(weights_run, name)
        for path in (src, provenance_path_for(src)):
            shutil.copy2(path, output / path.name)
        if file_sha256(output / name) != sha:
            raise ValueError(f"複製したチェックポイントが封印ハッシュと一致しません: {name}")
    write_dataset_metadata(output, DatasetSpec(dataset_id, title, ("unknown",)))
    return shas


def load_notebook_core(notebook_path: Path) -> dict[str, Any]:
    """生成済み Notebook の推論コア部（定数・埋め込み関数）をそのまま実行して名前空間を返す。"""
    nb = cast(dict[str, Any], json.loads(notebook_path.read_text(encoding="utf-8")))
    code = [c for c in cast(list[dict[str, Any]], nb["cells"]) if c.get("cell_type") == "code"]
    if len(code) != 1:
        raise ValueError(f"コードセル数が不正です: {len(code)}")
    raw = code[0]["source"]
    src = "".join(cast(list[str], raw)) if isinstance(raw, list) else str(raw)
    if CORE_BEGIN_MARKER not in src or CORE_END_MARKER not in src:
        raise ValueError("推論コアのマーカーがありません")
    header, rest = src.split(CORE_BEGIN_MARKER, 1)
    core = rest.split(CORE_END_MARKER, 1)[0]
    keep = (
        "from __future__",
        "import hashlib",
        "import io",
        "import json",
        "import math",
        "from dataclasses import",
        "from pathlib import",
        "from typing import",
        "EXPECTED_MODEL_SHA256 =",
        "MODE =",
        "PARITY_STUDY_IDS =",
    )
    header_lines = [ln for ln in header.splitlines(keepends=True) if ln.startswith(keep)]
    header_lines.append(inspect.getsource(_nb_sha256))
    # ローカルの同名モジュールと混ざらないよう、独立した名前空間で実行する
    mod = types.ModuleType("rsna065_notebook_core")
    sys.modules[mod.__name__] = mod
    try:
        exec("".join(header_lines).replace("_nb_sha256", "_sha256") + core, mod.__dict__)
    finally:
        sys.modules.pop(mod.__name__, None)
    return mod.__dict__


def _nb_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _max_ratio(actual: object, expected: object, *, rtol: float, atol: float) -> float:
    """許容誤差に対する最大誤差比。形状不一致（broadcasting を含む）・空配列・非有限値は拒否する。"""
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"パリティ比較の形状が一致しません: {a.shape} != {b.shape}")
    if not np.isfinite(a).all():
        raise ValueError("パリティ比較の実測値に非有限値があります")
    if not np.isfinite(b).all():
        raise ValueError("パリティ比較の期待値に非有限値があります")
    ratio = np.abs(a - b) / (atol + rtol * np.abs(b))
    if not np.isfinite(ratio).all():
        raise ValueError("パリティ誤差比に非有限値があります")
    return float(ratio.max())


def _reject_json_constant(name: str) -> object:
    raise ValueError(f"parity JSON に非有限値リテラル {name} があります")


_KAGGLE_PARITY_KEYS = frozenset(
    {"jpeg_sha256", "input_sha256", "logits_cpu_fp32", "logits_device", "device"}
)


def _local_fold_models(
    cv_store: RunStore, weights_run: str, cfg: RecipeConfig
) -> list[CervicalSpineMILModel]:
    shas = canonical_model_sha256s(cv_store, weights_run)
    models: list[CervicalSpineMILModel] = []
    for name, sha in shas.items():
        model = CervicalSpineMILModel(
            backbone=cfg.backbone, pool_mode=cfg.pool_mode, pretrained=False, verify_pinned=False
        )
        load_checkpoint_strict(
            model, cv_store.artifact_path(weights_run, name), expected_sha256=sha
        )
        models.append(model.eval())
    return models


def _local_cache_inputs(
    jpegs_by_study: dict[str, list[bytes]], cfg: RecipeConfig, work: Path
) -> dict[str, np.ndarray]:
    """学習時と同じ tar シャード → `StudySliceDataset`（評価モード）経路で入力テンソルを作る。"""
    entries = [
        (f"{sid}/{idx:03d}.jpg", jpg)
        for sid, jpegs in jpegs_by_study.items()
        for idx, jpg in enumerate(jpegs)
    ]
    write_deterministic_tar(work / "shard_000.tar", entries)
    shard_paths, index = build_tar_offset_index(work, 1)
    df = pd.DataFrame({"StudyInstanceUID": list(jpegs_by_study)})
    ds = StudySliceDataset(
        df,
        shard_paths,
        index,
        cached_num_slices=cfg.cached_num_slices,
        seq_len=cfg.seq_len,
        input_mode=cfg.input_mode,
        is_train=False,
        has_label=False,
    )
    try:
        return {sid: ds[i][0].numpy() for i, sid in enumerate(jpegs_by_study)}
    finally:
        ds.close()


def local_ensemble_probabilities(fold_logits: np.ndarray, cfg: RecipeConfig) -> np.ndarray:
    """ローカル側の後処理（fold sigmoid 平均 → 必要時 K083）。"""
    probs = np.mean([sigmoid_stable(fold_logits[k]) for k in range(fold_logits.shape[0])], axis=0)
    validate_probabilities(probs)
    return apply_k083_weight_calibration(probs) if cfg.calibrate_k083 else probs


def write_synthetic_ct_study(
    study_dir: Path, *, n_slices: int, size: int = 48, seed: int = 0
) -> None:
    """非圧縮 16-bit の合成 CT 症例（ファイル番号順が尾側->頭側・一部非単調）を書く。"""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    rng = np.random.default_rng(seed)
    study_dir.mkdir(parents=True, exist_ok=False)
    zs = [float(i) * 2.5 for i in range(n_slices)]
    zs[3], zs[7] = zs[7], zs[3]  # ファイル番号と Z の非単調を混ぜる
    yy, xx = np.mgrid[0:size, 0:size]
    for fnum, z in enumerate(zs, start=1):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = meta
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.ImagePositionPatient = [0.0, 0.0, z]
        ds.Rows = size
        ds.Columns = size
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleSlope = 1
        ds.RescaleIntercept = -1024
        radius = 8 + (fnum % 9)
        disk = ((yy - size / 2) ** 2 + (xx - size / 2) ** 2) < radius**2
        pixels = rng.integers(800, 1200, size=(size, size)) + disk * (600 + 20 * fnum)
        ds.PixelData = pixels.astype(np.int16).tobytes()
        ds.save_as(study_dir / f"{fnum}.dcm", enforce_file_format=True)


def verify_synthetic_notebook_parity(
    *,
    notebook_path: Path,
    models_dir: Path,
    local_models: Sequence[CervicalSpineMILModel],
    cfg: RecipeConfig,
) -> dict[str, object]:
    """合成 DICOM 症例で、ローカル学習経路と Notebook 推論コアの端到端一致（CPU FP32）を検証する。"""
    nb = load_notebook_core(notebook_path)
    for key, expected in (
        ("BACKBONE", cfg.backbone),
        ("POOL_MODE", cfg.pool_mode),
        ("SEQ_LEN", cfg.seq_len),
        ("INPUT_MODE", cfg.input_mode),
        ("CALIBRATE_K083", cfg.calibrate_k083),
        ("ENSEMBLE_ORDER", ENSEMBLE_ORDER),
    ):
        if nb[key] != expected:
            raise ValueError(f"Notebook の {key} が設定と一致しません: {nb[key]!r} != {expected!r}")
    if nb["SPEC"].to_dict() != cfg.ct_spec().to_dict():
        raise ValueError("Notebook の前処理仕様が設定と一致しません")

    cpu = torch.device("cpu")
    with tempfile.TemporaryDirectory(prefix="rsna065_parity_") as tmp:
        root = Path(tmp)
        study_ids = ["synthetic_a", "synthetic_b"]
        for i, sid in enumerate(study_ids):
            write_synthetic_ct_study(root / sid, n_slices=70 + 13 * i, seed=i)

        local_jpegs = {sid: extract_study_slices(root / sid, cfg.ct_spec())[0] for sid in study_ids}
        (root / "cache").mkdir()
        local_inputs = _local_cache_inputs(local_jpegs, cfg, root / "cache")
        nb_outputs = {sid: nb["study_input_tensor"](root / sid) for sid in study_ids}
        for sid in study_ids:
            nb_tensor, nb_shas = nb_outputs[sid]
            if nb_shas != [hashlib.sha256(j).hexdigest() for j in local_jpegs[sid]]:
                raise ValueError(f"JPEG パリティ不一致: {sid}")
            if not np.array_equal(nb_tensor, local_inputs[sid]):
                raise ValueError(f"入力テンソル パリティ不一致: {sid}")

        batch = np.stack([local_inputs[sid] for sid in study_ids], axis=0)
        local_logits = np.stack([predict_study_logits(m, batch, device=cpu) for m in local_models])
        nb_models = nb["load_fold_models"](models_dir, cpu)
        nb_logits = cast(
            np.ndarray, nb["predict_fold_logits"](nb_models, torch.from_numpy(batch), cpu)
        )
        tol = PARITY_TOLERANCE["same_host_cpu_fp32_logits"]
        logit_ratio = _max_ratio(nb_logits, local_logits, **tol)
        if logit_ratio > 1.0:
            raise ValueError(f"fold logit パリティ不一致: error_ratio={logit_ratio}")

        local_probs = local_ensemble_probabilities(local_logits, cfg)
        nb_probs = cast(np.ndarray, nb["ensemble_probabilities"](nb_logits))
        prob_ratio = _max_ratio(nb_probs, local_probs, **PARITY_TOLERANCE["ensemble_probs"])
        if prob_ratio > 1.0:
            raise ValueError(f"アンサンブル確率パリティ不一致: error_ratio={prob_ratio}")

        test_df = pd.DataFrame(
            [(f"{sid}_{col}", sid, col) for sid in study_ids for col in TARGET_COLUMNS],
            columns=["row_id", "StudyInstanceUID", "prediction_type"],
        )
        sub_df = test_df[["row_id"]].iloc[::-1].assign(fractured=0.5).reset_index(drop=True)
        nb_sub = cast(pd.DataFrame, nb["build_submission"](test_df, sub_df, study_ids, nb_probs))
        local_sub = format_submission_rows(test_df, study_ids, local_probs)
        merged = sub_df[["row_id"]].merge(local_sub, on="row_id", how="left")
        if list(nb_sub["row_id"]) != list(sub_df["row_id"]) or not np.allclose(
            nb_sub["fractured"].to_numpy(), merged["fractured"].to_numpy(), rtol=0.0, atol=1e-9
        ):
            raise ValueError("提出行パリティ不一致")
    return {
        "probe_kind": "synthetic_uncompressed_ct_2_studies",
        "notebook_sha256": file_sha256(notebook_path),
        "n_studies": len(study_ids),
        "n_models": len(local_models),
        "jpeg_and_input_tensor": "exact",
        "max_logit_error_ratio": logit_ratio,
        "max_prob_error_ratio": prob_ratio,
        "tolerance": PARITY_TOLERANCE,
    }


def compare_kaggle_parity(
    *,
    parity_json: Path,
    cache: RegisteredShardCache,
    local_models: Sequence[CervicalSpineMILModel],
    cfg: RecipeConfig,
    study_ids: tuple[str, ...] = PARITY_STUDY_IDS,
    expected_device: Literal["cuda", "cpu"] = "cuda",
) -> dict[str, object]:
    """Kaggle の parity 出力（生 DICOM 起点）を、派生キャッシュ JPEG と学習時 Dataset 経路の logit で照合する。

    ``expected_device`` は ``logits_device`` を出した実行デバイス。本番は CUDA を要求し、
    GPU 不在で CPU にフォールバックした出力を CUDA パリティとして受理しない。
    """
    report = cast(
        dict[str, dict[str, Any]],
        json.loads(parity_json.read_text(encoding="utf-8"), parse_constant=_reject_json_constant),
    )
    if sorted(report) != sorted(study_ids):
        raise ValueError(f"parity 対象症例が一致しません: {sorted(report)}")
    expected_shape = (len(local_models), len(TARGET_COLUMNS))
    for sid in study_ids:
        if frozenset(report[sid]) != _KAGGLE_PARITY_KEYS:
            raise ValueError(f"parity 出力の項目が一致しません: {sid} {sorted(report[sid])}")
        if report[sid]["device"] != expected_device:
            raise ValueError(
                f"parity の実行デバイスが {expected_device} ではありません: {sid} {report[sid]['device']}"
            )
        for key in ("logits_cpu_fp32", "logits_device"):
            shape = np.asarray(report[sid][key], dtype=np.float64).shape
            if shape != expected_shape:
                raise ValueError(
                    f"parity の {key} 形状が {expected_shape} ではありません: {sid} {shape}"
                )
    shard_paths, index = build_tar_offset_index(cache.files_dir, cache.num_shards)
    cached: dict[str, list[bytes]] = {}
    for sid in study_ids:
        jpegs: list[bytes] = []
        for idx in range(cfg.cached_num_slices):
            s_idx, offset, size = index[f"{sid}/{idx:03d}.jpg"]
            with shard_paths[s_idx].open("rb") as fh:
                fh.seek(offset)
                jpegs.append(fh.read(size))
        cached[sid] = jpegs
        kaggle_shas = cast(list[str], report[sid]["jpeg_sha256"])
        if kaggle_shas != [hashlib.sha256(j).hexdigest() for j in jpegs]:
            raise ValueError(f"生 DICOM 再処理 JPEG がキャッシュと一致しません: {sid}")
    with tempfile.TemporaryDirectory(prefix="rsna065_kparity_") as tmp:
        inputs = _local_cache_inputs(cached, cfg, Path(tmp))
    cpu = torch.device("cpu")
    ratios: dict[str, float] = {"cpu_fp32": 0.0, "device": 0.0}
    for sid in study_ids:
        if (
            hashlib.sha256(inputs[sid].astype(np.float32).tobytes()).hexdigest()
            != report[sid]["input_sha256"]
        ):
            raise ValueError(f"入力テンソルが Kaggle 側と一致しません: {sid}")
        local = np.stack(
            [predict_study_logits(m, inputs[sid][None], device=cpu)[0] for m in local_models]
        )
        if local.shape != expected_shape:
            raise ValueError(
                f"ローカル logit の形状が {expected_shape} ではありません: {local.shape}"
            )
        cpu_ratio = _max_ratio(
            report[sid]["logits_cpu_fp32"],
            local,
            **PARITY_TOLERANCE["cross_host_cpu_fp32_logits"],
        )
        dev_ratio = _max_ratio(
            report[sid]["logits_device"],
            local,
            **PARITY_TOLERANCE["kaggle_cuda_fp16_vs_local_cpu_fp32_logits"],
        )
        ratios["cpu_fp32"] = max(ratios["cpu_fp32"], cpu_ratio)
        ratios["device"] = max(ratios["device"], dev_ratio)
    if ratios["cpu_fp32"] > 1.0 or ratios["device"] > 1.0:
        raise ValueError(f"Kaggle 実 DICOM パリティ不一致: {ratios}")
    return {
        "probe_kind": "kaggle_raw_dicom_train_studies",
        "parity_json_sha256": file_sha256(parity_json),
        "studies": list(study_ids),
        "jpeg_vs_cache": "exact",
        "input_tensor": "exact",
        "max_cpu_fp32_error_ratio": ratios["cpu_fp32"],
        "max_device_error_ratio": ratios["device"],
        "device": expected_device,
        "logits_shape": list(expected_shape),
        "tolerance": PARITY_TOLERANCE,
    }


def load_cache(cfg: RecipeConfig) -> RegisteredShardCache:
    spec = cfg.ct_spec()
    runtime = cast(
        dict[str, str],
        json.loads((STORE_ROOT / f"{spec.cache_id()}_runtime.json").read_text(encoding="utf-8")),
    )
    return verify_registered_shard_cache(
        store_root=STORE_ROOT, num_shards=16, spec=spec, remote_runtime=runtime
    )


def _slug(run_id: str) -> str:
    return run_id.lower().replace("_", "-")


def prepare_pipeline_submission(run_id: str, out_root: Path) -> dict[str, object]:
    """P3 提出パイプライン確認用: 封印済み run の重みで submit / parity Notebook とモデル Dataset を作る。"""
    cv_store = RunStore(COMPETITION_DIR)
    cfg = resolve_recipe(str(cv_store.record(run_id).params["recipe"]))
    weights_run = weights_run_of(cv_store, run_id)
    dataset_id = f"shion5/kumite-rsna-cspine-065-models-{_slug(weights_run)}"
    models_dir = out_root / f"models_{_slug(weights_run)}"
    if models_dir.exists():
        shas = canonical_model_sha256s(cv_store, weights_run)
        for name, sha in shas.items():
            if file_sha256(models_dir / name) != sha:
                raise ValueError(f"既存のモデル Dataset が封印ハッシュと一致しません: {name}")
    else:
        shas = write_model_dataset(
            models_dir,
            cv_store=cv_store,
            weights_run=weights_run,
            dataset_id=dataset_id,
            title=f"Kumite RSNA CSpine 065 Models {weights_run}",
        )
    notebooks: dict[str, str] = {}
    modes: tuple[NotebookMode, ...] = ("submit", "parity")
    for mode in modes:
        nb_dir = out_root / f"{mode}_{_slug(run_id)}"
        write_inference_notebook(
            nb_dir,
            cfg=cfg,
            model_sha256s=shas,
            model_dataset=dataset_id,
            kernel_id=f"shion5/kumite-rsna-cspine-065-{mode}-{_slug(run_id)}",
            title=f"Kumite RSNA CSpine 065 {mode.capitalize()} {run_id}",
            mode=mode,
        )
        notebooks[mode] = str(nb_dir)
    parity = verify_synthetic_notebook_parity(
        notebook_path=out_root / f"submit_{_slug(run_id)}" / "submit.ipynb",
        models_dir=models_dir,
        local_models=_local_fold_models(cv_store, weights_run, cfg),
        cfg=cfg,
    )
    return {
        "run_id": run_id,
        "weights_run": weights_run,
        "model_dataset": dataset_id,
        "models_dir": str(models_dir),
        "notebooks": notebooks,
        "synthetic_parity": parity,
    }


EXPORT_CODE_FILES: tuple[str, ...] = (
    "competitions/065-rsna-2022-cervical-spine-fracture-detection/src/export.py",
    "competitions/065-rsna-2022-cervical-spine-fracture-detection/src/final_selection.py",
)
EXPORT_NOTEBOOK = "submit.ipynb"
EXPORT_KERNEL_META = "kernel-metadata.json"
EXPORT_DATASET_META = "dataset-metadata.json"
EXPORT_PARITY = "synthetic_parity.json"


def export_artifact_contract(cv_contract: ArtifactContract) -> ArtifactContract:
    """正式 export の成果物契約（CV のチェックポイント規則を流用し、Notebook・メタデータを追加）。"""
    rules: dict[str, ArtifactRule] = {
        name: rule for name, rule in cv_contract.rules.items() if name.startswith("model_fold_")
    }
    roles: dict[str, ArtifactRole] = {
        name: role for name, role in cv_contract.normalized_roles().items() if name in rules
    }
    rules[EXPORT_NOTEBOOK] = JsonSchema(required_keys=("cells", "nbformat"), root_type="object")
    rules[EXPORT_KERNEL_META] = JsonSchema(
        required_keys=("id", "title", "code_file", "dataset_sources"), root_type="object"
    )
    rules[EXPORT_DATASET_META] = JsonSchema(required_keys=("id", "title", "licenses"))
    rules[EXPORT_PARITY] = JsonSchema(
        required_keys=("probe_kind", "notebook_sha256", "max_logit_error_ratio")
    )
    for name in (EXPORT_NOTEBOOK, EXPORT_KERNEL_META, EXPORT_DATASET_META, EXPORT_PARITY):
        roles[name] = "other"
    return ArtifactContract(rules=rules, roles=roles, allow_extra=False)


def publish_official_export(export_id: str) -> Path:
    """最終採用記録に結合した勝者の推論 Notebook・モデルを `publish_export` で公開し、監査する。"""
    from final_selection import RECEIPTS, default_assess, final_decision, phase_plan

    cv_store = RunStore(COMPETITION_DIR)
    assess = default_assess(cv_store)
    decision = final_decision(cv_store, assess)
    winner = decision.final_winner
    cfg = resolve_recipe(str(cv_store.record(winner).params["recipe"]))
    weights_run = weights_run_of(cv_store, winner)
    shas = canonical_model_sha256s(cv_store, weights_run)

    tables = load_verified_tables()
    fold_ids, splits, split_hash = build_study_folds(tables.train)
    cache = load_cache(cfg)
    _, pretrained_spec = resolve_and_verify_pretrained_weights(cfg.backbone)
    execution = build_execution_contract(
        cfg=cfg,
        tables=tables,
        split_hash=split_hash,
        cache=cache,
        pretrained_spec_dict=pretrained_spec.to_dict(),
    )
    source = build_cv_source_spec(cfg=cfg, execution=execution)
    contract = export_artifact_contract(
        build_cv_artifact_contract(n_studies=len(tables.train), has_checkpoints=True)
    )
    dataset_id = f"shion5/kumite-rsna-cspine-065-models-{_slug(weights_run)}"
    kernel_id = f"shion5/kumite-rsna-cspine-065-submit-{_slug(export_id)}"

    def write(stage: Path, record: Any) -> None:
        if record.run_id != winner:
            raise ValueError(f"選定 run 不一致: {record.run_id} != {winner}")
        for name, sha in shas.items():
            src = cv_store.artifact_path(weights_run, name)
            for path in (src, provenance_path_for(src)):
                shutil.copy2(path, stage / path.name)
            if file_sha256(stage / name) != sha:
                raise ValueError(f"export のチェックポイントが封印ハッシュと一致しません: {name}")
        write_dataset_metadata(
            stage,
            DatasetSpec(dataset_id, f"Kumite RSNA CSpine 065 Models {weights_run}", ("unknown",)),
        )
        nb_dir = stage / "_nb"
        write_inference_notebook(
            nb_dir,
            cfg=cfg,
            model_sha256s=shas,
            model_dataset=dataset_id,
            kernel_id=kernel_id,
            title=f"Kumite RSNA CSpine 065 Submit {winner} ({export_id})",
            mode="submit",
        )
        for name in (EXPORT_NOTEBOOK, EXPORT_KERNEL_META):
            (nb_dir / name).replace(stage / name)
        nb_dir.rmdir()
        parity = verify_synthetic_notebook_parity(
            notebook_path=stage / EXPORT_NOTEBOOK,
            models_dir=stage,
            local_models=_local_fold_models_from_dir(stage, shas, cfg),
            cfg=cfg,
        )
        (stage / EXPORT_PARITY).write_text(
            json.dumps(parity, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    def check_outputs(stage: Path, rec: CheckRecorder) -> None:
        exported = _local_fold_models_from_dir(stage, shas, cfg)
        rec.run(
            "external_assets",
            kind="asset",
            boundary="prepare",
            subject_hashes={"data_hash": tables.data_hash},
            subject_paths={"train.csv": DATA_DIR / "train.csv"},
            check=lambda: verify_pinned_asset(DATA_DIR, tables.pinned_assets),
        )
        export_cache = verify_registered_shard_cache(
            store_root=STORE_ROOT,
            num_shards=cache.num_shards,
            spec=cfg.ct_spec(),
            remote_runtime=_runtime_json(cfg),
            recorder=rec,
        )
        record_derived_cache_check(rec, export_cache, tables.data_hash)
        rec.run(
            "study_group_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": tables.data_hash, "split_hash": split_hash},
            check=lambda: validate_study_folds(tables.train, fold_ids, splits),
        )
        manifest = {"manifest_sha256": str(cache.receipt["manifest_sha256"])}
        rec.run(
            "derived_study_coverage_complete",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": tables.data_hash, **manifest},
            check=lambda: _check_cache_coverage(cache, tables, cfg),
        )
        rec.run(
            "slice_order_deterministic",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": tables.data_hash, **manifest},
            check=lambda: audit_cache_slice_metadata(
                cache.files_dir,
                cache.num_shards,
                tables.train["StudyInstanceUID"].astype(str).tolist(),
                cfg.ct_spec(),
            ),
        )
        rec.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_hashes={
                "data_hash": tables.data_hash,
                "pretrained_sha256": pretrained_spec.sha256,
            },
            subject_paths={name: stage / name for name in shas},
            check=lambda: {"n_models": len(exported), "weights_run": weights_run},
        )
        nb = load_notebook_core(stage / EXPORT_NOTEBOOK)
        probe_logits, nb_logits, local_probs = _synthetic_probe_outputs(nb, stage, exported, cfg)
        rec.verify_parity(
            "execution_path_parity",
            boundary="export_reload",
            left=nb_logits,
            right=probe_logits,
            left_label="notebook_core_raw_dicom_path",
            right_label="local_cache_dataset_path",
            rtol=PARITY_TOLERANCE["same_host_cpu_fp32_logits"]["rtol"],
            atol=PARITY_TOLERANCE["same_host_cpu_fp32_logits"]["atol"],
            subject_hashes={"data_hash": tables.data_hash},
            subject_paths={EXPORT_NOTEBOOK: stage / EXPORT_NOTEBOOK},
        )
        rec.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": tables.data_hash,
                "probe_logits": array_sha256(probe_logits),
            },
            check=lambda: validate_raw_logits(probe_logits.reshape(-1, len(TARGET_COLUMNS))),
        )
        rec.run(
            "raw_logit_finite",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": tables.data_hash,
                "notebook_logits": array_sha256(nb_logits),
            },
            check=lambda: validate_raw_logits(nb_logits.reshape(-1, len(TARGET_COLUMNS))),
        )
        rec.run(
            "probability_bounded",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": tables.data_hash, "probs": array_sha256(local_probs)},
            check=lambda: validate_probabilities(local_probs),
        )
        rec.run(
            "submission_id_alignment",
            kind="invariant",
            boundary="export_reload",
            subject_hashes={
                "data_hash": tables.data_hash,
                "test_csv_sha256": tables.pinned_assets.files["test.csv"],
                "sample_sub_sha256": tables.pinned_assets.files["sample_submission.csv"],
            },
            subject_paths={EXPORT_NOTEBOOK: stage / EXPORT_NOTEBOOK},
            check=lambda: _check_notebook_submission_alignment(nb, tables),
        )

    plan = phase_plan(decision.adopted_phase)
    receipt = COMPETITION_DIR / RECEIPTS[decision.adopted_phase]
    out = publish_export(
        cv_store,
        export_id,
        plan=plan,
        receipt=receipt,
        assess=assess,
        source=source,
        write=write,
        required_outputs=(
            *shas,
            EXPORT_NOTEBOOK,
            EXPORT_KERNEL_META,
            EXPORT_DATASET_META,
            EXPORT_PARITY,
        ),
        validate_outputs=lambda _: None,
        export_files=EXPORT_CODE_FILES,
        check_outputs=check_outputs,
        artifact_contract=contract,
    )
    audit_official_export(export_id)
    return out


def audit_official_export(export_id: str) -> dict[str, object]:
    """公開済み export を、独立に再検証した最終採用記録・選定・成果物契約と結合して監査する。"""
    from final_selection import default_assess, final_decision

    cv_store = RunStore(COMPETITION_DIR)
    decision = final_decision(cv_store, default_assess(cv_store))
    tables = load_verified_tables()
    contract = export_artifact_contract(
        build_cv_artifact_contract(n_studies=len(tables.train), has_checkpoints=True)
    )
    export_store = RunStore(COMPETITION_DIR / "outputs" / "exports")
    report = audit_export(
        export_store,
        export_id,
        artifact_contract=contract,
        expected_selection=decision.adopted_selection,
    )
    record = report.record
    if f"cv:{decision.final_winner}/cv_evidence.json" not in record.inputs:
        raise ValueError(f"export の依存に最終勝者 {decision.final_winner} の CV 証跡がありません")
    # 正本 run の封印チェックポイントと、export の記録・実ファイル・Notebook 埋め込みハッシュを直接照合する
    weights_run = weights_run_of(cv_store, decision.final_winner)
    canonical = canonical_model_sha256s(cv_store, weights_run)
    for name, sha in canonical.items():
        if record.artifacts.get(name) != sha:
            raise ValueError(f"export 記録の {name} が正本 {weights_run} と一致しません")
        if file_sha256(export_store.artifact_path(export_id, name)) != sha:
            raise ValueError(f"export の {name} 実ファイルが正本 {weights_run} と一致しません")
    notebook = export_store.artifact_path(export_id, EXPORT_NOTEBOOK)
    if load_notebook_core(notebook)["EXPECTED_MODEL_SHA256"] != canonical:
        raise ValueError("Notebook に埋め込んだモデルハッシュが正本チェックポイントと一致しません")
    return {
        "export_id": export_id,
        "final_winner": decision.final_winner,
        "adopted_phase": decision.adopted_phase,
        "weights_run": weights_run,
        "canonical_model_sha256": canonical,
        "level": report.level,
        "artifacts": dict(sorted(record.artifacts.items())),
    }


def _runtime_json(cfg: RecipeConfig) -> dict[str, str]:
    path = STORE_ROOT / f"{cfg.ct_spec().cache_id()}_runtime.json"
    return cast(dict[str, str], json.loads(path.read_text(encoding="utf-8")))


def _check_cache_coverage(
    cache: RegisteredShardCache, tables: Any, cfg: RecipeConfig
) -> dict[str, int]:
    _, index = build_tar_offset_index(cache.files_dir, cache.num_shards)
    study_ids = tables.train["StudyInstanceUID"].astype(str).tolist()
    missing = sum(
        key not in index
        for sid in study_ids
        for key in (
            f"{sid}/meta.json",
            *(f"{sid}/{i:03d}.jpg" for i in range(cfg.cached_num_slices)),
        )
    )
    if missing:
        raise ValueError(f"シャード索引に欠落エントリがあります: {missing} 件")
    return {"studies": len(study_ids), "slices_per_study": cfg.cached_num_slices}


def _local_fold_models_from_dir(
    models_dir: Path, shas: dict[str, str], cfg: RecipeConfig
) -> list[CervicalSpineMILModel]:
    models: list[CervicalSpineMILModel] = []
    for name, sha in shas.items():
        model = CervicalSpineMILModel(
            backbone=cfg.backbone, pool_mode=cfg.pool_mode, pretrained=False, verify_pinned=False
        )
        load_checkpoint_strict(model, models_dir / name, expected_sha256=sha)
        models.append(model.eval())
    return models


def _synthetic_probe_outputs(
    nb: dict[str, Any],
    models_dir: Path,
    local_models: Sequence[CervicalSpineMILModel],
    cfg: RecipeConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """合成症例 1 件で (ローカル logit, Notebook logit, ローカル後処理確率) を返す。"""
    cpu = torch.device("cpu")
    with tempfile.TemporaryDirectory(prefix="rsna065_probe_") as tmp:
        root = Path(tmp)
        write_synthetic_ct_study(root / "probe", n_slices=77, seed=11)
        jpegs = {"probe": extract_study_slices(root / "probe", cfg.ct_spec())[0]}
        (root / "cache").mkdir()
        batch = _local_cache_inputs(jpegs, cfg, root / "cache")["probe"][None]
        tensor, _ = nb["study_input_tensor"](root / "probe")
    local = np.stack([predict_study_logits(m, batch, device=cpu) for m in local_models])
    nb_logits = np.asarray(
        nb["predict_fold_logits"](
            nb["load_fold_models"](models_dir, cpu), torch.from_numpy(tensor)[None], cpu
        ),
        dtype=np.float64,
    )
    return local, nb_logits, local_ensemble_probabilities(local, cfg)


def _check_notebook_submission_alignment(nb: dict[str, Any], tables: Any) -> dict[str, int]:
    """Notebook の提出整形を正本 test.csv / sample_submission.csv で実行し row_id 集合を照合する。"""
    study_ids = list(dict.fromkeys(tables.test["StudyInstanceUID"].astype(str).tolist()))
    probs = np.full((len(study_ids), len(TARGET_COLUMNS)), 0.5, dtype=np.float64)
    out = cast(
        pd.DataFrame,
        nb["build_submission"](tables.test, tables.sample_submission, study_ids, probs),
    )
    if list(out["row_id"]) != tables.sample_submission["row_id"].astype(str).tolist():
        raise ValueError("Notebook 提出行が sample_submission の row_id 順と一致しません")
    return {"rows": len(out), "studies": len(study_ids)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_pipe = sub.add_parser(
        "pipeline", help="P3 提出パイプライン確認用 Notebook・モデル Dataset を生成"
    )
    p_pipe.add_argument("--run-id", required=True)
    p_par = sub.add_parser("kaggle-parity", help="Kaggle parity 出力を派生キャッシュ経路と照合")
    p_par.add_argument("--run-id", required=True)
    p_par.add_argument("--parity-json", type=Path, required=True)
    p_off = sub.add_parser("official", help="最終採用記録に結合した正式 export を公開・監査")
    p_off.add_argument("--export-id", required=True)
    p_aud = sub.add_parser("audit", help="公開済み正式 export を監査")
    p_aud.add_argument("--export-id", required=True)
    args = parser.parse_args(argv)
    out_root = OUTPUTS_DIR / "submissions"
    if args.cmd == "audit":
        result = audit_official_export(args.export_id)
    elif args.cmd == "official":
        out = publish_official_export(args.export_id)
        result = {"export_id": args.export_id, "path": str(out)}
    elif args.cmd == "pipeline":
        result = prepare_pipeline_submission(args.run_id, out_root)
    else:
        cv_store = RunStore(COMPETITION_DIR)
        cfg = resolve_recipe(str(cv_store.record(args.run_id).params["recipe"]))
        result = compare_kaggle_parity(
            parity_json=args.parity_json,
            cache=load_cache(cfg),
            local_models=_local_fold_models(cv_store, weights_run_of(cv_store, args.run_id), cfg),
            cfg=cfg,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
