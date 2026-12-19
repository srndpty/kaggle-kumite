"""#064 最終選定証跡に結合された Kaggle 提出 Notebook 生成・監査・パリティ検証 CLI。

- 勝者 run ID は `verify_final_selection()` の結果からのみ導出する（任意 `--run-id` 不可）。
- 重み提供元 run（例: `P6B` の親 `P6A`）は `cv_evidence.json["record"]["inputs"]` から導出し、
  各 `fold_0..4.pt` の SHA-256 を正本 `cv_evidence.json["artifacts"]` と厳密照合する。
- 生成される提出 Notebook 内では、5 fold 平均前に各モデル単体の生確率を検査し、
  `test.csv` の `(patient_id, image_id)` 重複・`sample_submission.csv` の重複・
  `prediction_id` の欠損と余剰をすべて拒否する。
- 集約順序は `model_mean_then_breast_agg`（$\\max_j \\frac{1}{K}\\sum_k p_{kj}$ 等）を明示固定する。
- 共通 DICOM プローブに対する端到端パリティ（DICOM → JPEG → Tensor → ロジット/確率 → 集約 → 提出行）
  を `verify_dicom_export_parity()` で検証する。
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import io
import json
import math
import os
import shutil
import sys
import tempfile
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import torch
from dicom_prep import (
    PREP_SPEC_VERSION,
    DicomPrepSpec,
    crop_breast_region,
    decode_dicom_to_u8,
    dicom_to_jpeg_bytes,
    normalize_mammogram_array,
)
from experiment import (
    RECIPES,
    build_p4_plan,
    build_p6_plan,
    make_assess_oof,
    validate_pt_checkpoint,
)
from final_selection import (
    FINAL_SELECTION_FILE,
    P4_RECEIPT_REL,
    P6_RECEIPT_REL,
    FinalSelectionDecision,
    verify_final_selection,
)
from folds import N_SPLITS, SPLIT_SEED, make_patient_folds
from inputs import (
    COMPETITION_DIR,
    COMPETITION_SLUG,
    DATA_DIR,
    OUTPUTS_DIR,
    load_verified_tables,
)
from metric import aggregate_strict_prediction_id, validate_probabilities
from models import build_classifier, load_checkpoint_strict
from PIL import Image
from preprocess_kernel import (
    DICOM_WHEELS_KERNEL,
    PINNED_DICOM_WHEELS,
    PINNED_KUMITE_WHEEL,
    WHEEL_DATASET,
)
from torchvision import transforms

from kumite.contracts import (
    ArtifactContract,
    ArtifactRole,
    ArtifactRule,
    JsonSchema,
    ValidatorContract,
)
from kumite.kaggle_assets import DatasetSpec, write_dataset_metadata
from kumite.kaggle_notebook import NotebookSpec, validate_notebook, write_notebook
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.quality_gates import (
    CV_EVIDENCE,
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    audit_export,
    publish_export,
)
from kumite.runs import RunStore

AGGREGATION_ORDER: Literal["model_mean_then_breast_agg"] = "model_mean_then_breast_agg"
STAGED_EXPORT_EVIDENCE = "export_evidence.json"
CORE_BEGIN_MARKER = "# --- BEGIN_INFERENCE_CORE ---"
CORE_END_MARKER = "# --- END_INFERENCE_CORE ---"

REQUIRED_EXPORT_FILES: frozenset[str] = frozenset(
    {
        "models/dataset-metadata.json",
        "notebook/submit.ipynb",
        "notebook/kernel-metadata.json",
        *(f"models/fold_{f}.pt" for f in range(N_SPLITS)),
    }
)

EXPORT_CODE_FILES: tuple[str, ...] = (
    "competitions/064-rsna-breast-cancer-detection/src/dicom_prep.py",
    "competitions/064-rsna-breast-cancer-detection/src/experiment.py",
    "competitions/064-rsna-breast-cancer-detection/src/export.py",
    "competitions/064-rsna-breast-cancer-detection/src/final_selection.py",
    "competitions/064-rsna-breast-cancer-detection/src/metric.py",
    "competitions/064-rsna-breast-cancer-detection/src/models.py",
    "competitions/064-rsna-breast-cancer-detection/src/preprocess_kernel.py",
)

# 実行経路パリティの許容誤差契約（単一ソース: verify_dicom_export_parity / audit_staged_export / 証跡が共通参照）
PARITY_TOLERANCE_SPEC: dict[str, dict[str, Any]] = {
    "jpeg_bytes": {
        "mode": "exact_sha256",
        "rationale": "同一 DICOM・同一 DicomPrepSpec は決定論的",
    },
    "normalized_tensor": {
        "rtol": 0.0,
        "atol": 0.0,
        "rationale": "同一 Pillow JPEG と ImageNet 正規化",
    },
    "cpu_fp32": {
        "logits": {"rtol": 1e-5, "atol": 1e-6},
        "probs": {"rtol": 1e-5, "atol": 1e-6},
        "avg_img_probs": {"rtol": 1e-5, "atol": 1e-6},
        "breast_agg": {"rtol": 0.0, "atol": 1e-6},
        "submission_rows": {"rtol": 0.0, "atol": 1e-6},
        "rationale": "CPU FP32 推論。ローカルは NumPy float64 加算、Notebook は Torch float32 加算のため 1e-6 を許容",
    },
    "cuda_bf16_vs_fp16": {
        "logits": {"rtol": 2e-2, "atol": 5e-2},
        "probs": {"rtol": 2e-2, "atol": 5e-3},
        "avg_img_probs": {"rtol": 2e-2, "atol": 5e-3},
        "breast_agg": {"rtol": 2e-2, "atol": 5e-3},
        "submission_rows": {"rtol": 2e-2, "atol": 5e-3},
        "rationale": "ローカル RTX 4090 (BF16) と Kaggle GPU (FP16) の混合精度丸め差",
    },
}

SYNTHETIC_PROBE_KIND = "synthetic_uncompressed_monochrome1_2"
ALLOWED_PROBE_KINDS: frozenset[str] = frozenset({SYNTHETIC_PROBE_KIND, "real_dicom"})
SYNTHETIC_PROBE_N_IMAGES = 3
SYNTHETIC_PROBE_N_BREASTS = 2

SYNTHETIC_PROBE_NOTE = (
    "ローカルには生 DICOM を保持しないため（方式A）、実 DICOM の圧縮デコードは Kaggle 前処理"
    "スモークテスト（12 枚: JPEG 2000 Lossless / JPEG Lossless Process 14）で検証済み。"
    "本パリティは非圧縮合成 12-bit MONOCHROME1/2 プローブ（3 枚・2 乳房）を使用。"
)


def compute_parity_error(
    actual: np.ndarray, expected: np.ndarray, *, rtol: float, atol: float
) -> tuple[float, float]:
    """`np.allclose` と同値な相対・絶対許容誤差に対する `(max_abs_diff, max_error_ratio)` を返す。

    `allowed = atol + rtol * |expected|` とし、`max_error_ratio <= 1.0` を実行時・監査時の
    統一合格条件とする。`expected == 0` かつ `atol == 0` の場合もゼロ除算せず扱う。
    """
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    diff = np.abs(a - e)
    allowed = atol + rtol * np.abs(e)
    max_abs_diff = float(np.max(diff))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(allowed > 0.0, diff / allowed, np.where(diff == 0.0, 0.0, np.inf))
    return max_abs_diff, float(np.max(ratio))


def derive_tolerance_profile(device: str, local_amp_dtype: str, export_amp_dtype: str) -> str:
    """`device` と AMP dtype の組から期待される `tolerance_profile` を導出する（矛盾時は拒否）。"""
    if device == "cpu":
        if local_amp_dtype != "torch.float32" or export_amp_dtype != "torch.float32":
            raise ValueError(
                f"CPU パリティで非 FP32 dtype が指定されています: "
                f"local={local_amp_dtype!r}, export={export_amp_dtype!r}"
            )
        return "cpu_fp32"
    if device == "cuda" or device.startswith("cuda:"):
        if (
            local_amp_dtype in ("torch.bfloat16", "torch.float32")
            and export_amp_dtype == "torch.float16"
        ):
            return "cuda_bf16_vs_fp16"
        raise ValueError(
            f"CUDA パリティの dtype 組合せが不正です: "
            f"local={local_amp_dtype!r}, export={export_amp_dtype!r}"
        )
    raise ValueError(f"未対応の device です: {device!r}")


def derive_weights_run(cv_store: RunStore, winner_id: str) -> tuple[str, dict[str, str], str, str]:
    """勝者 CV の `cv_evidence.json` から重み提供元 run と正本 `fold_*.pt` SHA-256 を導出・照合する。

    Returns:
        `(weights_run_id, canonical_model_sha256s, winner_ev_sha256, weights_ev_sha256)`
    """
    w_ev_path = cv_store.runs_dir / winner_id / CV_EVIDENCE
    if not w_ev_path.is_file():
        raise FileNotFoundError(f"勝者 CV 証跡が見つかりません: {w_ev_path}")
    w_ev = cast(dict[str, Any], json.loads(w_ev_path.read_text(encoding="utf-8")))
    w_ev_sha = file_sha256(w_ev_path)
    w_inputs = cast(dict[str, str], (w_ev.get("record") or {}).get("inputs") or {})
    w_artifacts = cast(dict[str, str], w_ev.get("artifacts") or {})

    # 親 run の oof_image.npy を再利用している場合は依存証跡から親を特定する
    parent_entries = [(k, v) for k, v in w_inputs.items() if k.endswith("/oof_image.npy")]
    if len(parent_entries) > 1:
        raise ValueError(f"{winner_id}: 複数の親 oof_image.npy 入力が存在します: {parent_entries}")
    if parent_entries:
        rel_key, expected_parent_oof_sha = parent_entries[0]
        weights_run = rel_key.split("/", 1)[0]
        p_ev_path = cv_store.runs_dir / weights_run / CV_EVIDENCE
        if not p_ev_path.is_file():
            raise FileNotFoundError(f"親 CV 証跡が見つかりません: {p_ev_path}")
        p_ev = cast(dict[str, Any], json.loads(p_ev_path.read_text(encoding="utf-8")))
        p_artifacts = cast(dict[str, str], p_ev.get("artifacts") or {})
        if p_artifacts.get("oof_image.npy") != expected_parent_oof_sha:
            raise ValueError(
                f"親 run ({weights_run}) の oof_image.npy SHA-256 が依存証跡と一致しません"
            )
        if w_artifacts.get("oof_image.npy") != expected_parent_oof_sha:
            raise ValueError(
                f"勝者 run ({winner_id}) の oof_image.npy SHA-256 が親依存証跡と一致しません"
            )
        weights_ev_sha = file_sha256(p_ev_path)
        target_artifacts = p_artifacts
    else:
        weights_run = winner_id
        weights_ev_sha = w_ev_sha
        target_artifacts = w_artifacts

    canonical_shas: dict[str, str] = {}
    for f in range(N_SPLITS):
        name = f"fold_{f}.pt"
        if name not in target_artifacts:
            raise ValueError(f"{weights_run}: 正本 CV 証跡に {name} が封印されていません")
        expected_sha = target_artifacts[name]
        ckpt_path = cv_store.runs_dir / weights_run / name
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"{weights_run}/{name}: チェックポイントが見つかりません")
        actual_sha = file_sha256(ckpt_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"{weights_run}/{name}: 実ファイル SHA-256 が正本 CV 証跡と一致しません "
                f"(actual={actual_sha}, expected={expected_sha})"
            )
        canonical_shas[name] = expected_sha
    return weights_run, canonical_shas, w_ev_sha, weights_ev_sha


def build_inference_source(
    *,
    backbone: str,
    spec: DicomPrepSpec,
    aggregation: str,
    threshold: float | None,
    model_dataset: str,
    model_sha256s: dict[str, str],
) -> str:
    spec_json = json.dumps(spec.to_dict(), sort_keys=True, allow_nan=False)
    kumite_json = json.dumps(dict(PINNED_KUMITE_WHEEL), sort_keys=True, allow_nan=False)
    dicom_json = json.dumps(
        dict(sorted(PINNED_DICOM_WHEELS.items())), sort_keys=True, allow_nan=False
    )
    model_sha_json = json.dumps(
        dict(sorted(model_sha256s.items())), sort_keys=True, allow_nan=False
    )
    return f"""from __future__ import annotations

import hashlib
import io
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from collections.abc import Sequence
from pathlib import Path

EXPECTED_KUMITE_WHEEL = json.loads({kumite_json!r})
EXPECTED_DICOM_WHEELS = json.loads({dicom_json!r})
EXPECTED_MODEL_SHA256 = json.loads({model_sha_json!r})
AGGREGATION_ORDER = {AGGREGATION_ORDER!r}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _resolve_pinned_wheels(dirs: list[Path], expected: dict[str, str]) -> list[Path]:
    found_dir = next((d for d in dirs if d.is_dir() and list(d.glob("*.whl"))), None)
    if found_dir is None:
        raise FileNotFoundError(f"wheel dir not found: {{dirs}}")
    actual = {{p.name: p for p in sorted(found_dir.glob("*.whl"))}}
    if set(actual.keys()) != set(expected.keys()):
        raise ValueError(f"wheel mismatch: {{sorted(actual)}} vs {{sorted(expected)}}")
    out = []
    for name in sorted(expected):
        p = actual[name]
        if _sha256(p) != expected[name]:
            raise ValueError(f"wheel sha256 mismatch: {{name}}")
        out.append(p)
    return out


w_path = _resolve_pinned_wheels(
    [
        Path("/kaggle/input/{WHEEL_DATASET.split("/")[-1]}"),
        Path("/kaggle/input/datasets/{WHEEL_DATASET}"),
    ],
    {{EXPECTED_KUMITE_WHEEL["filename"]: EXPECTED_KUMITE_WHEEL["sha256"]}},
)[0]
sys.path.insert(0, str(w_path))

d_wheels = _resolve_pinned_wheels(
    [
        Path("/kaggle/input/{DICOM_WHEELS_KERNEL.split("/")[-1]}"),
        Path("/kaggle/input/notebooks/{DICOM_WHEELS_KERNEL}"),
    ],
    EXPECTED_DICOM_WHEELS,
)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", *[str(p) for p in d_wheels]],
    check=True,
)

{CORE_BEGIN_MARKER}
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from pydicom import dcmread
from pydicom.pixels.processing import apply_voi_lut
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from kumite.image_prep import ImagePrepSpec, resize_image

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
BACKBONE = {backbone!r}
AGGREGATION = {aggregation!r}
THRESHOLD = {threshold!r}


def _validate_test_and_submission_tables(test_df: pd.DataFrame, sub_df: pd.DataFrame) -> None:
    req_test = {{"patient_id", "image_id", "prediction_id"}}
    if not req_test.issubset(test_df.columns):
        raise ValueError(f"test.csv missing columns: {{sorted(req_test - set(test_df.columns))}}")
    if test_df.duplicated(subset=["patient_id", "image_id"]).any():
        raise ValueError("duplicate (patient_id, image_id) in test.csv")
    if "laterality" in test_df.columns:
        expected_pid = test_df["patient_id"].astype(str) + "_" + test_df["laterality"].astype(str)
        if not (test_df["prediction_id"].astype(str) == expected_pid).all():
            raise ValueError("test.csv prediction_id does not match patient_id_laterality")
    if list(sub_df.columns) != ["prediction_id", "cancer"]:
        raise ValueError(f"sample_submission.csv invalid columns: {{list(sub_df.columns)}}")
    if sub_df["prediction_id"].astype(str).duplicated().any():
        raise ValueError("duplicate prediction_id in sample_submission.csv")


def _aggregate_and_align(test_df: pd.DataFrame, sub_df: pd.DataFrame, img_probs: np.ndarray) -> pd.DataFrame:
    if len(img_probs) != len(test_df):
        raise ValueError(f"prediction count mismatch: {{len(img_probs)}} != {{len(test_df)}}")
    if not np.isfinite(img_probs).all() or (img_probs < 0.0).any() or (img_probs > 1.0).any():
        raise ValueError("invalid averaged image probabilities")
    frame = pd.DataFrame({{"prediction_id": test_df["prediction_id"].astype(str), "cancer": img_probs}})
    grouped = frame.groupby("prediction_id", sort=True)["cancer"]
    if AGGREGATION == "mean":
        agg = grouped.mean()
    elif AGGREGATION == "max":
        agg = grouped.max()
    else:
        raise ValueError(f"unsupported aggregation: {{AGGREGATION!r}}")
    if THRESHOLD is not None:
        agg = (agg >= float(THRESHOLD)).astype(np.float64)

    expected_ids = set(sub_df["prediction_id"].astype(str).tolist())
    actual_ids = set(agg.index.astype(str).tolist())
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)[:5]
        extra = sorted(actual_ids - expected_ids)[:5]
        raise ValueError(f"prediction_id set mismatch: missing={{missing}}, extra={{extra}}")

    out = sub_df[["prediction_id"]].copy()
    out["cancer"] = out["prediction_id"].astype(str).map(agg).astype(np.float64)
    if out["cancer"].isna().any() or not np.isfinite(out["cancer"].to_numpy()).all():
        raise ValueError("invalid prediction values in submission")
    return out


class TestDicomDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir: Path) -> None:
        self.paths = [
            data_dir / "test_images" / str(pid) / f"{{iid}}.dcm"
            for pid, iid in zip(df["patient_id"], df["image_id"], strict=True)
        ]
        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        jpg = dicom_to_jpeg_bytes(self.paths[idx], SPEC)
        with Image.open(io.BytesIO(jpg)) as img:
            return self.tf(img.convert("RGB"))


def _predict_batch_ensemble(models, imgs: torch.Tensor, device: torch.device):
    \"\"\"5 fold 平均前に各モデル単体の生ロジット・生確率を検査し、Torch Tensor で平均する。\"\"\"
    batch_prob = None
    per_model_logits = []
    per_model_probs = []
    for m_idx, model in enumerate(models):
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")
        ):
            logits = model(imgs).squeeze(1)
        logits_f = logits.float()
        if not torch.isfinite(logits_f).all():
            raise ValueError(f"non-finite raw logits from fold model {{m_idx}}")
        prob = torch.sigmoid(logits_f)
        if not torch.isfinite(prob).all() or (prob < 0.0).any() or (prob > 1.0).any():
            raise ValueError(f"out-of-range raw prob from fold model {{m_idx}}")
        per_model_logits.append(logits_f.detach().cpu().numpy())
        per_model_probs.append(prob.detach().cpu().numpy())
        batch_prob = prob if batch_prob is None else (batch_prob + prob)
    assert batch_prob is not None
    return (batch_prob / len(models)), per_model_logits, per_model_probs


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _load_fold_models(model_dir: Path, device: torch.device):
    \"\"\"EXPECTED_MODEL_SHA256 を照合しながら Notebook 自身の経路で全 fold モデルをロードする。\"\"\"
    models = []
    for name in sorted(EXPECTED_MODEL_SHA256):
        p = model_dir / name
        if _sha256_file(p) != EXPECTED_MODEL_SHA256[name]:
            raise ValueError(f"model sha256 mismatch: {{name}}")
        model = timm.create_model(BACKBONE, pretrained=False, num_classes=1)
        state = torch.load(str(p), map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        models.append(model)
    return models
{CORE_END_MARKER}


def main() -> None:
    data_dir = next(
        p for p in [
            Path("/kaggle/input/{COMPETITION_SLUG}"),
            Path("/kaggle/input/competitions/{COMPETITION_SLUG}"),
        ] if p.is_dir()
    )
    model_dir = next(
        p for p in [
            Path("/kaggle/input/{model_dataset.split("/")[-1]}"),
            Path("/kaggle/input/datasets/{model_dataset}"),
        ] if p.is_dir()
    )
    test_df = pd.read_csv(data_dir / "test.csv")
    sub_df = pd.read_csv(data_dir / "sample_submission.csv")
    _validate_test_and_submission_tables(test_df, sub_df)
    ds = TestDicomDataset(test_df, data_dir)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("inference device:", device, "aggregation_order:", AGGREGATION_ORDER)
    models = _load_fold_models(model_dir, device)
    print(f"loaded {{len(models)}} fold models")

    # 隠しテスト DICOM のデコードを 1 回で済ませるため、バッチごとに全 fold モデルを推論する。
    # 5 fold 平均の前に各モデル単体の生確率の有限性・[0, 1] 範囲を検証する。
    preds = []
    with torch.no_grad():
        for imgs in loader:
            imgs = imgs.to(device, non_blocking=True)
            avg_prob, _, _ = _predict_batch_ensemble(models, imgs, device)
            preds.append(avg_prob.cpu().numpy())
    img_probs = np.concatenate(preds, axis=0).astype(np.float64)
    out = _aggregate_and_align(test_df, sub_df, img_probs)
    out.to_csv("/kaggle/working/submission.csv", index=False)
    print("wrote submission.csv:", len(out), "mean=", float(out["cancer"].mean()))


if __name__ == "__main__":
    main()
"""


def extract_notebook_source(notebook_path: Path) -> str:
    """`submit.ipynb` のコードセルから実行ソース文字列を抽出する。"""
    if not notebook_path.is_file():
        raise FileNotFoundError(f"Notebook が見つかりません: {notebook_path}")
    nb = cast(dict[str, Any], json.loads(notebook_path.read_text(encoding="utf-8")))
    cells = cast(list[dict[str, Any]], nb.get("cells") or [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    if len(code_cells) != 1:
        raise ValueError(f"submit.ipynb のコードセル数が不正です: {len(code_cells)}")
    raw_src = code_cells[0].get("source")
    if isinstance(raw_src, list):
        return "".join(str(line) for line in raw_src)
    if isinstance(raw_src, str):
        return raw_src
    raise ValueError("submit.ipynb の source 形式が不正です")


def load_notebook_inference_module(notebook_path: Path) -> dict[str, Any]:
    """生成済み `submit.ipynb` の推論コア部をそのまま読み込んで名前空間として返す。

    `/kaggle/input` からの wheel インストール前処理のみをスキップし、
    埋め込まれた `DicomPrepSpec`・前処理関数・`TestDicomDataset`・
    `_predict_batch_ensemble`・`_validate_test_and_submission_tables`・
    `_aggregate_and_align` と定数群を実際に実行する。
    """
    src = extract_notebook_source(notebook_path)
    if CORE_BEGIN_MARKER not in src or CORE_END_MARKER not in src:
        raise ValueError(
            f"Notebook に推論コアマーカー ({CORE_BEGIN_MARKER} / {CORE_END_MARKER}) がありません"
        )
    header_part = src.split(CORE_BEGIN_MARKER, 1)[0]
    core_part = src.split(CORE_BEGIN_MARKER, 1)[1].split(CORE_END_MARKER, 1)[0]

    # ヘッダーの定数行（EXPECTED_*, AGGREGATION_ORDER）と標準 import のみを抽出
    header_lines: list[str] = ["from __future__ import annotations\n"]
    for line in header_part.splitlines(keepends=True):
        if line.startswith(
            (
                "import hashlib",
                "import io",
                "import json",
                "import math",
                "from dataclasses import",
                "from pathlib import",
                "EXPECTED_KUMITE_WHEEL =",
                "EXPECTED_DICOM_WHEELS =",
                "EXPECTED_MODEL_SHA256 =",
                "AGGREGATION_ORDER =",
            )
        ):
            header_lines.append(line)

    comp_src_resolved = (COMPETITION_DIR / "src").resolve()
    saved_sys_path = list(sys.path)
    saved_local_modules: dict[str, types.ModuleType] = {}
    for m_name, m_obj in list(sys.modules.items()):
        m_file = getattr(m_obj, "__file__", None)
        if isinstance(m_file, str):
            try:
                if Path(m_file).resolve().is_relative_to(comp_src_resolved):
                    saved_local_modules[m_name] = m_obj
                    del sys.modules[m_name]
            except OSError:
                pass
    sys.path = [
        entry for entry in saved_sys_path if Path(entry or ".").resolve() != comp_src_resolved
    ]

    mod_name = "rsna064_export_notebook_core"
    mod = types.ModuleType(mod_name)
    mod.__dict__["__name__"] = mod_name
    prev = sys.modules.get(mod_name)
    sys.modules[mod_name] = mod
    try:
        exec("".join(header_lines) + "\n" + core_part, mod.__dict__, mod.__dict__)
    finally:
        sys.path = saved_sys_path
        sys.modules.update(saved_local_modules)
        if prev is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev
    return mod.__dict__


def verify_dicom_export_parity(
    *,
    notebook_path: Path,
    dicom_dir: Path,
    test_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    models: Sequence[torch.nn.Module],
    export_models: Sequence[torch.nn.Module] | None = None,
    spec: DicomPrepSpec,
    aggregation: str,
    threshold: float | None = None,
    device: torch.device | None = None,
    compare_cuda_amp: bool = True,
    model_sha256: dict[str, str] | None = None,
    probe_kind: str = "synthetic_uncompressed_monochrome1_2",
    probe_note: str = SYNTHETIC_PROBE_NOTE,
    used_notebook_model_loader: bool = False,
) -> dict[str, object]:
    """共通 DICOM プローブでローカル CV 経路と**実際の生成済み Notebook 経路**を比較する（P1-2）。

    比較段階:
        1. DICOM → JPEG バイト列（SHA-256 完全一致）
        2. 正規化 Tensor（`torch.equal`）
        3. 各モデルの生ロジット・生確率およびアンサンブル平均画像確率
           - CPU FP32: `rtol=1e-5, atol=1e-6`（画像平均 `atol=1e-6`）
           - CUDA（ローカル BF16 vs Notebook FP16）: `rtol=2e-2, atol=5e-3`
        4. 乳房単位集約結果（`model_mean_then_breast_agg`）
        5. 最終提出 DataFrame（列名・`prediction_id` 順序・値）
    """
    dev = device or torch.device("cpu")
    nb_ns = load_notebook_inference_module(notebook_path)
    if nb_ns.get("AGGREGATION") != aggregation:
        raise ValueError(
            f"Notebook の AGGREGATION 不一致: {nb_ns.get('AGGREGATION')!r} != {aggregation!r}"
        )
    if nb_ns.get("THRESHOLD") != threshold:
        raise ValueError(
            f"Notebook の THRESHOLD 不一致: {nb_ns.get('THRESHOLD')!r} != {threshold!r}"
        )
    if nb_ns.get("AGGREGATION_ORDER") != AGGREGATION_ORDER:
        raise ValueError(
            f"Notebook の AGGREGATION_ORDER 不一致: {nb_ns.get('AGGREGATION_ORDER')!r}"
        )

    nb_dicom_to_jpeg = nb_ns["dicom_to_jpeg_bytes"]
    nb_spec = nb_ns["SPEC"]
    nb_dataset_cls = nb_ns["TestDicomDataset"]
    nb_predict_batch = nb_ns["_predict_batch_ensemble"]
    nb_validate_tables = nb_ns["_validate_test_and_submission_tables"]
    nb_aggregate_align = nb_ns["_aggregate_and_align"]

    nb_ds = nb_dataset_cls(test_df, dicom_dir)
    if len(nb_ds) != len(test_df):
        raise ValueError(f"Notebook Dataset 件数不一致: {len(nb_ds)} != {len(test_df)}")

    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    local_tensors: list[torch.Tensor] = []
    export_tensors: list[torch.Tensor] = []
    for idx, (pid, iid) in enumerate(zip(test_df["patient_id"], test_df["image_id"], strict=True)):
        dcm_path = dicom_dir / "test_images" / str(pid) / f"{iid}.dcm"
        lj = dicom_to_jpeg_bytes(dcm_path, spec)
        ej = nb_dicom_to_jpeg(dcm_path, nb_spec)
        if hashlib.sha256(lj).hexdigest() != hashlib.sha256(ej).hexdigest():
            raise ValueError(f"JPEG パリティ不一致（local vs notebook）: {dcm_path.name}")
        with Image.open(io.BytesIO(lj)) as im_l:
            tl = cast(torch.Tensor, tf(im_l.convert("RGB")))
        te = cast(torch.Tensor, nb_ds[idx])
        if not torch.equal(tl, te):
            raise ValueError(f"正規化 Tensor パリティ不一致（local vs notebook）: {dcm_path.name}")
        local_tensors.append(tl)
        export_tensors.append(te)

    use_local_amp = dev.type == "cuda" and compare_cuda_amp
    local_amp_dtype = (
        torch.bfloat16 if (use_local_amp and torch.cuda.is_bf16_supported()) else torch.float32
    )
    export_amp_dtype = torch.float16 if dev.type == "cuda" else torch.float32
    is_mixed_amp = dev.type == "cuda" and compare_cuda_amp
    tol_profile = "cuda_bf16_vs_fp16" if is_mixed_amp else "cpu_fp32"
    tol_cfg = PARITY_TOLERANCE_SPEC[tol_profile]
    rtol_logit = float(tol_cfg["logits"]["rtol"])
    atol_logit = float(tol_cfg["logits"]["atol"])
    rtol_prob = float(tol_cfg["probs"]["rtol"])
    atol_prob = float(tol_cfg["probs"]["atol"])
    rtol_avg = float(tol_cfg["avg_img_probs"]["rtol"])
    atol_avg = float(tol_cfg["avg_img_probs"]["atol"])
    rtol_sub = float(tol_cfg["submission_rows"]["rtol"])
    atol_sub = float(tol_cfg["submission_rows"]["atol"])

    batch_l = torch.stack(local_tensors).to(dev)
    batch_e = torch.stack(export_tensors).to(dev)
    eval_local_models = [m.to(dev).eval() for m in models]
    eval_export_models = (
        eval_local_models if export_models is None else [m.to(dev).eval() for m in export_models]
    )
    if len(eval_local_models) != len(eval_export_models):
        raise ValueError(
            f"モデル数不一致: local={len(eval_local_models)}, export={len(eval_export_models)}"
        )

    max_logit_diff = 0.0
    max_prob_diff = 0.0
    local_probs_sum = np.zeros(len(test_df), dtype=np.float64)
    local_logits_list: list[np.ndarray] = []
    local_probs_list: list[np.ndarray] = []

    with torch.no_grad():
        for m in eval_local_models:
            with torch.amp.autocast(
                device_type=dev.type, dtype=local_amp_dtype, enabled=use_local_amp
            ):
                ll_t = m(batch_l).squeeze(1).float()
            ll = ll_t.cpu().numpy()
            if not np.isfinite(ll).all():
                raise ValueError("ローカル経路で非有限の生ロジットを検出しました")
            lp = torch.sigmoid(ll_t).cpu().numpy().astype(np.float64)
            validate_probabilities(lp)
            local_logits_list.append(ll)
            local_probs_list.append(lp)
            local_probs_sum += lp

        nb_avg_t, nb_logits_list, nb_probs_list = nb_predict_batch(eval_export_models, batch_e, dev)
        nb_img_probs = nb_avg_t.detach().cpu().numpy().astype(np.float64)

    max_logit_ratio = 0.0
    max_prob_ratio = 0.0
    for m_idx, (ll, el, lp, ep) in enumerate(
        zip(local_logits_list, nb_logits_list, local_probs_list, nb_probs_list, strict=True)
    ):
        el_arr = np.asarray(el, dtype=np.float64)
        ep_arr = np.asarray(ep, dtype=np.float64)
        l_diff, l_ratio = compute_parity_error(ll, el_arr, rtol=rtol_logit, atol=atol_logit)
        p_diff, p_ratio = compute_parity_error(lp, ep_arr, rtol=rtol_prob, atol=atol_prob)
        max_logit_diff = max(max_logit_diff, l_diff)
        max_prob_diff = max(max_prob_diff, p_diff)
        max_logit_ratio = max(max_logit_ratio, l_ratio)
        max_prob_ratio = max(max_prob_ratio, p_ratio)
        if l_ratio > 1.0:
            raise ValueError(
                f"fold {m_idx} ロジットパリティ不一致: max_diff={l_diff}, error_ratio={l_ratio}"
            )
        if p_ratio > 1.0:
            raise ValueError(
                f"fold {m_idx} 生確率パリティ不一致: max_diff={p_diff}, error_ratio={p_ratio}"
            )

    local_img_probs = local_probs_sum / len(eval_local_models)
    max_avg_img_diff, max_avg_img_ratio = compute_parity_error(
        local_img_probs, nb_img_probs, rtol=rtol_avg, atol=atol_avg
    )
    if max_avg_img_ratio > 1.0:
        raise ValueError(
            f"アンサンブル平均画像確率パリティ不一致: "
            f"max_diff={max_avg_img_diff}, error_ratio={max_avg_img_ratio}"
        )

    l_ids, l_agg = aggregate_strict_prediction_id(
        test_df["prediction_id"].astype(str).to_numpy(),
        local_img_probs,
        patient_ids=test_df["patient_id"].to_numpy(),
        image_ids=test_df["image_id"].to_numpy(),
        expected_metadata=test_df,
        method=aggregation,
    )
    if threshold is not None:
        l_agg = (l_agg >= float(threshold)).astype(np.float64)
    local_map = dict(zip(l_ids.astype(str).tolist(), l_agg.tolist(), strict=True))
    expected_sub = sub_df[["prediction_id"]].copy()
    expected_sub["cancer"] = (
        expected_sub["prediction_id"].astype(str).map(local_map).astype(np.float64)
    )
    if expected_sub["cancer"].isna().any():
        raise ValueError("ローカル提出 DataFrame に欠損 prediction_id があります")

    nb_validate_tables(test_df, sub_df)
    nb_sub = cast(pd.DataFrame, nb_aggregate_align(test_df, sub_df, nb_img_probs))

    if list(nb_sub.columns) != ["prediction_id", "cancer"]:
        raise ValueError(f"Notebook 提出列が不正です: {list(nb_sub.columns)}")
    if not np.array_equal(
        nb_sub["prediction_id"].astype(str).to_numpy(),
        expected_sub["prediction_id"].astype(str).to_numpy(),
    ):
        raise ValueError("Notebook 提出 DataFrame の prediction_id 順序/集合がローカルと不一致です")
    max_sub_diff, max_sub_ratio = compute_parity_error(
        nb_sub["cancer"].to_numpy(dtype=np.float64),
        expected_sub["cancer"].to_numpy(dtype=np.float64),
        rtol=rtol_sub,
        atol=atol_sub,
    )
    if max_sub_ratio > 1.0:
        raise ValueError(
            f"提出 DataFrame 値パリティ不一致: max_diff={max_sub_diff}, error_ratio={max_sub_ratio}"
        )

    return {
        "notebook_sha256": file_sha256(notebook_path),
        "model_sha256": dict(sorted(model_sha256.items())) if model_sha256 is not None else {},
        "probe_kind": probe_kind,
        "probe_note": probe_note,
        "used_notebook_model_loader": used_notebook_model_loader,
        "tolerance_profile": tol_profile,
        "tolerance_spec": PARITY_TOLERANCE_SPEC,
        "n_images": len(test_df),
        "n_breasts": len(l_ids),
        "n_models": len(eval_local_models),
        "aggregation": aggregation,
        "aggregation_order": AGGREGATION_ORDER,
        "threshold": threshold,
        "device": str(dev),
        "local_amp_dtype": str(local_amp_dtype),
        "export_amp_dtype": str(export_amp_dtype),
        "max_logit_diff": max_logit_diff,
        "max_logit_error_ratio": max_logit_ratio,
        "max_prob_diff": max_prob_diff,
        "max_prob_error_ratio": max_prob_ratio,
        "max_avg_img_diff": max_avg_img_diff,
        "max_avg_img_error_ratio": max_avg_img_ratio,
        "max_sub_diff": max_sub_diff,
        "max_sub_error_ratio": max_sub_ratio,
    }


def _atomic_write_json(path: Path, doc: dict[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"既存の証跡は上書きしません: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".tmp-{path.stem}-", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(payload.encode("utf-8"))
    try:
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _build_export_files(
    *,
    stage_dir: Path,
    cv_store: RunStore,
    winner_id: str,
    weights_run: str,
    canonical_model_shas: dict[str, str],
    model_dataset: str,
    kernel_id: str,
    title: str,
) -> tuple[dict[str, str], float | None, str]:
    metrics_doc = cast(
        dict[str, object],
        json.loads(cv_store.artifact_path(winner_id, "metrics.json").read_text(encoding="utf-8")),
    )
    cfg = RECIPES[str(metrics_doc["recipe"])]

    threshold: float | None = None
    evs = cast(list[dict[str, object]], metrics_doc.get("threshold_evidences") or [])
    if cfg.binarize_with_inner_oof and evs:
        threshold = float(sum(float(str(e["threshold"])) for e in evs) / len(evs))

    models_dir = stage_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for name, expected_sha in sorted(canonical_model_shas.items()):
        src_p = cv_store.artifact_path(weights_run, name)
        dst_p = models_dir / name
        shutil.copy2(src_p, dst_p)
        if file_sha256(dst_p) != expected_sha:
            raise ValueError(f"コピー後の {name} SHA-256 が正本と一致しません")
    write_dataset_metadata(
        models_dir,
        DatasetSpec(
            dataset_id=model_dataset,
            title=f"Kumite RSNA 064 Models {winner_id}",
            licenses=("unknown",),
        ),
    )

    nb_dir = stage_dir / "notebook"
    source = build_inference_source(
        backbone=cfg.backbone,
        spec=cfg.dicom_spec(),
        aggregation=cfg.aggregation,
        threshold=threshold,
        model_dataset=model_dataset,
        model_sha256s=canonical_model_shas,
    )
    nb_spec = NotebookSpec(
        kernel_id=kernel_id,
        title=title,
        competition_sources=(COMPETITION_SLUG,),
        dataset_sources=(WHEEL_DATASET, model_dataset),
        kernel_sources=(DICOM_WHEELS_KERNEL,),
        code_file="submit.ipynb",
        is_private=True,
        enable_gpu=True,
        enable_internet=False,
    )
    write_notebook(nb_dir, source, nb_spec)
    validate_notebook(nb_dir, source, nb_spec)

    file_hashes: dict[str, str] = {}
    for rel in (
        "models/dataset-metadata.json",
        "notebook/submit.ipynb",
        "notebook/kernel-metadata.json",
        *[f"models/{name}" for name in sorted(canonical_model_shas)],
    ):
        file_hashes[rel] = file_sha256(stage_dir / rel)
    return file_hashes, threshold, cfg.aggregation


def write_staged_export(
    *,
    export_id: str,
    decision: FinalSelectionDecision,
    final_selection_path: Path,
    cv_store: RunStore,
    exports_root: Path | None = None,
    model_dataset: str | None = None,
    kernel_id: str | None = None,
    title: str | None = None,
    run_probe_parity: bool = False,
) -> Path:
    """検証済み `FinalSelectionDecision` に結合された Export バンドルを原子的に公開する。"""
    winner_id = decision.final_winner
    weights_run, canonical_shas, winner_ev_sha, weights_ev_sha = derive_weights_run(
        cv_store, winner_id
    )
    slug_suffix = export_id.lower().replace("_", "-")
    ds_id = model_dataset or f"shion5/kumite-rsna-064-models-{winner_id.lower().replace('_', '-')}"
    k_id = kernel_id or f"shion5/kumite-rsna-064-submit-{slug_suffix}"
    nb_title = title or f"Kumite RSNA 064 Submit {winner_id} ({export_id})"

    root_dir = exports_root or (OUTPUTS_DIR / "exports")
    out_dir = root_dir / export_id
    if out_dir.exists():
        raise FileExistsError(f"既存の Export ディレクトリは上書きしません: {out_dir}")
    root_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".tmp-export-{export_id}-", dir=root_dir))
    try:
        file_hashes, threshold, aggregation = _build_export_files(
            stage_dir=stage_dir,
            cv_store=cv_store,
            winner_id=winner_id,
            weights_run=weights_run,
            canonical_model_shas=canonical_shas,
            model_dataset=ds_id,
            kernel_id=k_id,
            title=nb_title,
        )
        parity_report: dict[str, object] | None = None
        if run_probe_parity:
            metrics_doc = cast(
                dict[str, object],
                json.loads(
                    cv_store.artifact_path(winner_id, "metrics.json").read_text(encoding="utf-8")
                ),
            )
            cfg = RECIPES[str(metrics_doc["recipe"])]
            parity_report = _run_synthetic_probe_parity(
                notebook_path=stage_dir / "notebook" / "submit.ipynb",
                models_dir=stage_dir / "models",
                backbone=cfg.backbone,
                spec=cfg.dicom_spec(),
                aggregation=aggregation,
                threshold=threshold,
                canonical_model_shas=canonical_shas,
            )
            # 公開直前に監査関数と同一条件で検証し、後の監査で拒否される Export の公開を防ぐ
            verify_parity_report(
                parity_report,
                expected_notebook_sha256=file_hashes["notebook/submit.ipynb"],
                expected_model_sha256=canonical_shas,
                expected_aggregation=aggregation,
                expected_threshold=threshold,
            )
        evidence_doc: dict[str, object] = {
            "schema_version": 2,
            "export_id": export_id,
            "export_mode": (
                "publish_export_eligible"
                if decision.active_verified_selection is not None
                else "staged_export_legacy_p6_plan_deviation"
            ),
            "deviation_reason": decision.p6_deviation_reason,
            "final_winner": winner_id,
            "adopted_phase": decision.adopted_phase,
            "weights_run": weights_run,
            "final_selection_sha256": file_sha256(final_selection_path),
            "winner_cv_evidence_sha256": winner_ev_sha,
            "weights_cv_evidence_sha256": weights_ev_sha,
            "canonical_model_sha256": canonical_shas,
            "aggregation": aggregation,
            "aggregation_order": AGGREGATION_ORDER,
            "threshold": threshold,
            "model_dataset": ds_id,
            "kernel_id": k_id,
            "title": nb_title,
            "parity_tolerance_spec": PARITY_TOLERANCE_SPEC,
            "parity_report": parity_report,
            "code_files": {rel: file_sha256(REPO_ROOT / rel) for rel in EXPORT_CODE_FILES},
            "files": file_hashes,
        }
        _atomic_write_json(stage_dir / STAGED_EXPORT_EVIDENCE, evidence_doc)
        stage_dir.replace(out_dir)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    return out_dir


def _write_probe_dicom(path: Path, pixels: np.ndarray, *, photometric: str) -> None:
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    path.parent.mkdir(parents=True, exist_ok=True)
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = generate_uid()
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.ImplementationClassUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def _run_synthetic_probe_parity(
    *,
    notebook_path: Path,
    models_dir: Path,
    backbone: str,
    spec: DicomPrepSpec,
    aggregation: str,
    threshold: float | None,
    canonical_model_shas: dict[str, str],
) -> dict[str, object]:
    """正本 5 fold モデルと合成 DICOM プローブ（MONOCHROME1/2）で実 Notebook パリティを実行する。

    ローカル側は `load_checkpoint_strict`、Notebook 側は実際に抽出した
    `_load_fold_models` を通じて独立にモデルをロードする。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_models: list[torch.nn.Module] = []
    for f in range(N_SPLITS):
        ckpt = models_dir / f"fold_{f}.pt"
        m = load_checkpoint_strict(build_classifier(backbone, pretrained=False), str(ckpt), device)
        local_models.append(m)
    nb_ns = load_notebook_inference_module(notebook_path)
    export_models = cast(list[torch.nn.Module], nb_ns["_load_fold_models"](models_dir, device))
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory(prefix="rsna064-parity-") as td:
        dcm_root = Path(td)
        base_img = rng.integers(0, 4096, size=(64, 64), dtype=np.uint16)
        _write_probe_dicom(
            dcm_root / "test_images" / "1001" / "1.dcm", base_img, photometric="MONOCHROME2"
        )
        _write_probe_dicom(
            dcm_root / "test_images" / "1001" / "2.dcm",
            np.clip(base_img + 500, 0, 4095).astype(np.uint16),
            photometric="MONOCHROME1",
        )
        _write_probe_dicom(
            dcm_root / "test_images" / "1002" / "3.dcm",
            (4095 - base_img).astype(np.uint16),
            photometric="MONOCHROME2",
        )
        test_df = pd.DataFrame(
            {
                "patient_id": [1001, 1001, 1002],
                "image_id": [1, 2, 3],
                "laterality": ["L", "L", "R"],
                "prediction_id": ["1001_L", "1001_L", "1002_R"],
            }
        )
        # 故意に逆順の sample_submission で行順序保存も検証する
        sub_df = pd.DataFrame({"prediction_id": ["1002_R", "1001_L"], "cancer": [0.0, 0.0]})
        return verify_dicom_export_parity(
            notebook_path=notebook_path,
            dicom_dir=dcm_root,
            test_df=test_df,
            sub_df=sub_df,
            models=local_models,
            export_models=export_models,
            spec=spec,
            aggregation=aggregation,
            threshold=threshold,
            device=device,
            compare_cuda_amp=True,
            model_sha256=canonical_model_shas,
            probe_kind="synthetic_uncompressed_monochrome1_2",
            probe_note=SYNTHETIC_PROBE_NOTE,
            used_notebook_model_loader=True,
        )


def _list_export_disk_files(export_dir: Path) -> set[str]:
    """Export ディレクトリ配下の全ファイルを再帰走査して POSIX 相対パス集合を返す（symlink 拒否）。"""
    found: set[str] = set()
    for cur_root, dirs, files in os.walk(export_dir):
        root_p = Path(cur_root)
        for d in dirs:
            dp = root_p / d
            if dp.is_symlink():
                raise ValueError(f"Export ディレクトリ内にシンボリックリンクは許可されません: {dp}")
        for f in files:
            fp = root_p / f
            if fp.is_symlink():
                raise ValueError(f"Export ディレクトリ内にシンボリックリンクは許可されません: {fp}")
            found.add(fp.relative_to(export_dir).as_posix())
    return found


def verify_parity_report(
    parity: object,
    *,
    expected_notebook_sha256: str,
    expected_model_sha256: dict[str, str],
    expected_aggregation: str,
    expected_threshold: float | None,
) -> None:
    """`parity_report` の必須項目・ハッシュ結合・項目間整合性・正規化誤差 `<= 1.0` を厳密検証する。"""
    if not isinstance(parity, dict):
        raise ValueError("parity_report が存在しないか辞書ではありません")
    p = cast(dict[str, Any], parity)
    required_keys = {
        "notebook_sha256",
        "model_sha256",
        "probe_kind",
        "probe_note",
        "used_notebook_model_loader",
        "tolerance_profile",
        "tolerance_spec",
        "n_images",
        "n_breasts",
        "n_models",
        "aggregation",
        "aggregation_order",
        "threshold",
        "device",
        "local_amp_dtype",
        "export_amp_dtype",
        "max_logit_diff",
        "max_logit_error_ratio",
        "max_prob_diff",
        "max_prob_error_ratio",
        "max_avg_img_diff",
        "max_avg_img_error_ratio",
        "max_sub_diff",
        "max_sub_error_ratio",
    }
    missing = sorted(required_keys - set(p.keys()))
    if missing:
        raise ValueError(f"parity_report に必須キーが不足しています: {missing}")
    if p["notebook_sha256"] != expected_notebook_sha256:
        raise ValueError("parity_report.notebook_sha256 が submit.ipynb と一致しません")
    if p["model_sha256"] != expected_model_sha256:
        raise ValueError("parity_report.model_sha256 が正本 CV 重み SHA-256 と一致しません")
    if p["used_notebook_model_loader"] is not True:
        raise ValueError("parity_report は Notebook 自身の _load_fold_models を通じていません")
    if p["tolerance_spec"] != PARITY_TOLERANCE_SPEC:
        raise ValueError("parity_report.tolerance_spec が PARITY_TOLERANCE_SPEC と一致しません")

    for str_key in ("probe_kind", "probe_note", "device", "local_amp_dtype", "export_amp_dtype"):
        if not isinstance(p[str_key], str) or not p[str_key].strip():
            raise ValueError(f"parity_report.{str_key} が空または非文字列です")

    # device と AMP dtype から期待 tolerance_profile を独立導出して照合（CPU に CUDA プロファイル等を拒否）
    expected_profile = derive_tolerance_profile(
        p["device"], p["local_amp_dtype"], p["export_amp_dtype"]
    )
    if p["tolerance_profile"] != expected_profile:
        raise ValueError(
            f"parity_report.tolerance_profile が device/dtype と矛盾しています: "
            f"saved={p['tolerance_profile']!r}, expected={expected_profile!r}"
        )

    probe_kind = p["probe_kind"]
    if probe_kind not in ALLOWED_PROBE_KINDS:
        raise ValueError(
            f"未知の probe_kind です: {probe_kind!r} (許可: {sorted(ALLOWED_PROBE_KINDS)})"
        )

    if (
        not isinstance(p["n_models"], int)
        or isinstance(p["n_models"], bool)
        or p["n_models"] != N_SPLITS
    ):
        raise ValueError(f"parity_report.n_models が不正です: {p['n_models']!r} != {N_SPLITS}")
    for count_key in ("n_images", "n_breasts"):
        val = p[count_key]
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            raise ValueError(f"parity_report.{count_key} が不正です: {val!r}")
    if p["n_breasts"] > p["n_images"]:
        raise ValueError(
            f"parity_report.n_breasts が n_images を超えています: "
            f"{p['n_breasts']} > {p['n_images']}"
        )
    if probe_kind == SYNTHETIC_PROBE_KIND and (
        p["n_images"] != SYNTHETIC_PROBE_N_IMAGES or p["n_breasts"] != SYNTHETIC_PROBE_N_BREASTS
    ):
        raise ValueError(
            f"合成プローブの件数が固定契約と一致しません: "
            f"n_images={p['n_images']} (expected {SYNTHETIC_PROBE_N_IMAGES}), "
            f"n_breasts={p['n_breasts']} (expected {SYNTHETIC_PROBE_N_BREASTS})"
        )

    if p["aggregation"] != expected_aggregation:
        raise ValueError(
            f"parity_report.aggregation 不一致: {p['aggregation']!r} != {expected_aggregation!r}"
        )
    if p["aggregation_order"] != AGGREGATION_ORDER:
        raise ValueError(f"parity_report.aggregation_order 不一致: {p['aggregation_order']!r}")
    if p["threshold"] != expected_threshold:
        raise ValueError(
            f"parity_report.threshold 不一致: {p['threshold']!r} != {expected_threshold!r}"
        )

    for diff_key in ("max_logit_diff", "max_prob_diff", "max_avg_img_diff", "max_sub_diff"):
        raw_v = p[diff_key]
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            raise ValueError(f"parity_report.{diff_key} が数値ではありません: {raw_v!r}")
        vf = float(raw_v)
        if not math.isfinite(vf) or vf < 0.0:
            raise ValueError(f"parity_report.{diff_key} が非有限または負です: {vf}")

    for ratio_key in (
        "max_logit_error_ratio",
        "max_prob_error_ratio",
        "max_avg_img_error_ratio",
        "max_sub_error_ratio",
    ):
        raw_r = p[ratio_key]
        if isinstance(raw_r, bool) or not isinstance(raw_r, (int, float)):
            raise ValueError(f"parity_report.{ratio_key} が数値ではありません: {raw_r!r}")
        rf = float(raw_r)
        if not math.isfinite(rf) or rf < 0.0:
            raise ValueError(f"parity_report.{ratio_key} が非有限または負です: {rf}")
        if rf > 1.0:
            raise ValueError(f"parity_report.{ratio_key} が許容誤差（1.0）を超過しています: {rf}")


def audit_staged_export(
    *,
    export_dir: Path,
    decision: FinalSelectionDecision,
    final_selection_path: Path,
    cv_store: RunStore,
    require_parity: bool = True,
) -> dict[str, object]:
    """公開済み Export バンドルを必須成果物集合・正本 CV 重み・再生成 Notebook との一致まで厳密照合する（P1-1）。"""
    ev_path = export_dir / STAGED_EXPORT_EVIDENCE
    if not ev_path.is_file():
        raise FileNotFoundError(f"Export 証跡が見つかりません: {ev_path}")
    ev = cast(dict[str, Any], json.loads(ev_path.read_text(encoding="utf-8")))
    winner_id = decision.final_winner
    if ev.get("final_winner") != winner_id:
        raise ValueError(
            f"Export 勝者不一致: export={ev.get('final_winner')!r}, final_selection={winner_id!r}"
        )
    if ev.get("final_selection_sha256") != file_sha256(final_selection_path):
        raise ValueError("final_selection.json の SHA-256 が Export 証跡と一致しません")

    weights_run, canonical_shas, winner_ev_sha, weights_ev_sha = derive_weights_run(
        cv_store, winner_id
    )
    if ev.get("weights_run") != weights_run:
        raise ValueError(
            f"weights_run 不一致: export={ev.get('weights_run')!r}, derived={weights_run!r}"
        )
    if ev.get("winner_cv_evidence_sha256") != winner_ev_sha:
        raise ValueError("winner_cv_evidence_sha256 不一致")
    if ev.get("weights_cv_evidence_sha256") != weights_ev_sha:
        raise ValueError("weights_cv_evidence_sha256 不一致")
    if ev.get("canonical_model_sha256") != canonical_shas:
        raise ValueError("canonical_model_sha256 不一致")

    # 1. 実ディレクトリ内のファイル集合と必須ファイル集合の独立検証（余剰・欠損・symlink 拒否）
    actual_disk_files = _list_export_disk_files(export_dir)
    expected_disk_files = set(REQUIRED_EXPORT_FILES) | {STAGED_EXPORT_EVIDENCE}
    if actual_disk_files != expected_disk_files:
        missing_disk = sorted(expected_disk_files - actual_disk_files)
        extra_disk = sorted(actual_disk_files - expected_disk_files)
        raise ValueError(
            f"Export ディレクトリの実ファイル集合が一致しません: "
            f"missing={missing_disk}, extra={extra_disk}"
        )

    files_raw = ev.get("files")
    if not isinstance(files_raw, dict):
        raise ValueError("Export 証跡の files が辞書ではありません")
    files = cast(dict[str, str], files_raw)
    if frozenset(files.keys()) != REQUIRED_EXPORT_FILES:
        missing = sorted(REQUIRED_EXPORT_FILES - set(files.keys()))
        extra = sorted(set(files.keys()) - REQUIRED_EXPORT_FILES)
        raise ValueError(
            f"Export 証跡の必須ファイル集合が一致しません: missing={missing}, extra={extra}"
        )

    for rel in sorted(REQUIRED_EXPORT_FILES):
        p = export_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Export 成果物が欠落しています: {p}")
        actual_sha = file_sha256(p)
        if actual_sha != files[rel]:
            raise ValueError(f"Export 成果物の SHA-256 不一致: {rel}")

    # 2. 全 5 fold モデルを正本 CV SHA-256 と直接照合（ev["files"] の書き換えを許さない）
    for f in range(N_SPLITS):
        name = f"fold_{f}.pt"
        rel = f"models/{name}"
        model_sha = file_sha256(export_dir / rel)
        if model_sha != canonical_shas[name] or files[rel] != canonical_shas[name]:
            raise ValueError(
                f"Export 済みモデル {rel} が正本 CV 証跡の SHA-256 と一致しません "
                f"(actual={model_sha}, canonical={canonical_shas[name]})"
            )

    # 3. aggregation / threshold / aggregation_order / code_files を独立に照合
    metrics_doc = cast(
        dict[str, object],
        json.loads(cv_store.artifact_path(winner_id, "metrics.json").read_text(encoding="utf-8")),
    )
    cfg = RECIPES[str(metrics_doc["recipe"])]
    expected_threshold: float | None = None
    evs = cast(list[dict[str, object]], metrics_doc.get("threshold_evidences") or [])
    if cfg.binarize_with_inner_oof and evs:
        expected_threshold = float(sum(float(str(e["threshold"])) for e in evs) / len(evs))

    if ev.get("aggregation") != cfg.aggregation:
        raise ValueError(f"aggregation 不一致: {ev.get('aggregation')!r} != {cfg.aggregation!r}")
    if ev.get("aggregation_order") != AGGREGATION_ORDER:
        raise ValueError(
            f"aggregation_order 不一致: {ev.get('aggregation_order')!r} != {AGGREGATION_ORDER!r}"
        )
    if ev.get("threshold") != expected_threshold:
        raise ValueError(f"threshold 不一致: {ev.get('threshold')!r} != {expected_threshold!r}")

    expected_code_files = {rel: file_sha256(REPO_ROOT / rel) for rel in EXPORT_CODE_FILES}
    if ev.get("code_files") != expected_code_files:
        raise ValueError("Export 証跡の code_files ハッシュが現行コードと一致しません")

    # 4. 検証済み設定から Notebook とメタデータを再生成し、ハッシュ書き換え改ざんを検出
    model_dataset = str(ev["model_dataset"])
    kernel_id = str(ev["kernel_id"])
    export_id = str(ev["export_id"])
    nb_title = str(ev.get("title") or f"Kumite RSNA 064 Submit {winner_id} ({export_id})")
    expected_source = build_inference_source(
        backbone=cfg.backbone,
        spec=cfg.dicom_spec(),
        aggregation=cfg.aggregation,
        threshold=expected_threshold,
        model_dataset=model_dataset,
        model_sha256s=canonical_shas,
    )
    actual_source = extract_notebook_source(export_dir / "notebook" / "submit.ipynb")
    if actual_source != expected_source:
        raise ValueError("submit.ipynb のコードセルが検証済み設定からの再生成結果と一致しません")

    expected_nb_spec = NotebookSpec(
        kernel_id=kernel_id,
        title=nb_title,
        competition_sources=(COMPETITION_SLUG,),
        dataset_sources=(WHEEL_DATASET, model_dataset),
        kernel_sources=(DICOM_WHEELS_KERNEL,),
        code_file="submit.ipynb",
        is_private=True,
        enable_gpu=True,
        enable_internet=False,
    )
    validate_notebook(export_dir / "notebook", expected_source, expected_nb_spec)
    with tempfile.TemporaryDirectory(prefix="rsna064-audit-meta-") as td:
        tmp_ds = Path(td) / "ds"
        tmp_ds.mkdir()
        write_dataset_metadata(
            tmp_ds,
            DatasetSpec(
                dataset_id=model_dataset,
                title=f"Kumite RSNA 064 Models {winner_id}",
                licenses=("unknown",),
            ),
        )
        exp_ds_meta = json.loads((tmp_ds / "dataset-metadata.json").read_text(encoding="utf-8"))
        act_ds_meta = json.loads(
            (export_dir / "models" / "dataset-metadata.json").read_text(encoding="utf-8")
        )
        if act_ds_meta != exp_ds_meta:
            raise ValueError("models/dataset-metadata.json が期待メタデータと一致しません")

    if ev.get("parity_tolerance_spec") != PARITY_TOLERANCE_SPEC:
        raise ValueError("Export 証跡の parity_tolerance_spec が現行契約と一致しません")

    parity = ev.get("parity_report")
    if parity is None:
        if require_parity:
            raise ValueError("Export 証跡に parity_report がありません（最終提出 Export では必須）")
        verification_level = "artifact_integrity_only"
    else:
        verify_parity_report(
            parity,
            expected_notebook_sha256=files["notebook/submit.ipynb"],
            expected_model_sha256=canonical_shas,
            expected_aggregation=cfg.aggregation,
            expected_threshold=expected_threshold,
        )
        verification_level = "fully_verified_with_parity"

    return {
        "status": "verified",
        "verification_level": verification_level,
        "export_id": export_id,
        "final_winner": winner_id,
        "weights_run": weights_run,
        "n_files_verified": len(REQUIRED_EXPORT_FILES),
        "has_parity_report": parity is not None,
    }


def build_winner_cv_source_spec(
    cv_store: RunStore, winner_id: str, *, expected_data_hash: str
) -> SourceSpec:
    """勝者 CV の `cv_evidence.json` から検証済み `SourceSpec` を再構成する。"""
    ev_path = cv_store.runs_dir / winner_id / CV_EVIDENCE
    if not ev_path.is_file():
        raise FileNotFoundError(f"勝者 CV 証跡が見つかりません: {ev_path}")
    ev_doc = cast(dict[str, Any], json.loads(ev_path.read_text(encoding="utf-8")))
    src_raw = ev_doc.get("source")
    src_obj = json.loads(src_raw) if isinstance(src_raw, str) else src_raw
    if not isinstance(src_obj, dict):
        raise ValueError(f"{winner_id}: cv_evidence.json の source が不正です")
    files_map = src_obj.get("files")
    exec_obj = src_obj.get("execution")
    if not isinstance(files_map, dict) or not isinstance(exec_obj, dict):
        raise ValueError(f"{winner_id}: cv_evidence.json の source.files / execution が不正です")
    if exec_obj.get("data_hash") != expected_data_hash:
        raise ValueError(
            f"{winner_id}: CV 証跡の data_hash が一致しません: "
            f"{exec_obj.get('data_hash')!r} != {expected_data_hash!r}"
        )
    settings_obj = src_obj.get("settings")
    import_roots_raw = src_obj.get("import_roots") or (
        "src",
        "competitions/064-rsna-breast-cancer-detection/src",
    )
    return SourceSpec(
        root=REPO_ROOT,
        files=tuple(str(k) for k in files_map),
        settings=cast(dict[str, Any], settings_obj) if isinstance(settings_obj, dict) else {},
        import_roots=tuple(str(r) for r in import_roots_raw),
        execution=ExecutionContract(
            data_hash=str(exec_obj["data_hash"]),
            training=cast(dict[str, Any], exec_obj["training"]),
        ),
    )


def _try_publish_official_export(
    *,
    export_id: str,
    decision: FinalSelectionDecision,
    cv_store: RunStore,
    tables_data_hash: str,
    assess: Any,
    model_dataset: str | None = None,
    kernel_id: str | None = None,
    title: str | None = None,
) -> Path | None:
    """`verify_selection()` で直接検証済みの `Selection` がある場合は実成果物を `publish_export()` する。"""
    if decision.active_verified_selection is None:
        return None
    winner_id = decision.final_winner
    weights_run, canonical_shas, _, _ = derive_weights_run(cv_store, winner_id)
    slug_suffix = export_id.lower().replace("_", "-")
    ds_id = model_dataset or f"shion5/kumite-rsna-064-models-{winner_id.lower().replace('_', '-')}"
    k_id = kernel_id or f"shion5/kumite-rsna-064-submit-{slug_suffix}"
    nb_title = title or f"Kumite RSNA 064 Submit {winner_id} ({export_id})"

    plan: SelectionPlan = build_p4_plan() if decision.adopted_phase == "p4" else build_p6_plan()
    receipt = COMPETITION_DIR / (
        P4_RECEIPT_REL if decision.adopted_phase == "p4" else P6_RECEIPT_REL
    )
    source = build_winner_cv_source_spec(cv_store, winner_id, expected_data_hash=tables_data_hash)

    def _write_actual(stage: Path, rec: Any) -> None:
        if rec.run_id != winner_id:
            raise ValueError(f"選定 run 不一致: {rec.run_id} != {winner_id}")
        _build_export_files(
            stage_dir=stage,
            cv_store=cv_store,
            winner_id=winner_id,
            weights_run=weights_run,
            canonical_model_shas=canonical_shas,
            model_dataset=ds_id,
            kernel_id=k_id,
            title=nb_title,
        )

    pt_validator = ValidatorContract(
        validator_id="rsna064_export_pt_v1",
        source=SourceSpec(
            root=REPO_ROOT,
            files=EXPORT_CODE_FILES,
            settings={"validator": "rsna064_export_pt_v1"},
            import_roots=("src", "competitions/064-rsna-breast-cancer-detection/src"),
        ),
        validate=validate_pt_checkpoint,
    )
    rules: dict[str, ArtifactRule] = {
        "models/dataset-metadata.json": JsonSchema(
            required_keys=("id", "title", "licenses"), root_type="object"
        ),
        "notebook/submit.ipynb": JsonSchema(
            required_keys=("cells", "nbformat"), root_type="object"
        ),
        "notebook/kernel-metadata.json": JsonSchema(
            required_keys=("id", "title", "code_file"), root_type="object"
        ),
    }
    roles: dict[str, ArtifactRole] = {}
    for f in range(N_SPLITS):
        rel = f"models/fold_{f}.pt"
        rules[rel] = pt_validator
        roles[rel] = "model"
    contract = ArtifactContract(rules=rules, roles=roles, allow_extra=False)
    required = tuple(sorted(REQUIRED_EXPORT_FILES))
    out = publish_export(
        cv_store,
        export_id,
        plan=plan,
        receipt=receipt,
        assess=assess,
        source=source,
        write=_write_actual,
        required_outputs=required,
        validate_outputs=lambda _: None,
        export_files=EXPORT_CODE_FILES,
        artifact_contract=contract,
    )
    audit_export(
        cv_store,
        export_id,
        artifact_contract=contract,
        expected_selection=decision.active_verified_selection,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="#064 最終選定結合 Export・監査 CLI")
    parser.add_argument("action", choices=("write", "audit", "verify-existing-models", "parity"))
    parser.add_argument("--export-id", default="export_p6b_v4")
    parser.add_argument(
        "--final-selection", type=Path, default=COMPETITION_DIR / FINAL_SELECTION_FILE
    )
    parser.add_argument("--model-dataset", default=None)
    parser.add_argument("--kernel-id", default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--existing-models-dir", type=Path, default=None)
    parser.add_argument("--skip-probe-parity", action="store_true")
    parser.add_argument("--allow-missing-parity", action="store_true")
    args = parser.parse_args()

    tables = load_verified_tables(DATA_DIR)
    _, fold_ids, _ = make_patient_folds(tables.train, n_splits=N_SPLITS, seed=SPLIT_SEED)
    assess = make_assess_oof(tables, fold_ids)
    cv_store = RunStore(COMPETITION_DIR)
    decision = verify_final_selection(
        cv_store=cv_store,
        assess=assess,
        receipt_path=args.final_selection,
        root=COMPETITION_DIR,
    )

    if args.action == "verify-existing-models":
        target = args.existing_models_dir or (
            OUTPUTS_DIR / "exports" / f"models_{decision.final_winner.lower()}"
        )
        weights_run, canonical_shas, _, _ = derive_weights_run(cv_store, decision.final_winner)
        for name, exp in sorted(canonical_shas.items()):
            p = target / name
            if not p.is_file() or file_sha256(p) != exp:
                raise ValueError(f"既存モデルパッケージ不一致: {p}")
        print(
            json.dumps(
                {
                    "status": "verified",
                    "dir": str(target),
                    "final_winner": decision.final_winner,
                    "weights_run": weights_run,
                    "n_folds": len(canonical_shas),
                },
                indent=2,
                allow_nan=False,
            )
        )
        return

    if args.action == "write":
        _try_publish_official_export(
            export_id=args.export_id,
            decision=decision,
            cv_store=cv_store,
            tables_data_hash=tables.data_hash,
            assess=assess,
            model_dataset=args.model_dataset,
            kernel_id=args.kernel_id,
            title=args.title,
        )
        out_dir = write_staged_export(
            export_id=args.export_id,
            decision=decision,
            final_selection_path=args.final_selection,
            cv_store=cv_store,
            model_dataset=args.model_dataset,
            kernel_id=args.kernel_id,
            title=args.title,
            run_probe_parity=not args.skip_probe_parity,
        )
        print(f"EXPORTED {args.export_id} -> {out_dir}")
    elif args.action == "parity":
        export_dir = OUTPUTS_DIR / "exports" / args.export_id
        metrics_doc = cast(
            dict[str, object],
            json.loads(
                cv_store.artifact_path(decision.final_winner, "metrics.json").read_text(
                    encoding="utf-8"
                )
            ),
        )
        cfg = RECIPES[str(metrics_doc["recipe"])]
        evs = cast(list[dict[str, object]], metrics_doc.get("threshold_evidences") or [])
        th = (
            float(sum(float(str(e["threshold"])) for e in evs) / len(evs))
            if (cfg.binarize_with_inner_oof and evs)
            else None
        )
        _, canonical_shas, _, _ = derive_weights_run(cv_store, decision.final_winner)
        rep = _run_synthetic_probe_parity(
            notebook_path=export_dir / "notebook" / "submit.ipynb",
            models_dir=export_dir / "models",
            backbone=cfg.backbone,
            spec=cfg.dicom_spec(),
            aggregation=cfg.aggregation,
            threshold=th,
            canonical_model_shas=canonical_shas,
        )
        print(json.dumps(rep, indent=2, allow_nan=False))
    else:
        report = audit_staged_export(
            export_dir=OUTPUTS_DIR / "exports" / args.export_id,
            decision=decision,
            final_selection_path=args.final_selection,
            cv_store=cv_store,
            require_parity=not args.allow_missing_parity,
        )
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
