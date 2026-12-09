"""#087 BirdCLEF 2023 の Kaggle CPU 提出 Notebook 生成とローカル実行パリティ検証。"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kumite.kaggle_notebook import validate_cpu_notebook, write_cpu_notebook

COMPETITION_SLUG = "birdclef-2023"
BUNDLE_FILENAME = "birdclef087-bundle.pt"


def build_submission_notebook_source(
    *,
    species: tuple[str, ...],
    bundle_sha256: str,
    cache_config: dict[str, Any],
    backbone_name: str,
    head_type: str,
) -> str:
    """Kaggle CPU 環境（インターネット無効）で自己完結動作する推論 Notebook コードを生成する。"""
    return f"""import csv
import hashlib
import os
from io import BytesIO
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import timm
import torch
from torch import nn

SPECIES = {list(species)!r}
BUNDLE_FILENAME = {BUNDLE_FILENAME!r}
BUNDLE_SHA256 = {bundle_sha256!r}
CACHE_CONFIG = {cache_config!r}
BACKBONE_NAME = {backbone_name!r}
HEAD_TYPE = {head_type!r}


def checked_bytes(path: Path, expected_sha256: str) -> bytes:
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {{path}}: {{actual}} != {{expected_sha256}}")
    return raw


class BirdClefNet(nn.Module):
    def __init__(self, backbone_name: str, n_classes: int, head_type: str) -> None:
        super().__init__()
        self.head_type = head_type
        self.encoder = timm.create_model(
            backbone_name,
            pretrained=False,
            in_chans=1,
            num_classes=0,
            global_pool="",
        )
        num_features = int(self.encoder.num_features)
        self.drop = nn.Dropout(0.2)
        if head_type == "avg":
            self.classifier = nn.Linear(num_features, n_classes)
            self.att_conv = None
            self.cls_conv = None
        else:
            self.classifier = None
            self.att_conv = nn.Conv1d(num_features, n_classes, kernel_size=1)
            self.cls_conv = nn.Conv1d(num_features, n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-6)
        feat = self.encoder((x - mean) / std)
        if self.head_type == "avg":
            return self.classifier(self.drop(feat.mean(dim=(2, 3))))
        time_feat = self.drop(feat.mean(dim=2))
        att = torch.softmax(torch.tanh(self.att_conv(time_feat)), dim=-1)
        return (att * self.cls_conv(time_feat)).sum(dim=-1)


def pad_or_crop(wav: np.ndarray, target: int) -> np.ndarray:
    n = len(wav)
    if n == target:
        return wav
    if n > target:
        return wav[:target]
    if n == 0:
        return np.zeros(target, dtype=np.float32)
    reps = (target + n - 1) // n
    return np.tile(wav, reps)[:target].astype(np.float32, copy=False)


def waveform_to_logmel(
    wav: np.ndarray,
    mel_basis: np.ndarray,
    n_fft: int,
    hop_length: int,
    expected_frames: int,
) -> np.ndarray:
    t_wav = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    window = torch.hann_window(n_fft, dtype=torch.float32)
    stft = torch.stft(
        t_wav,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
        return_complex=True,
    )
    power = stft.abs().square()
    mel = torch.matmul(torch.from_numpy(mel_basis), power)
    arr = torch.log(mel.clamp_min(1e-6)).numpy().astype(np.float32, copy=False)
    if arr.shape[1] >= expected_frames:
        arr = arr[:, :expected_frames]
    else:
        arr = np.pad(arr, ((0, 0), (0, expected_frames - arr.shape[1])), mode="edge")
    return np.ascontiguousarray(arr, dtype=np.float32)


input_root = Path(os.environ.get("KUMITE_KAGGLE_INPUT_ROOT", "/kaggle/input"))
out_path = Path(os.environ.get("KUMITE_SUBMISSION_OUT", "submission.csv"))

comp_roots = sorted(
    p for p in input_root.glob("**/birdclef-2023") if (p / "sample_submission.csv").is_file()
)
if len(comp_roots) != 1:
    raise ValueError(f"Expected 1 birdclef-2023 mount under {{input_root}}, found {{comp_roots}}")
comp_root = comp_roots[0]

with (comp_root / "sample_submission.csv").open(encoding="utf-8-sig", newline="") as f:
    header = next(csv.reader(f))
if header != ["row_id", *SPECIES]:
    raise ValueError("sample_submission.csv header mismatch")

bundle_paths = sorted(input_root.rglob(BUNDLE_FILENAME))
if len(bundle_paths) != 1:
    raise ValueError(f"Expected 1 {{BUNDLE_FILENAME}} under {{input_root}}, found {{bundle_paths}}")
bundle_raw = checked_bytes(bundle_paths[0], BUNDLE_SHA256)
payload = torch.load(BytesIO(bundle_raw), map_location="cpu", weights_only=False)
if list(payload["species"]) != SPECIES:
    raise ValueError("Bundle species list mismatch")

torch.set_num_threads(min(4, os.cpu_count() or 1))
device = torch.device("cpu")
models = []
temps = []
for state_dict, temp in zip(payload["fold_states"], payload["fold_temperatures"], strict=True):
    net = BirdClefNet(BACKBONE_NAME, len(SPECIES), HEAD_TYPE).to(device)
    net.load_state_dict(state_dict, strict=True)
    net.eval()
    models.append(net)
    temps.append(float(temp))

sr = int(CACHE_CONFIG["sample_rate"])
n_mels = int(CACHE_CONFIG["n_mels"])
n_fft = int(CACHE_CONFIG["n_fft"])
hop_length = int(CACHE_CONFIG["hop_length"])
fmin = float(CACHE_CONFIG["fmin"])
fmax = float(CACHE_CONFIG["fmax"])
win_sec = int(CACHE_CONFIG["window_seconds"])
win_samples = sr * win_sec
win_frames = win_samples // hop_length
mel_basis = librosa.filters.mel(
    sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
).astype(np.float32)

files = sorted((comp_root / "test_soundscapes").glob("*.ogg"))
if not files:
    raise ValueError("No test_soundscapes/*.ogg found")

all_ids = []
all_probs = []
with torch.no_grad():
    for audio_path in files:
        wav, file_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
        if file_sr != sr:
            mono = librosa.resample(mono, orig_sr=file_sr, target_sr=sr).astype(np.float32)
        total_sec = int(round(len(mono) / sr))
        n_windows = max(1, total_sec // win_sec)
        mels = np.empty((n_windows, n_mels, win_frames), dtype=np.float32)
        for idx in range(n_windows):
            start = idx * win_samples
            end_sec = (idx + 1) * win_sec
            clip = pad_or_crop(mono[start : start + win_samples], win_samples)
            mels[idx] = waveform_to_logmel(clip, mel_basis, n_fft, hop_length, win_frames)
            all_ids.append(f"{{audio_path.stem}}_{{end_sec}}")

        prob_sum = np.zeros((n_windows, len(SPECIES)), dtype=np.float64)
        for start in range(0, n_windows, 64):
            end = min(n_windows, start + 64)
            xb = torch.from_numpy(mels[start:end]).unsqueeze(1)
            for net, temp in zip(models, temps, strict=True):
                if not np.isfinite(temp) or temp <= 0.0:
                    raise ValueError(f"Invalid temperature before postprocess: {{temp}}")
                logits = net(xb).numpy().astype(np.float64)
                if logits.ndim != 2 or logits.shape != (end - start, len(SPECIES)):
                    raise ValueError(
                        f"Unexpected logits shape: {{logits.shape}} != {{(end - start, len(SPECIES))}}"
                    )
                if not np.all(np.isfinite(logits)):
                    raise ValueError("Non-finite logits detected before postprocess")
                probs = 1.0 / (1.0 + np.exp(-np.clip(logits / temp, -60.0, 60.0)))
                prob_sum[start:end] += probs
        all_probs.append((prob_sum / float(len(models))).astype(np.float32))

pred_mat = np.vstack(all_probs)
if not np.all(np.isfinite(pred_mat)) or pred_mat.min() < 0.0 or pred_mat.max() > 1.0:
    raise ValueError("Invalid predicted probabilities")

with out_path.open("w", encoding="utf-8", newline="") as out_f:
    writer = csv.writer(out_f)
    writer.writerow(header)
    for row_id, row_vals in zip(all_ids, pred_mat, strict=True):
        writer.writerow([row_id, *(f"{{float(v):.6f}}" for v in row_vals)])
"""


def write_and_validate_submission_notebook(
    output_dir: Path,
    *,
    species: tuple[str, ...],
    bundle_sha256: str,
    cache_config: dict[str, Any],
    backbone_name: str,
    head_type: str,
    kernel_id: str,
    title: str,
    dataset_sources: tuple[str, ...] = (),
) -> str:
    """提出用 CPU Notebook を書き出し、構造・構文を検証する。"""
    source = build_submission_notebook_source(
        species=species,
        bundle_sha256=bundle_sha256,
        cache_config=cache_config,
        backbone_name=backbone_name,
        head_type=head_type,
    )
    write_cpu_notebook(
        output_dir,
        source,
        kernel_id=kernel_id,
        title=title,
        competition=COMPETITION_SLUG,
    )
    validate_cpu_notebook(
        output_dir,
        source,
        kernel_id=kernel_id,
        title=title,
        competition=COMPETITION_SLUG,
    )
    if dataset_sources:
        meta_path = output_dir / "kernel-metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["dataset_sources"] = list(dataset_sources)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return source


def execute_submission_notebook_locally(
    notebook_path: Path,
    *,
    mock_input_root: Path,
    out_csv: Path,
) -> tuple[list[str], NDArray[np.float32]]:
    """生成した submit.ipynb のコードセルをローカル環境で実際に実行し、出力 CSV を読み戻す。"""
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    if len(cells) != 1:
        raise ValueError(f"Expected single code cell in notebook, got {len(cells)}")
    source = "".join(cells[0]["source"])
    prev_root = os.environ.get("KUMITE_KAGGLE_INPUT_ROOT")
    prev_out = os.environ.get("KUMITE_SUBMISSION_OUT")
    os.environ["KUMITE_KAGGLE_INPUT_ROOT"] = str(mock_input_root)
    os.environ["KUMITE_SUBMISSION_OUT"] = str(out_csv)
    try:
        ns: dict[str, Any] = {}
        exec(compile(source, str(notebook_path), "exec"), ns, ns)
    finally:
        if prev_root is None:
            os.environ.pop("KUMITE_KAGGLE_INPUT_ROOT", None)
        else:
            os.environ["KUMITE_KAGGLE_INPUT_ROOT"] = prev_root
        if prev_out is None:
            os.environ.pop("KUMITE_SUBMISSION_OUT", None)
        else:
            os.environ["KUMITE_SUBMISSION_OUT"] = prev_out

    with out_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise ValueError(f"Empty submission CSV generated: {out_csv}")
    row_ids = [r[0] for r in rows[1:]]
    probs = np.asarray([[float(v) for v in r[1:]] for r in rows[1:]], dtype=np.float32)
    return row_ids, probs
