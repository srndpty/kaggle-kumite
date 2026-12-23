"""モデルと学習。画像（ResNet-18）、点列（1D-CNN + BiLSTM）、学習する格子化 + ResNet-18 の 3 種類を、
同じ学習手順・同じ更新回数で学習する。

- 重みは初期値から学習する（事前学習なし）
- 更新回数は計画の samples_seen で全レシピ共通。学習行が少なければ同じ絵を繰り返し見る
- checkpoint は、内側 holdout の MAP@3 が最大の時点を採る。外側の検証行は受け取らない
"""

from __future__ import annotations

import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from data import Drawings
from metric import check_probabilities, map3
from render import (
    RESAMPLED_FEATURES,
    SEQUENCE_FEATURES,
    build_sequences,
    render_images,
    resample_strokes,
)
from torch import Tensor, nn
from torchvision.models import resnet18

from kumite.provenance import file_sha256

MODEL_KINDS = ("image", "sequence", "raster", "blend")
GRID = 32  # raster の格子。image の最初の畳み込み（stride 2）の出力と同じ大きさ


@dataclass(frozen=True)
class CommonConfig:
    seed: int
    samples_seen: int
    batch_size: int
    checkpoints: int
    lr: float
    weight_decay: float
    warmup_share: float
    image_size: int
    max_points: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RecipeConfig:
    name: str
    description: str
    changed_one_thing: str
    model_kind: str
    per_class: int = 0
    only_recognized: bool = False
    image_mode: str = "shape"
    parents: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.model_kind not in MODEL_KINDS:
            raise ValueError(f"{self.name}: 未知の model_kind {self.model_kind!r}")
        if (self.model_kind == "blend") != bool(self.parents):
            raise ValueError(f"{self.name}: parents は blend にだけ指定します")
        if self.model_kind != "blend" and self.per_class < 1:
            raise ValueError(f"{self.name}: per_class が必要です")

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "parents": list(self.parents)}


def image_net(n_classes: int) -> nn.Module:
    """64px 用の ResNet-18。最初の畳み込みを 3x3 にし、直後の max pooling を外す（最終は 4x4）。"""
    net = resnet18(weights=None, num_classes=n_classes)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
    net.maxpool = nn.MaxPool2d(1)  # 何もしない
    return net


class SequenceNet(nn.Module):
    """点列用。1D-CNN 3 層 → 双方向 LSTM 2 層 → 実在する点だけの平均と最大。"""

    def __init__(self, n_classes: int, width: int = 256) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = SEQUENCE_FEATURES
        for out in (width // 2, width, width):
            layers += [nn.Conv1d(channels, out, 5, padding=2), nn.BatchNorm1d(out), nn.ReLU()]
            channels = out
        self.conv = nn.Sequential(*layers)
        self.rnn = nn.LSTM(width, width, num_layers=2, batch_first=True, bidirectional=True)
        self.head = nn.Linear(4 * width, n_classes)

    def forward(self, x: Tensor, lengths: Tensor) -> Tensor:
        h, _ = self.rnn(self.conv(x.transpose(1, 2)).transpose(1, 2))
        mask = (torch.arange(h.shape[1], device=h.device)[None] < lengths[:, None])[..., None]
        mean = (h * mask).sum(1) / lengths[:, None]
        peak = h.masked_fill(~mask, torch.finfo(h.dtype).min).amax(1)
        return self.head(torch.cat([mean, peak], 1))


class RasterNet(nn.Module):
    """線の上の点の特徴を 1D-CNN で学習し、32×32 の格子に平均して置いてから ResNet-18 に渡す。

    8 位解法の着眼点。描画（手作りの 3 チャネル）と最初の畳み込みだけを置き換え、残りは image_net と同じ。
    """

    def __init__(self, n_classes: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = RESAMPLED_FEATURES
        for dilation in (1, 2, 4, 8):
            layers += [
                nn.Conv1d(channels, 32, 3, padding=dilation, dilation=dilation),
                nn.BatchNorm1d(32),
                nn.ReLU(),
            ]
            channels = 32
        self.points = nn.Sequential(*layers, nn.Conv1d(channels, 64, 1))
        self.net = image_net(n_classes)
        self.net.conv1 = nn.Identity()

    def forward(self, x: Tensor, lengths: Tensor) -> Tensor:
        n, length, _ = x.shape
        h = self.points(x.transpose(1, 2)).transpose(1, 2).float()
        mask = torch.arange(length, device=x.device)[None] < lengths[:, None]
        cell = (x[..., :2] * GRID).long().clamp_(max=GRID - 1)
        base = torch.arange(n, device=x.device)[:, None] * GRID
        index = ((base + cell[..., 1]) * GRID + cell[..., 0])[mask]
        total, count = _sum_by_index(h[mask], index, n * GRID * GRID)
        image = (total / count.clamp(min=1)).view(n, GRID, GRID, -1).permute(0, 3, 1, 2)
        return self.net(image)


def _sum_by_index(values: Tensor, index: Tensor, size: int) -> tuple[Tensor, Tensor]:
    """同じ番号の行の和と件数。GPU の足す順序で値が揺れないよう、ここだけ決定的な実装を使う。"""
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        total = values.new_zeros(size, values.shape[1]).index_add(0, index, values)
    finally:
        torch.use_deterministic_algorithms(before)
    count = values.new_zeros(size, 1).index_add(0, index, values.new_ones(len(index), 1))
    return total, count


def build_model(recipe: RecipeConfig, n_classes: int) -> nn.Module:
    if recipe.model_kind == "image":
        return image_net(n_classes)
    return RasterNet(n_classes) if recipe.model_kind == "raster" else SequenceNet(n_classes)


def make_inputs(
    drawings: Drawings, rows: np.ndarray, recipe: RecipeConfig, common: CommonConfig
) -> tuple[np.ndarray, ...]:
    """モデルへの入力。点列だけから作る（ラベルや付帯情報は引数にない）。"""
    if recipe.model_kind == "image":
        return (render_images(drawings, rows, common.image_size, recipe.image_mode),)
    if recipe.model_kind == "raster":
        return resample_strokes(drawings, rows)
    return build_sequences(drawings, rows, common.max_points)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _forward(model: nn.Module, inputs: tuple[np.ndarray, ...], where: torch.device) -> Tensor:
    tensors = [torch.from_numpy(a).to(where, non_blocking=True) for a in inputs]
    if tensors[0].dtype == torch.uint8:
        tensors[0] = (tensors[0].float() / 255).to(memory_format=torch.channels_last)
    with torch.autocast(where.type, dtype=torch.bfloat16, enabled=where.type == "cuda"):
        logits = model(*tensors)
    return logits.float()


def predict(
    model: nn.Module,
    drawings: Drawings,
    rows: np.ndarray,
    recipe: RecipeConfig,
    common: CommonConfig,
    batch_size: int = 2048,
) -> np.ndarray:
    """(枚数, クラス数) の確率（float32）。平均・採点・checkpoint の選択に渡る前に、ここで検査する。"""
    where = next(model.parameters()).device
    model.eval()
    parts: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            inputs = make_inputs(drawings, rows[start : start + batch_size], recipe, common)
            parts.append(torch.softmax(_forward(model, inputs, where), 1).cpu().numpy())
    prob = np.concatenate(parts)
    check_probabilities(prob, len(rows), prob.shape[1])
    return prob


def batch_positions(n_rows: int, common: CommonConfig, seed: int) -> Generator[np.ndarray]:
    """学習行の位置を、並べ替えを繰り返しながら samples_seen 件ぶん（端数の batch は捨てる）返す。"""
    rng = np.random.default_rng(seed)
    left = np.empty(0, dtype=np.int64)
    for _ in range(total_steps(common)):
        while len(left) < common.batch_size:
            left = np.concatenate([left, rng.permutation(n_rows)])
        yield left[: common.batch_size]
        left = left[common.batch_size :]


def total_steps(common: CommonConfig) -> int:
    return common.samples_seen // common.batch_size


def checkpoint_steps(common: CommonConfig) -> list[int]:
    steps = total_steps(common)
    if steps < common.checkpoints:
        raise ValueError("更新回数が checkpoint の数より少ないです")
    return [steps * (i + 1) // common.checkpoints for i in range(common.checkpoints)]


@dataclass(frozen=True)
class FoldInputs:
    """1 組の学習が受け取るもの全部。外側の検証行は含まない。"""

    train_rows: np.ndarray
    train_label: np.ndarray
    inner_rows: np.ndarray
    inner_label: np.ndarray


def fit(
    inputs: FoldInputs,
    drawings: Drawings,
    recipe: RecipeConfig,
    common: CommonConfig,
    n_classes: int,
    seed: int,
    log_prefix: str = "",
) -> tuple[nn.Module, dict[str, object]]:
    torch.manual_seed(seed)
    where = device()
    model = build_model(recipe, n_classes).to(where)
    if recipe.model_kind != "sequence":
        model = model.to(memory_format=torch.channels_last)  # pyright: ignore[reportCallIssue]
    steps = total_steps(common)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=common.lr, weight_decay=common.weight_decay
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=common.lr, total_steps=steps, pct_start=common.warmup_share
    )
    loss_fn = nn.CrossEntropyLoss()
    marks = set(checkpoint_steps(common))
    label = inputs.train_label.astype(np.int64)

    def load(pos: np.ndarray) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
        return make_inputs(drawings, inputs.train_rows[pos], recipe, common), label[pos]

    best: tuple[float, int, dict[str, Tensor]] | None = None
    history: list[dict[str, float]] = []
    running = torch.zeros((), device=where)
    since = 0
    t0 = time.perf_counter()
    batches = batch_positions(len(inputs.train_rows), common, seed)
    with ThreadPoolExecutor(1) as pool:
        ahead = pool.submit(load, next(batches))
        for step in range(1, steps + 1):
            x, y = ahead.result()
            following = next(batches, None)
            if following is not None:
                ahead = pool.submit(load, following)
            model.train()
            loss = loss_fn(_forward(model, x, where), torch.from_numpy(y).to(where))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            schedule.step()
            running += loss.detach()
            since += 1
            if step in marks:
                score = map3(
                    inputs.inner_label, predict(model, drawings, inputs.inner_rows, recipe, common)
                )
                mean_loss = float(running) / since
                if not np.isfinite(mean_loss):
                    raise ValueError(f"学習損失が有限ではありません（step {step}）")
                history.append({"step": step, "train_loss": mean_loss, "inner_map3": score})
                running.zero_()
                since = 0
                if best is None or score > best[0]:
                    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    best = (score, step, state)
                print(
                    f"{log_prefix} step {step}/{steps} loss={mean_loss:.4f} inner={score:.5f} "
                    f"({step * common.batch_size / (time.perf_counter() - t0):.0f} 枚/s)",
                    flush=True,
                )
    assert best is not None
    model.load_state_dict(best[2])
    return model, {"best_step": best[1], "inner_map3": best[0], "history": history}


# --- 保存 ---


def save_model(path: Path, model: nn.Module) -> None:
    with path.open("wb") as f:
        np.savez(f, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


def load_model(path: Path, recipe: RecipeConfig, n_classes: int) -> nn.Module:
    """重みを読み込む。過不足・形・dtype・有限性を検査する。"""
    model = build_model(recipe, n_classes)
    expected = model.state_dict()
    with np.load(path, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    if set(arrays) != set(expected):
        raise ValueError(f"{path.name}: 重みの名前が一致しません")
    for name, value in arrays.items():
        want = expected[name].cpu().numpy()
        if value.shape != want.shape or value.dtype != want.dtype:
            raise ValueError(f"{path.name}: {name} の形か dtype が違います")
        if not np.isfinite(value).all():
            raise ValueError(f"{path.name}: {name} に NaN または Inf があります")
    model.load_state_dict({k: torch.from_numpy(v) for k, v in arrays.items()}, strict=True)
    model = model.to(device())
    if recipe.model_kind != "sequence":
        model = model.to(memory_format=torch.channels_last)  # pyright: ignore[reportCallIssue]
    return model


def validate_model_file(path: Path, settings: Any = None) -> dict[str, str]:
    """成果物契約の検証器。settings は model_kind と n_classes。"""
    recipe = RecipeConfig("validator", "", "", str(settings["model_kind"]), per_class=1)
    load_model(path, recipe, int(settings["n_classes"]))
    return {path.name: file_sha256(path)}
