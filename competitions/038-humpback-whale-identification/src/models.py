"""埋め込みモデル、学習、保存と読み込み。重みファイルは `fetch_weights.py` で置く。"""

from __future__ import annotations

import math
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import timm
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import Tensor, nn

from kumite.contracts import PinnedAsset
from kumite.provenance import file_sha256

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
LOSSES = ("softmax", "arcface", "frozen")
WEIGHTS_DIR = Path("data") / "weights"


@dataclass(frozen=True)
class CommonConfig:
    seed: int
    epochs: int
    batch_size: int
    lr: float  # 事前学習した部分の最大学習率
    head_lr_scale: float  # 新しい層の学習率の倍率
    weight_decay: float
    warmup_share: float
    embedding: int
    scale: float  # ArcFace の s
    margin: float  # ArcFace の m（ラジアン）
    new_per_batch: int  # new_whale を使うレシピで、個体の画像に加える枚数
    new_cosine: float  # new_whale と個体の中心の類似度を、これより下げる
    backbone: str
    weights_repo: str
    weights_revision: str
    weights_sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RecipeConfig:
    name: str
    description: str
    changed_one_thing: str
    loss: str
    use_new_whale: bool = False
    hflip: bool = False
    aggregate: str = "max"  # max: 最も似た 1 枚 / mean: 個体の平均ベクトル
    parent: str = ""  # 指定すると学習せず、親のモデルを使う

    def __post_init__(self) -> None:
        if self.loss not in LOSSES or self.aggregate not in ("max", "mean"):
            raise ValueError(f"{self.name}: loss か aggregate が不正です")
        if self.use_new_whale and self.loss != "arcface":
            raise ValueError(f"{self.name}: new_whale の損失は arcface のときだけ使えます")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FoldInputs:
    """1 fold の学習が受け取るもの全部。内側と外側のクエリは含まない。"""

    rows: np.ndarray
    label: np.ndarray
    new_rows: np.ndarray


class Embedder(nn.Module):
    """画像 → 埋め込み。frozen は ImageNet の特徴（平均プーリング）をそのまま返す。"""

    def __init__(self, backbone: str, embedding: int, frozen: bool) -> None:
        super().__init__()
        self.encoder = timm.create_model(backbone, pretrained=False, num_classes=0)
        width = int(cast(int, self.encoder.num_features))
        self.neck = (
            nn.Identity()
            if frozen
            else nn.Sequential(
                nn.BatchNorm1d(width),
                nn.Linear(width, embedding, bias=False),
                nn.BatchNorm1d(embedding),
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.neck(self.encoder(x))


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- 事前学習の重み ---


def weights_asset(common: CommonConfig) -> PinnedAsset:
    return PinnedAsset(
        name="imagenet-weights",
        source_url=f"https://huggingface.co/{common.weights_repo}",
        revision=common.weights_revision,
        files={f"{common.backbone}.safetensors": common.weights_sha256},
        hash_origin="local_observed",
    )


def weights_path(root: Path, common: CommonConfig) -> Path:
    return root / WEIGHTS_DIR / f"{common.backbone}.safetensors"


def load_pretrained(encoder: nn.Module, path: Path) -> dict[str, object]:
    """分類層以外の過不足なく読み込めたこと、有限であること、重みが実際に入ったことを確かめる。"""
    state = load_file(path)
    classifier = {k for k in state if k.startswith("fc.")}
    state = {k: v for k, v in state.items() if k not in classifier}
    expected = encoder.state_dict()
    # num_batches_tracked は配布ファイルに無いことがある（推論にも学習にも値を使わない）
    missing = {k for k in expected.keys() - state.keys() if not k.endswith("num_batches_tracked")}
    unexpected = state.keys() - expected.keys()
    if missing or unexpected:
        raise ValueError(f"重みの名前に過不足があります: {sorted(missing)}, {sorted(unexpected)}")
    if not all(bool(torch.isfinite(v).all()) for v in state.values()):
        raise ValueError("事前学習の重みに NaN または Inf があります")
    encoder.load_state_dict(state, strict=False)
    loaded = encoder.state_dict()
    if any(not torch.equal(loaded[k].cpu(), v) for k, v in state.items()):
        raise ValueError("読み込んだ重みが配布ファイルと一致しません")
    storages = [p.data_ptr() for p in encoder.parameters()]
    if len(set(storages)) != len(storages):
        raise ValueError("別々のはずの重みが、同じ領域を共有しています")
    return {"tensors": len(state), "ignored": sorted(classifier)}


def build_pretrained(
    root: Path, recipe: RecipeConfig, common: CommonConfig
) -> tuple[Embedder, dict[str, object]]:
    model = Embedder(common.backbone, common.embedding, recipe.loss == "frozen")
    info = load_pretrained(model.encoder, weights_path(root, common))
    return model, info


# --- 学習 ---


def augment(x: Tensor, hflip: bool, generator: torch.Generator) -> Tensor:
    """[0, 1] の画像に、小さな回転・拡大縮小・せん断・平行移動・明るさ・コントラスト・白黒化をかける。"""
    n = len(x)

    def uniform(low: float, high: float) -> Tensor:
        return torch.rand(n, device=x.device, generator=generator) * (high - low) + low

    angle = uniform(-10, 10) * math.pi / 180
    zoom_x, zoom_y, shear = uniform(0.85, 1.1), uniform(0.85, 1.1), uniform(-0.1, 0.1)
    ratio = x.shape[3] / x.shape[2]  # 正規化座標は縦横で縮尺が違うので、回転を画素の上で行う
    sign = torch.where(uniform(0, 1) < 0.5, -1.0, 1.0) if hflip else torch.ones_like(angle)
    theta = torch.stack(
        [
            torch.stack(
                [
                    sign * torch.cos(angle) * zoom_x,
                    (shear - torch.sin(angle)) * zoom_y / ratio,
                    uniform(-0.05, 0.05),
                ],
                dim=1,
            ),
            torch.stack(
                [
                    sign * torch.sin(angle) * zoom_x * ratio,
                    torch.cos(angle) * zoom_y,
                    uniform(-0.05, 0.05),
                ],
                dim=1,
            ),
        ],
        dim=1,
    )
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    gray = x.mean(dim=1, keepdim=True)
    x = torch.where((uniform(0, 1) < 0.3)[:, None, None, None], gray, x)
    center = x.mean(dim=(1, 2, 3), keepdim=True)
    contrast, brightness = uniform(0.8, 1.2), uniform(-0.1, 0.1)
    x = (x - center) * contrast[:, None, None, None] + center + brightness[:, None, None, None]
    return x.clamp(0, 1)


def to_tensor(images: np.ndarray, where: torch.device) -> Tensor:
    x = torch.from_numpy(images).to(where, non_blocking=True).permute(0, 3, 1, 2)
    return x.float().div_(255).to(memory_format=torch.channels_last)


def normalize(x: Tensor) -> Tensor:
    mean = torch.tensor(MEAN, device=x.device)[None, :, None, None]
    return (x - mean) / torch.tensor(STD, device=x.device)[None, :, None, None]


class Head(nn.Module):
    """softmax: 埋め込み → 線形層。arcface: 正規化した埋め込みと個体の中心の角度に余白を足す。"""

    def __init__(self, n_ids: int, recipe: RecipeConfig, common: CommonConfig) -> None:
        super().__init__()
        self.arcface, self.common = recipe.loss == "arcface", common
        self.weight = nn.Parameter(torch.empty(n_ids, common.embedding))
        nn.init.normal_(self.weight, std=0.01)

    def forward(self, embedding: Tensor, label: Tensor, new_embedding: Tensor) -> Tensor:
        """個体の画像の平均損失。new_whale があれば、その平均損失を枚数の比で足す。"""
        if not self.arcface:
            return F.cross_entropy(embedding @ self.weight.T, label)
        s, m = self.common.scale, self.common.margin
        centers = F.normalize(self.weight)
        cosine = F.normalize(embedding) @ centers.T
        target = cosine.gather(1, label[:, None]).clamp(-1 + 1e-6, 1 - 1e-6)
        # θ + m が π を超えると cos が増加に転じるので、その範囲は直線でつなぐ
        shifted = torch.where(
            target > math.cos(math.pi - m),
            torch.cos(torch.acos(target) + m),
            target - math.sin(math.pi - m) * m,
        )
        loss = F.cross_entropy(s * cosine.scatter(1, label[:, None], shifted), label)
        if len(new_embedding):
            # 「どの個体でもない」に固定の点数を与えた softmax。全個体の中心から遠いほど小さい
            other = s * (F.normalize(new_embedding) @ centers.T)
            floor = other.new_full((len(other), 1), s * self.common.new_cosine)
            reject = torch.logsumexp(torch.cat([other, floor], 1), 1) - floor[:, 0]
            loss = loss + reject.mean() * len(new_embedding) / len(embedding)
        return loss


def batches(n: int, size: int, steps: int, rng: np.random.Generator) -> Generator[np.ndarray]:
    """0〜n-1 の並べ替えを続けて取り出す。"""
    left = np.empty(0, dtype=np.int64)
    for _ in range(steps):
        while len(left) < size:
            left = np.concatenate([left, rng.permutation(n)])
        yield left[:size]
        left = left[size:]


def total_steps(n_rows: int, common: CommonConfig) -> int:
    return max(1, n_rows * common.epochs // common.batch_size)


def fit(
    inputs: FoldInputs,
    images: np.ndarray,
    root: Path,
    recipe: RecipeConfig,
    common: CommonConfig,
    n_ids: int,
    seed: int,
    log_prefix: str = "",
    max_steps: int | None = None,
) -> tuple[Embedder, dict[str, object]]:
    """固定の更新回数だけ学習し、最後の重みを返す。検証の値は受け取らない。"""
    torch.manual_seed(seed)
    where = device()
    model, _ = build_pretrained(root, recipe, common)
    model = model.to(where).to(memory_format=torch.channels_last)  # pyright: ignore[reportCallIssue]
    head = Head(n_ids, recipe, common).to(where)
    steps = total_steps(len(inputs.rows), common)
    fast = common.lr * common.head_lr_scale
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.encoder.parameters()), "lr": common.lr},
            {"params": [*model.neck.parameters(), *head.parameters()], "lr": fast},
        ],
        weight_decay=common.weight_decay,
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[common.lr, fast], total_steps=steps, pct_start=common.warmup_share
    )
    rng, new_rng = np.random.default_rng(seed), np.random.default_rng([seed, 1])
    generator = torch.Generator(where).manual_seed(seed)
    n_new = common.new_per_batch if len(inputs.new_rows) else 0
    order = batches(len(inputs.rows), common.batch_size, steps, rng)
    new_order = batches(max(len(inputs.new_rows), 1), n_new, steps, new_rng)

    def load(item: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        rows = np.concatenate([inputs.rows[item[0]], inputs.new_rows[item[1]] if n_new else []])
        return images[rows.astype(np.int64)], inputs.label[item[0]]

    plan = zip(order, new_order, strict=True)
    history: list[dict[str, float]] = []
    running, since, t0 = torch.zeros((), device=where), 0, time.perf_counter()
    marks = {steps * (i + 1) // 10 for i in range(10)}
    last = min(steps, max_steps or steps)
    model.train()
    with ThreadPoolExecutor(1) as pool:
        ahead = pool.submit(load, next(plan))
        for step in range(1, last + 1):
            raw, label = ahead.result()
            if (following := next(plan, None)) is not None:
                ahead = pool.submit(load, following)
            x = normalize(augment(to_tensor(raw, where), recipe.hflip, generator))
            with torch.autocast(where.type, dtype=torch.bfloat16, enabled=where.type == "cuda"):
                embedding = model(x)
            embedding = embedding.float()
            k = len(label)
            loss = head(embedding[:k], torch.from_numpy(label).to(where), embedding[k:])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([*model.parameters(), *head.parameters()], 5.0)
            optimizer.step()
            schedule.step()
            running += loss.detach()
            since += 1
            if step in marks or step == last:
                mean_loss = float(running) / since
                if not math.isfinite(mean_loss):
                    raise ValueError(f"学習損失が有限ではありません（step {step}）")
                history.append({"step": step, "train_loss": mean_loss})
                running.zero_()
                since = 0
                speed = step * common.batch_size / (time.perf_counter() - t0)
                print(
                    f"{log_prefix} {step}/{steps} loss={mean_loss:.4f} ({speed:.0f} 枚/s)",
                    flush=True,
                )
    return model.eval(), {"steps": last, "history": history}


# --- 推論 ---


def embed(
    model: Embedder, images: np.ndarray, rows: np.ndarray, batch_size: int = 128
) -> np.ndarray:
    """長さ 1 の埋め込み（float32）。後段で順位に変わる前に、有限で長さが 0 でないことを確かめる。"""
    where = next(model.parameters()).device
    model.eval()
    parts: list[np.ndarray] = []
    # 既定の畳み込み（TF32）は、batch の枚数が変わると 1e-3 近くずれる。僅差の順位が揺れないよう切る
    exact = torch.backends.cudnn.flags(
        enabled=True, benchmark=False, deterministic=True, allow_tf32=False
    )
    with exact, torch.inference_mode(), ThreadPoolExecutor(1) as pool:
        chunks = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
        for raw in pool.map(lambda c: images[c], chunks):
            parts.append(model(normalize(to_tensor(raw, where))).cpu().numpy())
    vectors = np.concatenate(parts).astype(np.float32)
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or (norm < 1e-6).any():
        raise ValueError("埋め込みに NaN・Inf・長さ 0 の行があります")
    return vectors / norm


# --- 保存 ---


def save_model(path: Path, model: nn.Module) -> None:
    with path.open("wb") as f:
        np.savez(f, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


def load_model(path: Path, backbone: str, embedding: int, frozen: bool) -> Embedder:
    """保存した重みを読む。名前の過不足・形・dtype・有限性を検査する。"""
    model = Embedder(backbone, embedding, frozen)
    expected = model.state_dict()
    with np.load(path, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    if set(arrays) != set(expected):
        raise ValueError(f"{path.name}: 重みの名前が一致しません")
    for name, value in arrays.items():
        want = expected[name].numpy()
        if value.shape != want.shape or value.dtype != want.dtype:
            raise ValueError(f"{path.name}: {name} の形か dtype が違います")
        if not np.isfinite(value).all():
            raise ValueError(f"{path.name}: {name} に NaN または Inf があります")
    model.load_state_dict({k: torch.from_numpy(v) for k, v in arrays.items()}, strict=True)
    model = model.to(device()).to(memory_format=torch.channels_last)  # pyright: ignore[reportCallIssue]
    return model.eval()


def validate_model_file(path: Path, settings: Any = None) -> dict[str, str]:
    """成果物契約の検証器。settings は backbone・embedding・frozen。"""
    load_model(
        path, str(settings["backbone"]), int(settings["embedding"]), bool(settings["frozen"])
    )
    return {"weights": file_sha256(path)}
