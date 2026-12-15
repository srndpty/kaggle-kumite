"""#067 の入力組み立て・学習・推論。CV（fold ごと）と Kaggle 推論で共有する。

入力方式
- whole（E00〜E02）: 条件群に対応する種別の代表シリーズ全体を、等間隔に選んだスライスをチャネルにして入力する
- crop（E03・E04）: Sagittal T2 の局所化器で 5 レベルの脊柱管の点を予測し、患者座標を介して各シリーズで
  その点の周辺を切り出す

切り出しの位置（レビュー P1-2 への対応として学習前に固定）
- 分類器の学習: 学習 study の脊柱管の正解座標（患者座標に変換）に、拡張で位置ジッター（±12.5%）をかける
- 分類器の検証: その fold の学習 study だけで学習した局所化器の予測点。検証 study の正解座標は使わない
- Kaggle 推論: 各 fold の局所化器の予測点と、その fold の分類器の組で予測し、確率を平均する
- 学習 study で、あるレベルの脊柱管の正解座標が無いときは、そのレベルを学習から外す
- 座標が Sagittal T1 に付いている 5 件も、患者座標に変換して同じ規則で扱う
- 切り出しが画像の外にはみ出した部分は 0 で埋める
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F
from dicom_io import SIZE, from_cache_xy, project, to_cache_xy, to_world
from labels import GROUP_MASKS, GROUPS, LEVELS, MISSING
from metric import SAMPLE_WEIGHTS, validate_predictions
from nets import Classifier, Localizer, soft_argmax
from routing import AXIAL, ROUTES, SAG_T1, SAG_T2, Key, primary

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
GROUP_INDEX = {g: np.flatnonzero(GROUP_MASKS[g]) for g in GROUPS}
WHOLE_DEPTH = {SAG_T2: 16, SAG_T1: 16, AXIAL: 32}
WHOLE_OUT = 256
CROP_SIZE = {"spinal": 96, "foraminal": 96, "subarticular": 128}
CROP_CONTEXT = 1.5
CROP_OUT = 128
FORAMINAL_DEPTH = 16
NEIGHBOURS = 2
LOCALIZER_STRIDE = 8


@dataclass(frozen=True)
class Training:
    epochs: int
    batch: int
    lr: float


WHOLE_TRAINING = Training(epochs=12, batch=16, lr=5e-4)
CROP_TRAINING = Training(epochs=8, batch=64, lr=5e-4)
LOCALIZER_TRAINING = Training(epochs=15, batch=16, lr=5e-4)


class Source(Protocol):
    def series(self, study: int, series: int) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass
class Tracking:
    """実際に読んだシリーズを (範囲, study, 条件群, 役割) ごとに記録する（`routing.check_series_routing` 用）。

    範囲（scope）は読んだ工程。crop 方式では fold ごとの学習（`f0/train`）と検証（`f0/valid`）を分け、
    学習側で読んだシリーズが検証側の読み落としを覆い隠さないようにする。
    """

    source: Source
    scope: str = ""
    reads: dict[tuple[str, Key], list[int]] = field(
        default_factory=dict[tuple[str, Key], list[int]]
    )

    def read(self, key: Key, study: int, sid: int) -> tuple[np.ndarray, np.ndarray]:
        ids = self.reads.setdefault((self.scope, key), [])
        if sid not in ids:
            ids.append(sid)
        return self.source.series(study, sid)

    def assignment(
        self, scope: str = "", studies: Collection[int] | None = None
    ) -> dict[Key, tuple[int, ...]]:
        """範囲 scope で読んだ割り当て。studies を渡すとその study だけに絞る。"""
        return {
            key: tuple(ids)
            for (s, key), ids in self.reads.items()
            if s == scope and (studies is None or key[0] in studies)
        }


SeriesTable = Mapping[int, Mapping[str, list[int]]]
Counts = Mapping[tuple[int, int], int]


# ---------------------------------------------------------------- 入力の組み立て


def _stack(rows: list[np.ndarray]) -> np.ndarray:
    """入力を作れた study が 0 件なら長さ 0 の配列を返す（呼び出し側は推論ごと飛ばして頻度予測を残す）。"""
    return np.stack(rows) if rows else np.empty((0,), np.uint8)


def evenly(n: int, depth: int) -> np.ndarray:
    return np.linspace(0, n - 1, depth).round().astype(int)


def whole_inputs(
    track: Tracking, series: SeriesTable, counts: Counts, studies: Sequence[int], group: str
) -> tuple[np.ndarray, list[int]]:
    """(該当 study 数, depth, SIZE, SIZE) uint8 と、入力を作れた study の位置。"""
    kind = ROUTES[group]
    rows, keep = [], []
    for i, study in enumerate(studies):
        sid = primary(series, counts, study, kind)
        if sid is None:
            continue
        pixels, _ = track.read((study, group, "input"), study, sid)
        rows.append(np.asarray(pixels[evenly(len(pixels), WHOLE_DEPTH[kind])]))
        keep.append(i)
    return _stack(rows), keep


def window(pixels: np.ndarray, slices: np.ndarray, cx: float, cy: float, size: int) -> np.ndarray:
    """slices の各スライスから (cx, cy) 中心・一辺 size の領域を切り出す（外側は 0）。"""
    half = size // 2
    x0, y0 = round(float(cx)) - half, round(float(cy)) - half
    out = np.zeros((len(slices), size, size), dtype=np.uint8)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + size, SIZE), min(y0 + size, SIZE)
    if sx1 > sx0 and sy1 > sy0:
        out[:, sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = pixels[slices][:, sy0:sy1, sx0:sx1]
    return out


def _nearest(geometry: np.ndarray, point: np.ndarray) -> tuple[int, float, float, float]:
    distance, x, y = project(geometry, point)
    i = int(np.argmin(distance))
    cx, cy = to_cache_xy(geometry, i, float(x[i]), float(y[i]))
    return i, cx, cy, float(distance[i])


def _neighbours(i: int, n: int) -> np.ndarray:
    return np.clip(np.arange(i - NEIGHBOURS, i + NEIGHBOURS + 1), 0, n - 1)


def crop_kind(
    track: Tracking,
    key: Key,
    study: int,
    sids: Sequence[int],
    kind: str,
    point: np.ndarray,
    size: int,
) -> tuple[np.ndarray, float]:
    """種別 kind のシリーズ群から、患者座標 point の周辺を切り出す。戻り値の 2 番目は平面までの距離 mm。"""
    region = int(size * CROP_CONTEXT)
    if kind == AXIAL:
        best: tuple[float, int, int, float, float] | None = None
        for sid in sids:
            _, geometry = track.read(key, study, sid)
            i, cx, cy, d = _nearest(geometry, point)
            if best is None or d < best[0]:
                best = (d, sid, i, cx, cy)
        assert best is not None
        d, sid, i, cx, cy = best
        pixels, _ = track.read(key, study, sid)
        return window(pixels, _neighbours(i, len(pixels)), cx, cy, region), d
    (sid,) = sids
    pixels, geometry = track.read(key, study, sid)
    i, cx, cy, d = _nearest(geometry, point)
    slices = _neighbours(i, len(pixels)) if kind == SAG_T2 else evenly(len(pixels), FORAMINAL_DEPTH)
    return window(pixels, slices, cx, cy, region), d


CROP_KIND = {"spinal": SAG_T2, "foraminal": SAG_T1, "subarticular": AXIAL}
CROP_CHANNELS = {
    "spinal": 2 * NEIGHBOURS + 1,
    "foraminal": FORAMINAL_DEPTH,
    "subarticular": 2 * NEIGHBOURS + 1,
}
ALL_CHANNELS = sum(CROP_CHANNELS.values())
ALL_SIZE = 128


def crop_inputs(
    track: Tracking,
    series: SeriesTable,
    counts: Counts,
    study: int,
    group: str,
    points: np.ndarray,
    level_mask: np.ndarray,
    all_kinds: bool,
) -> tuple[np.ndarray, list[float]] | None:
    """study の 5 レベル分の切り出し (levels, C, R, R)。必要なシリーズが無ければ None（頻度予測へ）。"""
    locator = primary(series, counts, study, SAG_T2)
    routed_kind = CROP_KIND[group]
    routed = (
        list(series[study].get(AXIAL, []))
        if routed_kind == AXIAL
        else [primary(series, counts, study, routed_kind)]
    )
    if locator is None or not routed or routed[0] is None:
        return None
    track.read((study, group, "locator"), study, locator)
    kinds = (SAG_T2, SAG_T1, AXIAL) if all_kinds else (routed_kind,)
    sizes = {k: (ALL_SIZE if all_kinds else CROP_SIZE[group]) for k in kinds}
    crops, distances = [], []
    for level in np.flatnonzero(level_mask):
        parts = []
        for kind in kinds:
            group_of_kind = next(g for g, k in CROP_KIND.items() if k == kind)
            sids = (
                list(series[study].get(AXIAL, []))
                if kind == AXIAL
                else [primary(series, counts, study, kind)]
            )
            if not sids or sids[0] is None:
                region = int(sizes[kind] * CROP_CONTEXT)
                parts.append(
                    np.zeros((CROP_CHANNELS[group_of_kind], region, region), dtype=np.uint8)
                )
                continue
            window, d = crop_kind(
                track,
                (study, group, "input"),
                study,
                [s for s in sids if s is not None],
                kind,
                points[level],
                sizes[kind],
            )
            parts.append(window)
            if kind == routed_kind:
                distances.append(d)
        crops.append(np.concatenate(parts))
    return np.stack(crops), distances


# ---------------------------------------------------------------- 拡張と学習


def _theta(batch: int, frac: float, train: bool, generator: torch.Generator) -> torch.Tensor:
    if train:
        scale = torch.empty(batch).uniform_(0.9, 1.1, generator=generator)
        angle = torch.empty(batch).uniform_(-0.17, 0.17, generator=generator)
        shift = torch.empty(batch, 2).uniform_(-0.125, 0.125, generator=generator)
    else:
        scale, angle, shift = torch.ones(batch), torch.zeros(batch), torch.zeros(batch, 2)
    cos, sin = torch.cos(angle) * scale * frac, torch.sin(angle) * scale * frac
    return torch.stack(
        [torch.stack([cos, -sin, shift[:, 0]], 1), torch.stack([sin, cos, shift[:, 1]], 1)], 1
    )


def transform(
    x: np.ndarray, out: int, frac: float, train: bool, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 (B, C, H, W) → 正規化した (B, C, out, out)。中央 frac の範囲を見る。戻り値の 2 番目は theta。"""
    tensor = torch.from_numpy(np.ascontiguousarray(x)).to(DEVICE).float().div_(255)
    theta = _theta(len(x), frac, train, generator)
    grid = F.affine_grid(theta.to(DEVICE), [len(x), x.shape[1], out, out], align_corners=False)
    image = F.grid_sample(tensor, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if train:
        gain = torch.empty(len(x), 1, 1, 1).uniform_(0.85, 1.15, generator=generator).to(DEVICE)
        bias = torch.empty(len(x), 1, 1, 1).uniform_(-0.05, 0.05, generator=generator).to(DEVICE)
        image = image * gain + bias
    return (image - 0.5) / 0.25, theta


def severity_loss(logits: torch.Tensor, labels: torch.Tensor, weighted: bool) -> torch.Tensor:
    valid = labels != MISSING
    target = labels.clamp(min=0)
    ce = F.cross_entropy(logits.reshape(-1, 3), target.reshape(-1), reduction="none").view_as(
        labels
    )
    w = (
        torch.as_tensor(SAMPLE_WEIGHTS, device=logits.device, dtype=logits.dtype)[target]
        if weighted
        else torch.ones_like(ce)
    )
    w = w * valid
    return (ce * w).sum() / w.sum().clamp(min=1e-6)


def _schedule(optimizer: torch.optim.Optimizer, total: int) -> torch.optim.lr_scheduler.LRScheduler:
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=optimizer.param_groups[0]["lr"], total_steps=total, pct_start=0.1
    )


def fit_classifier(
    model: Classifier,
    x: np.ndarray,
    y: np.ndarray,
    *,
    out: int,
    frac: float,
    weighted: bool,
    training: Training,
    seed: int,
) -> Classifier:
    generator = torch.Generator().manual_seed(seed)
    model.to(DEVICE).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=training.lr, weight_decay=1e-4)
    steps = (len(x) + training.batch - 1) // training.batch
    scheduler = _schedule(optimizer, steps * training.epochs)
    for _ in range(training.epochs):
        order = torch.randperm(len(x), generator=generator).numpy()
        for b in range(steps):
            idx = np.sort(order[b * training.batch : (b + 1) * training.batch])
            images, _ = transform(x[idx], out, frac, True, generator)
            labels = torch.from_numpy(y[idx].astype(np.int64)).to(DEVICE)
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                logits = model(images)
            loss = severity_loss(logits.float(), labels, weighted)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
    return model.eval()


@torch.no_grad()
def predict_classifier(
    model: Classifier, x: np.ndarray, *, out: int, frac: float, batch: int = 32
) -> np.ndarray:
    """未補正の重症度確率 (N, outputs, 3) float64。推論は float32 で行う。"""
    model.to(DEVICE).eval()
    generator = torch.Generator().manual_seed(0)
    parts = []
    for b in range(0, len(x), batch):
        images, _ = transform(x[b : b + batch], out, frac, False, generator)
        parts.append(model(images).float().softmax(-1).double().cpu().numpy())
    return np.concatenate(parts)


def localizer_inputs(
    track: Tracking, series: SeriesTable, counts: Counts, studies: Sequence[int]
) -> tuple[np.ndarray, list[int], list[np.ndarray]]:
    """Sagittal T2 代表の中央 3 枚と、中央スライスの geometry（予測点を患者座標へ戻す用）。"""
    rows, keep, geometries = [], [], []
    for i, study in enumerate(studies):
        sid = primary(series, counts, study, SAG_T2)
        if sid is None:
            continue
        pixels, geometry = track.read((study, "spinal", "locator"), study, sid)
        mid = len(pixels) // 2
        rows.append(np.asarray(pixels[_neighbours(mid, len(pixels))[1:-1]]))
        keep.append(i)
        geometries.append(geometry[mid : mid + 1])
    return _stack(rows), keep, geometries


def localizer_targets(geometries: Sequence[np.ndarray], world: np.ndarray) -> np.ndarray:
    """正解の患者座標 (N, 5, 3)（欠損は NaN）を中央スライス上の縮尺座標 (N, 5, 2) に投影する。"""
    targets = np.full((len(geometries), len(LEVELS), 2), np.nan)
    for n, geometry in enumerate(geometries):
        for level in range(len(LEVELS)):
            if np.isfinite(world[n, level]).all():
                _, x, y = project(geometry, world[n, level])
                targets[n, level] = to_cache_xy(geometry, 0, float(x[0]), float(y[0]))
    return targets


def _heatmap_target(points: torch.Tensor, h: int, sigma: float = 1.5) -> torch.Tensor:
    cells = (torch.arange(h, device=points.device, dtype=torch.float32) + 0.5) * LOCALIZER_STRIDE
    dx = (cells[None, None, :] - points[..., 0:1]) / LOCALIZER_STRIDE
    dy = (cells[None, None, :] - points[..., 1:2]) / LOCALIZER_STRIDE
    target = torch.exp(-(dy[..., :, None] ** 2 + dx[..., None, :] ** 2) / (2 * sigma**2))
    return target / target.flatten(2).sum(-1).clamp(min=1e-12)[..., None, None]


def transform_points(points: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """入力の縮尺座標を、拡張後の出力画像（SIZE×SIZE）の座標へ写す。"""
    normalized = points / SIZE * 2 - 1
    a, t = theta[:, :, :2].to(points.device), theta[:, :, 2].to(points.device)
    out = torch.linalg.solve(a[:, None], (normalized - t[:, None])[..., None])[..., 0]
    return (out + 1) / 2 * SIZE


def fit_localizer(
    model: Localizer, x: np.ndarray, targets: np.ndarray, training: Training, seed: int
) -> Localizer:
    generator = torch.Generator().manual_seed(seed)
    model.to(DEVICE).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=training.lr, weight_decay=1e-4)
    steps = (len(x) + training.batch - 1) // training.batch
    scheduler = _schedule(optimizer, steps * training.epochs)
    for _ in range(training.epochs):
        order = torch.randperm(len(x), generator=generator).numpy()
        for b in range(steps):
            idx = np.sort(order[b * training.batch : (b + 1) * training.batch])
            images, theta = transform(x[idx], SIZE, 1.0, True, generator)
            points = torch.from_numpy(targets[idx]).float().to(DEVICE)
            valid = torch.isfinite(points).all(-1)
            moved = transform_points(torch.nan_to_num(points), theta)
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                heat = model(images)
            log_prob = heat.float().flatten(2).log_softmax(-1)
            target = _heatmap_target(moved, heat.shape[-1]).flatten(2)
            loss = -((target * log_prob).sum(-1) * valid).sum() / valid.sum().clamp(min=1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
    return model.eval()


@torch.no_grad()
def predict_points(
    model: Localizer, x: np.ndarray, geometries: Sequence[np.ndarray], batch: int = 16
) -> np.ndarray:
    """局所化器の予測を患者座標 (N, 5, 3) で返す。"""
    model.to(DEVICE).eval()
    generator = torch.Generator().manual_seed(0)
    cache_xy = []
    for b in range(0, len(x), batch):
        images, _ = transform(x[b : b + batch], SIZE, 1.0, False, generator)
        cache_xy.append(soft_argmax(model(images).float()).double().cpu().numpy())
    xy = np.concatenate(cache_xy)
    world = np.empty((len(x), len(LEVELS), 3))
    for n, geometry in enumerate(geometries):
        for level in range(len(LEVELS)):
            px, py = from_cache_xy(geometry, 0, float(xy[n, level, 0]), float(xy[n, level, 1]))
            world[n, level] = to_world(geometry, 0, px, py)
    return world


# ---------------------------------------------------------------- 後処理と頻度予測


def reweight(probs: np.ndarray) -> np.ndarray:
    """重み付き LogLoss の最適解 p ∝ w·q（w = 1, 2, 4）。"""
    weighted = probs * SAMPLE_WEIGHTS
    return weighted / weighted.sum(axis=-1, keepdims=True)


def prior(grades: np.ndarray) -> np.ndarray:
    """学習側の部位別の重症度頻度 (25, 3)。"""
    counts = np.stack([(grades == k).sum(axis=0) for k in range(3)], axis=1).astype(float)
    return counts / counts.sum(axis=1, keepdims=True)


def group_labels(grades: np.ndarray, group: str) -> np.ndarray:
    return grades[:, GROUP_INDEX[group]]


def level_outputs(group: str) -> list[list[int]]:
    """crop 方式の 1 サンプル（1 レベル）の出力が対応する部位の添字。"""
    index = GROUP_INDEX[group]
    sides = len(index) // len(LEVELS)
    return [
        [int(index[s * len(LEVELS) + level]) for s in range(sides)] for level in range(len(LEVELS))
    ]


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def classifier_for(
    group: str, channels: int, weights: Path | None, crop: bool, shared: bool = False
) -> Classifier:
    """shared は左右共有（crop 方式の foraminal・subarticular だけ）。出力は 1 側分になる。"""
    outputs = 1 if shared else len(GROUP_INDEX[group]) // (len(LEVELS) if crop else 1)
    return Classifier(channels, outputs, weights)


def seeded_classifier(
    seed: int,
    group: str,
    channels: int,
    weights: Path | None,
    crop: bool,
    shared: bool = False,
) -> Classifier:
    """seed を設定してから分類器を作る。事前学習重みに無い出力層の初期値を seed だけで決めるため。"""
    seed_everything(seed)
    return classifier_for(group, channels, weights, crop, shared)


SIDED = ("foraminal", "subarticular")


def mirror(group: str, x: np.ndarray) -> np.ndarray:
    """切り出し (N, C, R, R) の左右を入れ替える。

    Sagittal T1 はスライスが患者の右→左の順なので順序を逆にし、Axial T2 は画像の左右（患者の左右）を反転する。
    """
    if group == "foraminal":
        return np.ascontiguousarray(x[:, ::-1])
    if group == "subarticular":
        return np.ascontiguousarray(x[..., ::-1])
    raise ValueError(f"左右のない条件群です: {group}")


def shared_pairs(group: str, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """左右共有の学習データ。元の切り出しに左のラベル、反転した切り出しに右のラベルを付ける。"""
    return np.concatenate([x, mirror(group, x)]), np.concatenate([y[:, :1], y[:, 1:2]])


def predict_sides(
    model: Classifier, x: np.ndarray, group: str, shared: bool, *, out: int, frac: float
) -> np.ndarray:
    """crop 方式の予測 (N, 側, 3)。左右共有なら右側は反転した切り出しの予測。"""
    if not shared:
        return predict_classifier(model, x, out=out, frac=frac)
    left = predict_classifier(model, x, out=out, frac=frac)
    right = predict_classifier(model, mirror(group, x), out=out, frac=frac)
    return np.concatenate([left, right], axis=1)


def boost_spinal(probs: np.ndarray, factor: float) -> np.ndarray:
    """study ごとに脊柱管 5 レベルで severe が最大のレベルの severe を factor 倍し、その行を正規化する。"""
    out = probs.copy()
    spinal = GROUP_INDEX["spinal"]
    rows = np.arange(len(out))
    level = spinal[out[:, spinal, 2].argmax(axis=1)]
    out[rows, level, 2] *= factor
    out[rows, level] /= out[rows, level].sum(axis=-1, keepdims=True)
    return out


def finalize(raw: np.ndarray, reweight_probs: bool, spinal_boost: float) -> np.ndarray:
    """補正前の確率を検査してから、重み補正と脊柱管の後処理をかける。

    補正は行を正規化するので、行和の崩れた予測も補正後は正常な確率に見える。検査は必ず補正の前で行う。
    """
    validate_predictions(raw, len(raw))
    final = reweight(raw) if reweight_probs else raw.copy()
    return boost_spinal(final, spinal_boost) if spinal_boost != 1.0 else final
