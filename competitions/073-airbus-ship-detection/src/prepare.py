"""公式画像と教師を照合し、固定３ fold と学習キャッシュを作る。"""

import csv
import io
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from masks import NATIVE, decode, instances
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold

from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256

COMP = Path(__file__).resolve().parents[1]
RAW = COMP / "data" / "raw"
CACHE = COMP / "data" / "prepared"
FIELDS = ("ImageId", "EncodedPixels")
SPLIT = "image-group-v1"
SEED = 42
SIZE = 384
LIMIT = 30000
TRAIN_CSV = "train_ship_segmentations_v2.csv"
SAMPLE = "sample_submission_v2.csv"


def read_csv(payload: bytes) -> list[tuple[str, str]]:
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")))
    if reader.fieldnames != list(FIELDS):
        raise ValueError("CSV 列が一致しません")
    result = []
    for row in reader:
        key, rle = (row[name] for name in FIELDS)
        if (
            not key
            or Path(key).name != key
            or not key.endswith(".jpg")
            or rle is None
            or None in row
        ):
            raise ValueError("画像 ID または RLE 列が不正です")
        result.append((key, rle))
    return result


def truth_table(payload: bytes) -> dict[str, list[str]]:
    truth: dict[str, list[str]] = defaultdict(list)
    empty: set[str] = set()
    for key, rle in read_csv(payload):
        if rle:
            if key in empty:
                raise ValueError(f"空と船が混在する注釈: {key}")
            truth[key].append(rle)
        else:
            if key in truth or key in empty:
                raise ValueError(f"空の注釈が重複しています: {key}")
            truth[key] = []
            empty.add(key)
    return dict(truth)


def sample_ids() -> list[str]:
    ids = [key for key, _ in read_csv((RAW / SAMPLE).read_bytes())]
    if len(set(ids)) != len(ids):
        raise ValueError("提出サンプルに重複 ID があります")
    return ids


def rgb(payload: bytes) -> Image.Image:
    with Image.open(io.BytesIO(payload)) as image:
        if image.size != NATIVE[::-1]:
            raise ValueError("公式画像の解像度が一致しません")
        return image.convert("RGB")


def image_digest(path: Path) -> tuple[str, str] | None:
    payload = path.read_bytes()
    try:
        decoded = rgb(payload)
    except (UnidentifiedImageError, OSError):
        return None
    return sha256(payload).hexdigest(), sha256(decoded.tobytes()).hexdigest()


def select_groups(rows: list[tuple[str, str, int]], limit: int) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(SEED)
    grouped: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for key, digest, ships in rows:
        grouped[digest].append((key, min(ships, 2)))
    strata: dict[int, list[str]] = defaultdict(list)
    for group, members in grouped.items():
        strata[max(s for _, s in members)].append(group)
    keys, groups, labels = [], [], []
    for _, options in sorted(strata.items()):
        target = round(limit * sum(len(grouped[g]) for g in options) / len(rows))
        count = 0
        for g in rng.permutation(sorted(options)):
            if count >= target:
                break
            for key, label in grouped[g]:
                keys.append(key)
                groups.append(g)
                labels.append(label)
                count += 1
    folds = np.full(len(keys), -1, dtype=np.int8)
    splitter = StratifiedGroupKFold(n_splits=3, random_state=SEED, shuffle=True)
    for fold, (_, validation) in enumerate(splitter.split(keys, labels, groups)):
        folds[validation] = fold
    if set(folds.tolist()) != {0, 1, 2}:
        raise ValueError("分割が不完全です")
    by_group: dict[str, set[int]] = defaultdict(set)
    for group, fold in zip(groups, folds, strict=True):
        by_group[group].add(int(fold))
    if any(len(partition) != 1 for partition in by_group.values()):
        raise ValueError("重複画像の分割漏れ")
    return keys, folds


def preprocessing_paths() -> dict[str, Path]:
    return {
        "kumite/rle.py": REPO_ROOT / "src/kumite/rle.py",
        **{name: Path(__file__).with_name(name) for name in ("prepare.py", "masks.py")},
    }


def prepare(path: Path) -> None:
    sources = preprocessing_paths()
    inputs = {name: file_sha256(file) for name, file in sources.items()}
    labels = (RAW / TRAIN_CSV).read_bytes()
    sample = file_sha256(RAW / SAMPLE)
    truth = truth_table(labels)
    names = sorted(truth)
    files = {file.name for file in (RAW / "train_v2").glob("*.jpg")}
    if files != set(names):
        raise ValueError("学習画像と注釈 ID の集合が一致しません")
    if {file.name for file in (RAW / "test_v2").glob("*.jpg")} != set(sample_ids()):
        raise ValueError("テスト画像とサンプル ID の集合が一致しません")
    areas: list[int] = []
    for key in names:
        try:
            areas.extend(mask.area for mask in instances(truth[key]))
        except ValueError as error:
            raise ValueError(f"不正な公式注釈: {key}") from error
    paths = [RAW / "train_v2" / key for key in names]
    with ThreadPoolExecutor(max_workers=12) as pool:
        fingerprints = dict(zip(names, pool.map(image_digest, paths), strict=True))
    valid = [(key, digest[1], len(truth[key])) for key, digest in fingerprints.items() if digest]
    keys, folds = select_groups(valid, LIMIT)
    shape = (len(keys), SIZE, SIZE)
    images = np.lib.format.open_memmap(
        path / "images.npy", mode="w+", dtype=np.uint8, shape=(*shape, 3)
    )
    masks = np.lib.format.open_memmap(path / "masks.npy", mode="w+", dtype=np.uint8, shape=shape)
    selected = []
    for i, (key, fold) in enumerate(zip(keys, folds, strict=True)):
        payload = (RAW / "train_v2" / key).read_bytes()
        digest = fingerprints[key]
        if digest is None or sha256(payload).hexdigest() != digest[0]:
            raise ValueError(f"画像が変更されました: {key}")
        images[i] = np.asarray(rgb(payload).resize((SIZE, SIZE), Image.Resampling.BILINEAR))
        union = np.zeros(NATIVE, dtype=bool)
        for rle in truth[key]:
            union |= decode(rle)
        masks[i] = np.asarray(Image.fromarray(union).resize((SIZE, SIZE), Image.Resampling.NEAREST))
        selected.append(
            {
                "id": key,
                "fold": int(fold),
                "group": digest[1],
                "sha256": digest[0],
                "truth": truth[key],
            }
        )
    images.flush()
    masks.flush()
    del images, masks
    (path / "rows.json").write_text(json.dumps(selected, separators=(",", ":")), encoding="utf-8")
    eda = {
        "images": len(names),
        "invalid_images": [key for key, digest in fingerprints.items() if not digest],
        "ships": dict(Counter(len(v) for v in truth.values())),
        "area_quantiles": np.quantile(areas, [0, 0.1, 0.5, 0.9, 1]).tolist(),
        "duplicate_decoded_images": len(valid) - len({digest for _, digest, _ in valid}),
        "selected": len(keys),
        "fold_rows": np.bincount(folds).tolist(),
    }
    (path / "eda.json").write_text(json.dumps(eda, indent=2), encoding="utf-8")
    inputs.update({TRAIN_CSV: sha256(labels).hexdigest(), SAMPLE: sample})
    outputs = {name: file_sha256(path / name) for name in ("images.npy", "masks.npy", "rows.json")}
    if any(
        file_sha256(file) != inputs[name]
        for name, file in {**sources, TRAIN_CSV: RAW / TRAIN_CSV, SAMPLE: RAW / SAMPLE}.items()
    ):
        raise ValueError("前処理中にソースまたは公式 CSV が変更されました")
    (path / "manifest.json").write_text(
        json.dumps({"inputs": inputs, "outputs": outputs}, sort_keys=True), encoding="utf-8"
    )


def current(*, historical: bool = False) -> tuple[Path, str, list[dict]]:
    token = (CACHE / "current").read_text(encoding="ascii").strip()
    if len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
        raise ValueError("キャッシュ世代が不正です")
    path = CACHE / token
    raw = (path / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    sources = {TRAIN_CSV: RAW / TRAIN_CSV, SAMPLE: RAW / SAMPLE}
    if not historical:
        sources.update(preprocessing_paths())
    for name, source in sources.items():
        if file_sha256(source) != manifest["inputs"][name]:
            raise ValueError(f"入力の指紋が一致しません: {name}")
    for name, digest in manifest["outputs"].items():
        if file_sha256(path / name) != digest:
            raise ValueError(f"キャッシュが変更されました: {name}")
    return path, sha256(raw).hexdigest(), json.loads((path / "rows.json").read_bytes())


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    generation = uuid4().hex
    with TemporaryDirectory(dir=CACHE) as tmp:
        staging = Path(tmp)
        payload = staging / "payload"
        payload.mkdir()
        prepare(payload)
        payload.rename(CACHE / generation)
        pointer = staging / "current"
        pointer.write_text(generation + "\n", encoding="ascii")
        pointer.replace(CACHE / "current")


if __name__ == "__main__":
    main()
