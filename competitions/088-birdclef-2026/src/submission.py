"""Kaggle 用のオフライン CPU Notebook を生成する。"""

import csv
import inspect
import json
from io import StringIO
from pathlib import Path

import dataset
import evaluation
import model

from kumite import audio
from kumite.kaggle_notebook import validate_cpu_notebook, write_cpu_notebook
from kumite.provenance import checked_bytes

SLUG = "birdclef-2026"


def preview_ids(payload: bytes) -> tuple[str, ...]:
    rows = csv.reader(StringIO(payload.decode("utf-8-sig")))
    next(rows)
    return tuple(row[0] for row in rows)


def code(species: list[str], weights_hash: str = "", *, preview: tuple[str, ...]) -> str:
    if not preview or len(set(preview)) != len(preview):
        raise ValueError("Expected unique official preview IDs")
    common = """
import csv
import re
from pathlib import Path

roots = [path for path in Path("/kaggle/input").glob("**/birdclef-2026")
         if (path / "sample_submission.csv").is_file()]
if len(roots) != 1:
    raise ValueError("Expected a single BirdCLEF competition mount")
root = roots[0]
with (root / "sample_submission.csv").open(encoding="utf-8-sig", newline="") as stream:
    sample = list(csv.reader(stream))
if sample[0] != ["row_id", *SPECIES] or len({row[0] for row in sample[1:]}) != len(sample) - 1:
    raise ValueError("Invalid sample submission")
files = sorted((root / "test_soundscapes").glob("*.ogg"))
sample_ids = tuple(row[0] for row in sample[1:])
pattern = re.compile(SOUNDSCAPE)
ids = []
scores = []
if files:
    for file in files:
        if "_Test_" not in file.name or pattern.fullmatch(file.name) is None:
            raise ValueError(f"Invalid test soundscape filename: {file.name}")
        ids.extend(f"{file.stem}_{end}" for end in range(5, 61, 5))
    if sample_ids != PREVIEW_IDS and set(ids) != set(sample_ids):
        raise ValueError("Audio files do not cover the full sample IDs")
else:
    if sample_ids != PREVIEW_IDS:
        raise ValueError("Missing audio outside official preview")
    ids = list(sample_ids)
if not ids or len(set(ids)) != len(ids):
    raise ValueError("Invalid test IDs")
"""
    if weights_hash:
        models = "\n".join(
            (
                "import hashlib\nfrom io import BytesIO\nfrom pathlib import Path\n"
                "import numpy as np\nimport torch\nimport soundfile as sf\n"
                "from torch import nn\nfrom librosa import resample\nfrom numpy.typing import NDArray",
                inspect.getsource(audio).replace(
                    '"""音声の対数スペクトル特徴量と小型 CNN。"""', ""
                ),
                f"RATE = {dataset.RATE}\nWINDOW = {dataset.WINDOW}",
                *(
                    inspect.getsource(fn)
                    for fn in (
                        checked_bytes,
                        dataset.audio,
                        dataset.crop,
                        model.build,
                        model.finite,
                        evaluation.validate_scores,
                        model.predict,
                    )
                ),
            )
        )
        # 共通音声モジュールの名前と Notebook 側のデコード関数を区別する。
        inference = f"""
if files:
    torch.set_num_threads(4)
    checkpoints = list(Path("/kaggle/input").rglob("birdclef088-weights.pt"))
    if len(checkpoints) != 1:
        raise ValueError("Expected a single verified checkpoint")
    dev = torch.device("cpu")
    net = build(len(SPECIES)).eval()
    net.load_state_dict(torch.load(BytesIO(checked_bytes(checkpoints[0], {weights_hash!r})),
                                   map_location=dev, weights_only=True))
    for file in files:
        wave = audio(file.read_bytes())
        if len(wave) < 59 * RATE or len(wave) > 61 * RATE:
            raise ValueError(f"Unexpected recording length: {{file.name}}")
        clips = np.stack([crop(wave, start * RATE) for start in range(0, 60, 5)])
        scores.extend(predict(net, clips, dev).tolist())
    validate_scores((len(ids), len(SPECIES)), np.asarray(scores))
else:
    scores = [[0.5] * len(SPECIES) for _ in ids]
"""
    else:
        models = ""
        inference = "\nscores = [[0.5] * len(SPECIES) for _ in ids]\n"
    return (
        f"SPECIES = {species!r}\nPREVIEW_IDS = {preview!r}\nSOUNDSCAPE = {dataset.SOUNDSCAPE.pattern!r}\n"
        + models
        + common
        + inference
        + """
with Path("submission.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["row_id", *SPECIES])
    writer.writerows([key, *row] for key, row in zip(ids, scores, strict=True))
"""
    )


def write(
    path: Path, species: list[str], owner: str, *, preview: tuple[str, ...], weights_hash: str = ""
) -> None:
    name = "final" if weights_hash else "dummy"
    source = code(species, weights_hash, preview=preview)
    config = {
        "kernel_id": f"{owner}/kumite-088-{name}",
        "title": f"Kumite 088 {name.title()}",
        "competition": SLUG,
    }
    write_cpu_notebook(path, source, **config)
    validate_cpu_notebook(path, source, **config)
    if weights_hash:
        metadata_path = path / "kernel-metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["dataset_sources"] = [f"{owner}/kumite-088-final-weights"]
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
