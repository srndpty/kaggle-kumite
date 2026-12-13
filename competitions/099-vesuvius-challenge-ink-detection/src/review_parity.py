"""提出の TIFF 読み込みからタイル結合までを独立に比較する。"""

import shutil
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import submission
import torch
from fragments import VerifiedFragment
from ink_model import Recipe, infer, load_volume
from PIL import Image
from submission import predict_submission, restored

from kumite.provenance import array_sha256, file_sha256


def fixture(root: Path, depth: int) -> VerifiedFragment:
    source = root / "reference"
    sample = root / "data/test/a"
    for fragment in (source, sample):
        (fragment / "surface_volume").mkdir(parents=True)
    y, x = np.indices((32, 270))
    valid = ((x + y) % 13 != 0).astype(np.uint8) * 255
    Image.fromarray(valid).save(source / "mask.png")
    hashes = {"mask.png": file_sha256(source / "mask.png")}
    for index in range(32 - depth // 2, 33 + depth // 2):
        name = f"surface_volume/{index:02d}.tif"
        plane = (((x + 2 * y + 19 * index) * (index + 1) * 41) % 65536).astype(">u2")
        Image.frombytes("I;16B", (270, 32), plane.tobytes()).save(source / name)
        hashes[name] = file_sha256(source / name)
    for name in hashes:
        shutil.copyfile(source / name, sample / name)
    (root / "data/sample_submission.csv").write_text("Id,Predicted\na,\n", encoding="utf-8")
    return VerifiedFragment(source, hashes)


def compare_submission(
    root: Path,
    recipe: Recipe,
    model: torch.nn.Module,
    *,
    submit=predict_submission,
) -> dict[str, object]:
    reference = fixture(root, recipe.depth)
    valid = reference.read_valid()
    volume = load_volume(reference, recipe.depth, valid.shape)
    expected = infer(model, volume, valid, recipe, "cpu")
    observed: list[np.ndarray] = []

    def capture(
        active: torch.nn.Module,
        raw: np.ndarray,
        mask: np.ndarray,
        actual: Recipe,
        device: str,
    ) -> np.ndarray:
        if not np.array_equal(volume, raw) or not np.array_equal(valid, mask):
            raise ValueError("提出経路で深さ順序または有効領域が一致しません")
        result = infer(active, raw, mask, actual, device)
        observed.append(result)
        return result

    with patch.object(submission, "infer", side_effect=capture):
        submit(model, root / "data", root / "submission.csv", recipe, "cpu")
    if len(observed) != 1:
        raise ValueError("提出経路の確率出力が取得できません")
    np.testing.assert_array_equal(observed[0], expected)
    return {
        "recipe": asdict(recipe),
        "input_sha256": array_sha256(volume),
        "probability_sha256": array_sha256(expected),
        "pixels": int(valid.sum()),
    }


def compare_reload(root: Path, checkpoint: Path, recipe: Recipe) -> dict[str, str]:
    reference = fixture(root, recipe.depth)
    valid = reference.read_valid()
    volume = load_volume(reference, recipe.depth, valid.shape)
    model = restored(checkpoint, recipe, "cpu")
    path = root / "resaved.pt"
    torch.save(model.state_dict(), path)
    first = infer(model, volume, valid, recipe, "cpu")
    second = infer(restored(path, recipe, "cpu"), volume, valid, recipe, "cpu")
    np.testing.assert_array_equal(first, second)
    return {"checkpoint_sha256": file_sha256(checkpoint), "probability_sha256": array_sha256(first)}
