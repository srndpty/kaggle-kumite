"""撮影範囲、Global Dice、提出 Notebook の契約を検証する。"""

import subprocess
import sys
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from audit import nearby, overlap
from contrail_data import BANDS, HARD, SIZE, band_frames, checked_bytes, features, label
from contrail_model import Settings, UNet, finite
from export import SLUG, notebook_source, template_keys, write_submission
from train import WEIGHTS, global_dice, saved_counts


def npy(value: np.ndarray) -> bytes:
    buffer = BytesIO()
    np.save(buffer, value)
    return buffer.getvalue()


def test_scene_overlap_uses_time_and_area() -> None:
    box = (0.0, 0.0, 1.0, 1.0)
    assert overlap(box, (0.5, 0.25, 2.0, 1.5))
    assert not overlap(box, (1.0, 0.0, 2.0, 1.0))
    assert list(nearby(7200, {3000: [("overlap", box)], 2400: [("too early", box)]})) == [
        ("overlap", box)
    ]


def test_context_preserves_order_and_baseline_repeats_target() -> None:
    raw = np.broadcast_to(np.arange(8, dtype=np.float32), (SIZE, SIZE, 8))
    stack = np.stack([band_frames(npy(raw)) + i * 10 for i in range(3)], axis=-1)
    norm = [[0.0] * 3, [1.0] * 3]
    np.testing.assert_array_equal(
        features(stack, norm, context=True, differences=False)[:, 0, 0],
        [3, 13, 23, 4, 14, 24, 5, 15, 25],
    )
    np.testing.assert_array_equal(
        features(stack, norm, context=False, differences=False)[:, 0, 0], [4, 14, 24] * 3
    )
    votes = np.zeros((SIZE, SIZE, 1, 4), dtype=np.uint8)
    votes[0, 0, 0, :3] = 1
    assert label(npy(votes), soft=True)[0, 0] == 0.75


def test_global_dice_and_oof_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert global_dice(np.array([[2, 1, 1], [1, 9, 0]])) == pytest.approx(6 / 17)
    raw = np.zeros((SIZE, SIZE, 1), dtype=np.uint8)
    raw[0, 0, 0] = 1
    directory = tmp_path / "validation" / "a"
    directory.mkdir(parents=True)
    (directory / HARD).write_bytes(npy(raw))
    monkeypatch.setattr("train.DATA", tmp_path)
    validation = {"a": {HARD: sha256(npy(raw)).hexdigest()}}
    buffer = BytesIO()
    np.savez(buffer, ids=["a"], packed=np.packbits(raw.reshape(1, -1), axis=1))
    np.testing.assert_array_equal(saved_counts(buffer.getvalue(), validation), [[1, 0, 0]])
    with pytest.raises(ValueError, match="coverage"):
        saved_counts(buffer.getvalue(), {"b": validation["a"]})
    (directory / HARD).write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        saved_counts(buffer.getvalue(), validation)


def test_csv_rle_fortran_and_order(tmp_path: Path) -> None:
    data = tmp_path / "test"
    (data / "b").mkdir(parents=True)
    (data / "a").mkdir()
    sample = tmp_path / "sample_submission.csv"
    sample.write_text("record_id,encoded_pixels\nb,-\na,-\n", encoding="utf-8")
    keys = template_keys(sample)
    mask = np.zeros((SIZE, SIZE), dtype=np.bool_)
    mask[1, 2] = True
    output = tmp_path / "submission.csv"
    write_submission(output, keys, [mask, np.zeros_like(mask)])
    assert output.read_text().splitlines() == ["record_id,encoded_pixels", "b,514 1", "a,-"]
    sample.write_text("record_id,encoded_pixels\nb,-\n", encoding="utf-8")
    with pytest.raises(ValueError, match="coverage"):
        template_keys(sample)


@pytest.mark.parametrize("value", [float("inf"), -float("inf"), float("nan")])
def test_nonfinite_logits_and_fingerprint(value: float, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="logits"):
        finite(torch.tensor([value]), "logits")
    file = tmp_path / "model.pt"
    file.write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        checked_bytes(file, sha256(b"original").hexdigest())


@pytest.mark.parametrize("condition", ["valid", "missing", "altered"])
def test_notebook_checkpoint_contract(tmp_path: Path, condition: str) -> None:
    root = tmp_path / "input"
    weights = root / "model-082"
    weights.mkdir(parents=True)
    net = UNet()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
        assert net.output.bias is not None
        net.output.bias.fill_(1)
    model_file = weights / WEIGHTS
    torch.save(net.state_dict(), model_file)
    data = root / SLUG
    tile = data / "test" / "a"
    tile.mkdir(parents=True)
    for name in BANDS:
        (tile / name).write_bytes(npy(np.ones((SIZE, SIZE, 8), dtype=np.float32)))
    (data / "sample_submission.csv").write_text("record_id,encoded_pixels\na,-\n", encoding="utf-8")
    output = tmp_path / "submission.csv"
    code = (
        notebook_source(
            weights,
            {"model": asdict(Settings(size=16)), "normalization": [[0] * 3, [1] * 3]},
            weights.name,
            ("preview1", "preview2"),
        )
        .replace("'/kaggle/input'", repr(str(root)))
        .replace("'/kaggle/working/submission.csv'", repr(str(output)))
    )
    script = tmp_path / "notebook.py"
    script.write_text(code, encoding="utf-8")
    if condition == "altered":
        model_file.write_bytes(b"changed")
    elif condition == "missing":
        model_file.unlink()
    result = subprocess.run([sys.executable, str(script)], capture_output=True)
    if condition == "valid":
        assert result.returncode == 0, result.stderr
        assert output.read_text().splitlines()[-1] == "a,1 65536"
    elif condition == "missing":
        assert result.returncode != 0 and b"Missing or ambiguous checkpoint" in result.stderr
    else:
        assert result.returncode != 0 and b"SHA-256 mismatch" in result.stderr
