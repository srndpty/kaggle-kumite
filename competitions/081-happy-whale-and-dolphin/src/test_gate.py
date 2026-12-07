import shutil
from pathlib import Path

import experiment
import numpy as np
import torch
from embed import encode_batch, preprocess
from experiment import SOURCE_FILES, Frame, publish_suite
from torchvision.models import resnet18

from kumite.runs import RunStore

REAL = Path(__file__).resolve().parents[1]


def _stage(tmp_path: Path) -> Path:
    root = tmp_path / "competition"
    for name in SOURCE_FILES:
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REAL / name, destination)
    return root


def _weights(tmp_path: Path) -> Path:
    torch.manual_seed(42)
    path = tmp_path / "weights" / "resnet18.pth"
    path.parent.mkdir(parents=True)
    torch.save(resnet18(weights=None).state_dict(), path)
    return path


def _orthogonal_frame() -> tuple[Frame, np.ndarray]:
    images: list[str] = []
    species: list[str] = []
    individuals: list[str] = []
    vectors: list[np.ndarray] = []
    width = 16
    for group in range(2):
        for offset in range(6):
            individual = group * 6 + offset
            for shot in range(2):
                vector = np.zeros(width, dtype=np.float64)
                vector[individual] = 1.0
                vector[(individual + 1) % width] = 0.02 * shot
                images.append(f"s{group}_{individual}_{shot}.jpg")
                species.append(f"sp{group}")
                individuals.append(f"id{individual:02d}")
                vectors.append(vector)
    for index in range(2):
        vector = np.zeros(width, dtype=np.float64)
        vector[index] = 1.0
        images.append(f"test_{index}.jpg")
        species.append("sp0")
        individuals.append(f"id{index:02d}")
        vectors.append(vector)
    frame = Frame(tuple(images), tuple(species), tuple(individuals), (True,) * 24 + (False,) * 2)
    return frame, np.stack(vectors)


def test_gate_selects_the_threshold_rule(tmp_path: Path) -> None:
    root = _stage(tmp_path)
    frame, embeddings = _orthogonal_frame()
    winner = publish_suite(
        root, frame, embeddings, _weights(tmp_path), revision="orthogonal-fixture"
    )
    assert winner == "E01"
    store = RunStore(root)
    assert store.record("E00").split_version == "individual-open-v1"
    assert store.record("E00R").split_version == "image-random-v1"
    assert store.record("E01").oof_score > store.record("E00").oof_score + 0.005
    submission = (
        RunStore(root / "outputs" / "exports").runs_dir / "F00" / "submission.csv"
    ).read_text(encoding="utf-8")
    assert submission.splitlines()[0] == "image,predictions"
    assert "test_0.jpg" in submission


def test_gate_runs_frozen_resnet18(tmp_path: Path) -> None:
    root = _stage(tmp_path)
    weights = _weights(tmp_path)
    state = torch.load(weights, weights_only=True)
    from embed import resnet18_encoder

    model = resnet18_encoder(state)
    images: list[str] = []
    species: list[str] = []
    individuals: list[str] = []
    batches: list[np.ndarray] = []
    for group in range(2):
        for offset in range(3):
            individual = group * 3 + offset
            for shot in range(2):
                pixels = np.zeros((32, 32, 3), dtype=np.uint8)
                pixels[..., group] = 40 + individual * 20
                pixels[..., 2] = shot * 80
                images.append(f"g{group}_{individual}_{shot}.jpg")
                species.append(f"sp{group}")
                individuals.append(f"id{individual:02d}")
                batches.append(preprocess(pixels))
    for index in range(2):
        pixels = np.full((32, 32, 3), 180 + index, dtype=np.uint8)
        images.append(f"test_{index}.jpg")
        species.append("sp0")
        individuals.append("id00")
        batches.append(preprocess(pixels))
    encoded = encode_batch(model, np.stack(batches))
    frame = Frame(tuple(images), tuple(species), tuple(individuals), (True,) * 12 + (False,) * 2)
    winner = publish_suite(root, frame, encoded, weights, revision="untrained-resnet18")
    assert winner in {"E00", "E01", "E02", "E03"}
    assert RunStore(root).record("E00R").metric == "map@5"


def test_cli_stops_without_official_csv() -> None:
    try:
        experiment.main()
    except SystemExit as error:
        assert error.code != 0
    else:
        raise AssertionError("公式 CSV が無いのに終了しませんでした")
