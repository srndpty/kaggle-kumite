import json
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
import vessel_model
from experiment import read_oof
from export_vessels import validate_training
from metric import Detection, average_precision, decode_bitmap, encode_bitmap, rank_matches
from PIL import Image
from review_metric import reference_ap
from submit_tiles import validate_submission
from tiles import Tile, audit_tile_images, rasterize, read_tiles, split_tiles, validate_split
from torchvision.models.detection import MaskRCNN
from vessel_model import check_raw_head, sample

SAMPLE = "eNoLTDAwyrM3yI/PMwcAE94DZA=="


def test_official_sample_bitmap() -> None:
    mask = decode_bitmap(SAMPLE, (512, 512))
    assert 0 < mask.sum() < mask.size
    assert encode_bitmap(mask) == SAMPLE
    with pytest.raises(ValueError, match="画素数"):
        decode_bitmap(SAMPLE, (1024, 512))


def test_global_rank_and_duplicate_detection() -> None:
    mask = np.array([[True, False]])
    other = ~mask
    matches = rank_matches(
        {"first": [mask], "second": [other]},
        {
            "first": [Detection(0.8, mask), Detection(0.7, mask)],
            "second": [Detection(0.9, mask), Detection(0.6, other)],
        },
    )
    assert average_precision(matches, 2) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="信頼度"):
        rank_matches({"first": [mask]}, {"first": [Detection(float("nan"), mask)]})
    with pytest.raises(ValueError, match="ID"):
        rank_matches({"first": [mask]}, {})


def test_dataset2_cannot_cross_validation_slide() -> None:
    validation = Tile("a", 1, 1, 0, 0, ())
    neighbor = Tile("b", 1, 2, 0, 0, ())
    training = Tile("c", 2, 1, 0, 0, ())
    extra = Tile("d", 3, 2, 0, 0, ())
    assert split_tiles([validation, neighbor, training, extra], 1, include_dataset2=True) == (
        [training, extra],
        [validation],
    )
    with pytest.raises(ValueError, match="検証スライド"):
        validate_split([training, neighbor], [validation], 1)


def test_submission_rejects_wrong_id(tmp_path: Path) -> None:
    path = tmp_path / "submission.csv"
    path.write_text(
        f"id,height,width,prediction_string\na,512,512,0 1 {SAMPLE}\n", encoding="utf-8"
    )
    validate_submission(path, [tmp_path / "a.tif"])
    with pytest.raises(ValueError, match="ID"):
        validate_submission(path, [tmp_path / "b.tif"])


def test_oof_rejects_duplicate_or_dropped_tile(tmp_path: Path) -> None:
    path = tmp_path / "oof.json"
    first = Tile("a", 1, 1, 0, 0, ())
    second = Tile("b", 1, 1, 512, 0, ())
    row = {"id": "a", "slide": 1, "masks": []}
    path.write_text(json.dumps([row]), encoding="utf-8")
    assert read_oof(path, [first]) == {"a": []}
    with pytest.raises(ValueError, match="タイル数"):
        read_oof(path, [first, second])
    path.write_text(json.dumps([row, row]), encoding="utf-8")
    with pytest.raises(ValueError, match="ID"):
        read_oof(path, [first, second])


def test_quarter_turn_keeps_annotations_aligned(tmp_path: Path) -> None:
    array = np.zeros((512, 512), dtype=np.uint8)
    array[20:30, 10:20] = 255
    path = tmp_path / "tile.tif"
    Image.fromarray(array).save(path)
    polygon = (((10.0, 20.0), (19.0, 20.0), (19.0, 29.0), (10.0, 29.0)),)
    tile = Tile("a", 1, 1, 0, 0, (polygon,))
    image, target = sample(path, tile, flip=False, turns=1)
    assert target["boxes"].tolist() == [[20.0, 492.0, 30.0, 502.0]]
    assert torch.equal(target["masks"][0].bool(), image[0].bool())


def test_raw_model_head_rejects_nan_before_filtering() -> None:
    module = torch.nn.Identity()
    check_raw_head(module, (), torch.tensor([0.0]))
    with pytest.raises(ValueError, match="非有限"):
        check_raw_head(module, (), torch.tensor([float("nan")]))


def test_reference_metric_boundaries_and_competing_targets() -> None:
    first = np.array([[1, 1, 1, 1, 1, 0]], dtype=bool)
    second = np.array([[1, 1, 1, 0, 0, 1]], dtype=bool)
    boundary = np.array([[1, 1, 1, 0, 0, 0]], dtype=bool)
    truth = {"pair": [first, second], "negative": [], "missed": [first]}
    predictions = {
        "pair": [
            Detection(0.9, first),
            Detection(0.8, first),
            Detection(0.7, boundary),
            Detection(0.6, second),
        ],
        "negative": [Detection(0.95, boundary)],
        "missed": [],
    }
    matches = rank_matches(truth, predictions)
    assert [match.target for match in matches] == [0, None, 1, None, None]
    assert reference_ap(truth, predictions) == pytest.approx(1 / 3)
    assert average_precision(matches, 3) == pytest.approx(1 / 3)
    boundary_truth = {"one": [first]}
    boundary_predictions = {"one": [Detection(0.5, boundary)]}
    assert reference_ap(boundary_truth, boundary_predictions) == 1
    assert average_precision(rank_matches(boundary_truth, boundary_predictions), 1) == 1


def test_equal_confidences_distinguish_historical_and_reference_order() -> None:
    target = np.array([[True, False]])
    truth = {"one": [target], "negative": []}
    predictions = {"one": [Detection(0.5, target)], "negative": [Detection(0.5, ~target)]}
    assert average_precision(rank_matches(truth, predictions), 1) == 1
    assert reference_ap(truth, predictions) == 0.5


def test_training_rejects_recorded_counts_that_miss_tiles() -> None:
    evidence: dict[str, object] = {
        "selected_cv_run": "S00",
        "cv_optimizer_steps": 300,
        "final_optimizer_steps": 817,
        "batch_size": 2,
        "eligible_tiles": 1633,
        "unique_seen_tiles": 1633,
        "sample_draws": 1634,
        "checkpoint_sha256": "0" * 64,
    }
    validate_training(evidence, winner="S00", tiles=1633, steps=817, checkpoint_sha="0" * 64)
    for field in ("unique_seen_tiles", "sample_draws", "final_optimizer_steps"):
        with pytest.raises(ValueError, match="最終学習契約"):
            validate_training(
                {**evidence, field: 1},
                winner="S00",
                tiles=1633,
                steps=817,
                checkpoint_sha="0" * 64,
            )


def test_training_counts_odd_tile_pool_from_actual_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, images: list[torch.Tensor], _targets: object) -> dict[str, torch.Tensor]:
            return {"loss": self.weight.square() * len(images)}

    seen: list[str] = []

    def sample_tile(_path: Path, tile: Tile, **_augmentation: object):
        seen.append(tile.id)
        return torch.zeros(1), {}

    monkeypatch.setattr(vessel_model, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(vessel_model, "sample", sample_tile)
    rows = [Tile(str(i), 1, 1, i, 0, ()) for i in range(3)]
    observed = vessel_model.train(
        cast(MaskRCNN, TinyModel()), tmp_path, rows, vessel_model.RECIPES["E00"], steps=2
    )
    assert len(set(seen[:3])) == 3
    assert observed == vessel_model.TrainingCounts(2, 3, 4)


def test_unsure_is_excluded_and_polygon_holes_are_preserved(tmp_path: Path) -> None:
    (tmp_path / "tile_meta.csv").write_text("id,source_wsi,dataset,i,j\na,1,1,0,0\n")
    outer = [[0, 0], [6, 0], [6, 6], [0, 6]]
    hole = [[2, 2], [4, 2], [4, 4], [2, 4]]
    (tmp_path / "polygons.jsonl").write_text(
        json.dumps(
            {
                "id": "a",
                "annotations": [
                    {"type": "blood_vessel", "coordinates": [outer, hole]},
                    {"type": "unsure", "coordinates": [outer]},
                ],
            }
        )
        + "\n"
    )
    (tile,) = read_tiles(tmp_path)
    (mask,) = rasterize(tile)
    assert mask[0, 0] and mask[6, 6] and not mask[3, 3]


def test_rgb_duplicates_are_detected_across_tiff_encodings(tmp_path: Path) -> None:
    folder = tmp_path / "train"
    folder.mkdir()
    image = Image.new("RGB", (512, 512))
    image.save(folder / "a.tif")
    image.save(folder / "b.tif", compression="tiff_lzw")
    assert (folder / "a.tif").read_bytes() != (folder / "b.tif").read_bytes()
    first = Tile("a", 1, 1, 0, 0, ())
    assert audit_tile_images(tmp_path, [first])["tiles"] == 1
    with pytest.raises(ValueError, match="座標"):
        audit_tile_images(tmp_path, [first, Tile("b", 1, 1, 0, 0, ())])
    with pytest.raises(ValueError, match="RGB"):
        audit_tile_images(tmp_path, [first, Tile("b", 2, 1, 0, 0, ())])
