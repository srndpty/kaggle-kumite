import json
import runpy
import shutil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
import prepare
import pytest
import torch
from export import bundle_script
from infer import predict_submission
from model import network, normalize, statistics, validate_statistics
from prepare import groups
from spectrogram import FREQUENCIES, REGIONS, VOTES, WINDOW, crop, kl_rows, representatives, targets
from train import assess_oof, augment, target_for, training_weights


def test_representatives_and_ties() -> None:
    rows = pl.DataFrame(
        {
            "eeg_id": [1, 1, 1],
            "eeg_label_offset_seconds": [0, 0, 1],
            "spectrogram_id": [2, 2, 1],
            "spectrogram_label_offset_seconds": [3, 3, 0],
            "patient_id": [5, 5, 5],
            **{name: [0, 0, 99] for name in VOTES},
        }
    ).with_columns(pl.Series(VOTES[0], [1, 0, 99]), pl.Series(VOTES[1], [0, 1, 99]))
    selected = representatives(rows)
    changed = representatives(rows.with_columns(pl.col(*VOTES) + 17))
    assert selected.select(*WINDOW).equals(changed.select(*WINDOW))
    y, total = targets(selected.select(*VOTES).to_numpy())
    assert total.tolist() == [2]
    assert y.tolist() == [[0.5, 0.5, 0, 0, 0, 0]]
    assert target_for("E00", y).tolist() == [[1, 0, 0, 0, 0, 0]]


def test_groups_connect_patient_and_shared_inputs() -> None:
    rows = pl.DataFrame({"patient_id": [3, 4, 6, 6, 9], "spectrogram_id": [1, 1, 2, 3, 4]})
    assert groups(rows, ["a", "b", "b", "c", "d"]).tolist() == [3, 3, 3, 3, 9]


def frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "time": [1, 3, 599, 601],
            **{f"{region}_{f}": [1.0, None, 3.0, -1.0] for f in FREQUENCIES for region in REGIONS},
        }
    )


def test_crop_offset_and_fold_statistics() -> None:
    data = frame()
    x = crop(data, 0)
    assert x.shape == (4, 100, 300)
    assert x[0, 0, 0] == pytest.approx(np.log(2))
    assert np.isnan(x[0, 0, 1])
    assert x[0, 0, -1] == pytest.approx(np.log(4))
    assert np.isnan(crop(data, 2)[0, 0, -1])
    stacked = np.stack([x, np.full_like(x, 1000)])
    mean, scale = statistics(stacked, np.array([0]))
    assert mean[0] == pytest.approx((np.log(2) + np.log(4)) / 2)
    normalized = normalize(torch.tensor(stacked), torch.tensor(mean), torch.tensor(scale))
    assert normalized[0, 0, 0, 1].item() == 0


def test_kl_and_oof_order() -> None:
    target = np.array([[0.5, 0.5, 0, 0, 0, 0]])
    pred = np.array([[0.25, 0.75, 0, 0, 0, 0]])
    assert kl_rows(target, pred).item() == pytest.approx(0.5 * np.log(4 / 3))
    rows = pl.DataFrame(
        {
            "eeg_id": [10, 20, 30],
            "fold": [0, 1, 2],
            **{name: [int(i == 0)] * 3 for i, name in enumerate(VOTES)},
        }
    )
    oof = rows.select("eeg_id", *VOTES)
    assert assess_oof(rows, oof) == ([0, 0, 0], 0)
    for bad in (oof.reverse(), oof.head(2), oof.with_columns(pl.lit(-1).alias(VOTES[0]))):
        with pytest.raises(ValueError):
            assess_oof(rows, bad)


def test_notebook_bundle_and_submission(tmp_path: Path) -> None:
    compile(bundle_script(), "infer.py", "exec")
    (tmp_path / "test_spectrograms").mkdir()
    frame().write_parquet(tmp_path / "test_spectrograms" / "3.parquet")
    pl.DataFrame({"eeg_id": [1], "spectrogram_id": [3]}).write_csv(tmp_path / "test.csv")
    sample = tmp_path / "sample_submission.csv"
    pl.DataFrame({"eeg_id": [1], **{name: [1 / 6] for name in VOTES}}).write_csv(sample)
    state = tmp_path / "fold.pt"
    torch.save(
        {"state": network().state_dict(), "mean": torch.zeros(4), "scale": torch.ones(4)}, state
    )
    archive = tmp_path / "folds.zip"
    with ZipFile(archive, "w") as weights:
        for i in range(3):
            weights.write(state, f"fold-{i}.pt")
    prediction = predict_submission(tmp_path, archive)
    assert prediction.columns == ["eeg_id", *VOTES]
    assert prediction.select(*VOTES).to_numpy().sum() == pytest.approx(1)
    deploy = runpy.run_path(str(prepare.COMP / "notebooks" / "deploy.py"))
    package = tmp_path / "package"
    deploy["write_deployment"](
        package,
        bundle_script(),
        {f"fold-{i}.pt": state.read_bytes() for i in range(3)},
        "export",
        "user/dataset",
        "user/notebook",
        {},
    )
    notebook = package / "notebook"
    metadata = json.loads((notebook / "kernel-metadata.json").read_text())
    assert metadata["is_private"] and not metadata["enable_internet"]
    runner = runpy.run_path(str(notebook / "infer.py"))["kaggle_main"]
    working = tmp_path / "working"
    working.mkdir()
    runner(tmp_path, working)
    np.testing.assert_allclose(
        pl.read_csv(working / "submission.csv").select(*VOTES).to_numpy(),
        prediction.select(*VOTES).to_numpy(),
    )
    weight = package / "dataset" / "fold-1.pt"
    original = weight.read_bytes()
    weight.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ValueError, match="fingerprint"):
        runner(tmp_path, working)
    weight.unlink()
    with pytest.raises(FileNotFoundError):
        runner(tmp_path, working)
    weight.write_bytes(original)
    duplicate = tmp_path / "duplicate"
    duplicate.mkdir()
    shutil.copyfile(package / "dataset" / "fold-0.pt", duplicate / "fold-0.pt")
    with pytest.raises(ValueError, match="one verified"):
        runner(tmp_path, working)
    (duplicate / "fold-0.pt").unlink()
    (duplicate / "test_spectrograms").mkdir()
    shutil.copyfile(sample, duplicate / sample.name)
    with pytest.raises(ValueError, match="one competition"):
        runner(tmp_path, working)
    pl.read_csv(sample).with_columns(pl.lit(2).alias("eeg_id")).write_csv(sample)
    with pytest.raises(ValueError, match="提出キー"):
        predict_submission(tmp_path, archive)


def test_invalid_annotations_and_csv_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = pl.DataFrame(
        {
            "eeg_id": [1, 1],
            "eeg_label_offset_seconds": [0, 1],
            "spectrogram_id": [2, 2],
            "spectrogram_label_offset_seconds": [0, 1],
            "patient_id": [3, 3],
            **{name: [1, 1] for name in VOTES},
        }
    )
    for value in (-1, np.nan, None, 0.5):
        with pytest.raises(ValueError, match="票数"):
            representatives(rows.with_columns(pl.Series(VOTES[0], [1.0, value])))
    with pytest.raises(ValueError, match="オフセット"):
        representatives(rows.with_columns(pl.Series(WINDOW[1], [0.0, -1.0])))
    with pytest.raises(ValueError, match="票数"):
        representatives(
            rows.with_columns(
                pl.when(pl.col(WINDOW[1]) == 1).then(0).otherwise(pl.col(*VOTES)).name.keep()
            )
        )
    path = tmp_path / "train.csv"
    rows.write_csv(path)
    monkeypatch.setattr(prepare, "RAW", tmp_path)
    monkeypatch.setattr(prepare, "CACHE", tmp_path / "cache")

    def replaced() -> tuple[pl.DataFrame, str]:
        selected, checksum = read()
        rows.with_columns(pl.col(VOTES[0]) + 1).write_csv(path)
        return selected, checksum

    read = prepare.read_training
    monkeypatch.setattr(prepare, "read_training", replaced)
    monkeypatch.setattr(prepare, "fingerprints", lambda _: {"train.csv": prepare.file_sha256(path)})
    with pytest.raises(ValueError, match=r"train\.csv"):
        prepare.main()
    assert not (tmp_path / "cache" / "current").exists()


def test_time_origin_schema_and_statistics_errors() -> None:
    x = crop(frame().slice(2), 0)
    assert np.isnan(x[..., 0]).all() and np.isfinite(x[..., -1]).all()
    with pytest.raises(ValueError, match="範囲"):
        crop(frame(), 1000)
    with pytest.raises(ValueError, match="欠損"):
        crop(frame().slice(1, 1), 0)
    with pytest.raises(ValueError, match="周波数"):
        crop(frame().rename({"LL_0.59": "LL_0.60"}), 0)
    for bad in (torch.zeros(4), torch.ones(1), torch.full((4,), float("nan"))):
        with pytest.raises(ValueError, match="統計"):
            validate_statistics(torch.zeros(4), bad)


def test_candidate_targets_and_training_only_augmentation() -> None:
    y = np.array([[1.0, 0, 0, 0, 0, 0]])
    assert np.array_equal(target_for("E01", y), y)
    np.testing.assert_allclose(
        target_for("E04", y, np.array([3])), np.array([[3.02, 0.02, 0.02, 0.02, 0.02, 0.02]]) / 3.12
    )
    assert y[0, 1] == 0
    with pytest.raises(ValueError, match="未知"):
        target_for("E99", y)
    weights = training_weights("E02", np.array([1, 9, 100]), np.array([0, 1]))
    np.testing.assert_allclose(weights, [0.5, 1.5, 1.0])
    x = torch.ones((4, 4, 1, 300))
    augment("E03", x, np.random.default_rng(3), training=False)
    assert torch.all(x == 1)
    augment("E03", x, np.random.default_rng(3), training=True)
    masked = [torch.where(row[0, 0] == 0)[0] for row in x]
    assert any(len(row) == 30 for row in masked)
    assert all(len(row) == 0 or (len(row) == 30 and torch.all(row.diff() == 1)) for row in masked)
