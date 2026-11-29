from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
import pytest
import torch
from export import bundle_script
from infer import predict_submission
from model import network, normalize, statistics
from prepare import groups
from spectrogram import REGIONS, VOTES, WINDOW, crop, kl_rows, representatives, targets
from train import assess_oof, target_for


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
            **{f"{region}_{i}": [1.0, None, 3.0, -1.0] for i in range(100) for region in REGIONS},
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
    pl.read_csv(sample).with_columns(pl.lit(2).alias("eeg_id")).write_csv(sample)
    with pytest.raises(ValueError, match="提出キー"):
        predict_submission(tmp_path, archive)
