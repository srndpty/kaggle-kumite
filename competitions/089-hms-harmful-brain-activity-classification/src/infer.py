"""学習済み fold を使うオフライン提出の入口。"""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
import torch
from model import network, normalize, validate_statistics
from spectrogram import TEST_OFFSET, VOTES, kl_rows, load_crop


def predict_submission(raw: Path, checkpoints: Path) -> pl.DataFrame:
    query = pl.read_csv(raw / "test.csv")
    sample = pl.read_csv(raw / "sample_submission.csv")
    if (
        sample.columns != ["eeg_id", *VOTES]
        or query["eeg_id"].n_unique() != query.height
        or not sample["eeg_id"].equals(query["eeg_id"])
    ):
        raise ValueError("公式提出キーが一致しません")
    models = []
    with ZipFile(checkpoints) as bundle:
        for i in range(3):
            state = torch.load(
                BytesIO(bundle.read(f"fold-{i}.pt")), weights_only=True, map_location="cpu"
            )
            model = network().eval()
            model.load_state_dict(state["state"])
            validate_statistics(state["mean"], state["scale"])
            models.append((model, state["mean"], state["scale"]))
    predictions = []
    with torch.inference_mode():
        for spec in query["spectrogram_id"]:
            x = torch.from_numpy(
                load_crop(raw / "test_spectrograms" / f"{spec}.parquet", TEST_OFFSET)
            )[None]
            pred = [
                model(normalize(x, mean, scale)).softmax(1).numpy()[0]
                for model, mean, scale in models
            ]
            predictions.append(np.mean(pred, axis=0))
    probabilities = np.asarray(predictions, dtype=np.float64)
    kl_rows(np.full_like(probabilities, 1 / len(VOTES)), probabilities)
    return sample.select("eeg_id").hstack(pl.DataFrame(probabilities, schema=list(VOTES)))


def main() -> None:
    inputs = Path("/kaggle/input")
    raw = [
        p.parent
        for p in inputs.rglob("sample_submission.csv")
        if (p.parent / "test_spectrograms").is_dir()
    ]
    weights = list(inputs.rglob("folds.zip"))
    if len(raw) != 1 or len(weights) != 1:
        raise ValueError("公式入力と重みバンドルを１件ずつ指定してください")
    predict_submission(raw[0], weights[0]).write_csv("/kaggle/working/submission.csv")


if __name__ == "__main__":
    main()
