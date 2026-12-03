"""固定済み F00 の推論経路と凍結特徴を、ラベルなしで比較する。"""

import json
import runpy
import tempfile
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import torch
from experiment import COMP, OUTPUT, load_dataset
from scipy.stats import rankdata
from stage_kaggle import stage


def main() -> None:
    data = load_dataset(COMP, historical=True)
    test = data.tables["test"]
    rows = (
        test.assign(length=test["text"].str.len())
        .assign(bucket=lambda t: pd.cut(t["length"], [-1, 80, 250, float("inf")]))
        .groupby(["lang", "bucket"], observed=True)
        .sample(n=4, random_state=42)
        .index.to_numpy()
    )
    expected = data.embeddings["test"][rows]
    with tempfile.TemporaryDirectory(dir=OUTPUT) as folder:
        target = Path(folder) / "package"
        stage("F00", "shion5", target)
        model_dir = target / "dataset"
        embed = runpy.run_path(str(target / "notebook/kaggle_predict.py"))["embed"]
        model = joblib.load(model_dir / "model.joblib")["models"][0]
        reference = model.predict_proba(expected)[:, 1]
        result: dict[str, object] = {"ids": test["id"].iloc[rows].tolist()}
        passes = []
        cuda_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        for device in ("cpu", "cuda") if cuda_bf16 else ("cpu",):
            with patch.object(torch.cuda, "is_available", return_value=device == "cuda"):
                actual = embed(test["text"].iloc[rows].tolist(), model_dir)
            predicted = model.predict_proba(actual)[:, 1]
            distance = np.abs(actual - expected)
            delta = np.abs(predicted - reference)
            cosine = (actual * expected).sum(1) / (
                np.linalg.norm(actual, axis=1) * np.linalg.norm(expected, axis=1)
            )
            rank = float(np.corrcoef(rankdata(reference), rankdata(predicted))[0, 1])
            within_tolerance = bool(
                cosine.min() >= 0.995
                and delta.max() <= 0.03
                and delta.mean() <= 0.003
                and rank >= 0.999
            )
            passes.append(within_tolerance)
            result[device] = {
                "embedding_max": float(distance.max()),
                "embedding_mean": float(distance.mean()),
                "cosine_min": float(cosine.min()),
                "cosine_mean": float(cosine.mean()),
                "probability_max": float(delta.max()),
                "probability_mean": float(delta.mean()),
                "spearman": rank,
                "passes": within_tolerance,
            }
    (OUTPUT / "review-parity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not all(passes):
        raise ValueError("Notebook inference differs beyond the allowed tolerance")


if __name__ == "__main__":
    main()
