"""保存済みチェックポイントの画素確率を固定検証で比較する。"""

import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from contrail_data import SIZE, checked_bytes
from contrail_model import Settings, UNet, probability
from torch.nn.functional import interpolate
from torch.utils.data import DataLoader
from train import ROOT, WEIGHTS, Tiles, assessor, load_manifest

from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore

THRESHOLDS = (0.01, 0.05, 0.10, 0.20, 0.30, 0.50)


def diagnose(run_id: str, manifest, digest: str) -> dict[str, object]:
    store = RunStore(ROOT)
    record = verify_cv_run(store, run_id, assessor(manifest, digest))
    config = Settings(**record.params["model"])
    model = UNet().cuda().eval()
    weights = checked_bytes(store.artifact_path(run_id, WEIGHTS), record.artifacts[WEIGHTS])
    model.load_state_dict(torch.load(BytesIO(weights), weights_only=True, map_location="cpu"))
    tiles = Tiles("validation", manifest["validation"], config, record.params["normalization"])
    cutoffs = np.asarray(THRESHOLDS, dtype=np.float32)
    edges = np.unique(np.r_[np.linspace(0, 1, 65537, dtype=np.float32), cutoffs])
    hist = np.zeros((2, len(edges) - 1), dtype=np.int64)
    maxima = np.zeros(2)
    with torch.inference_mode():
        for x, truth in DataLoader(tiles, batch_size=config.batch, num_workers=4):
            predictions = probability(model, x.cuda(), config)
            if config.size != SIZE:
                predictions = interpolate(
                    predictions, (SIZE, SIZE), mode="bilinear", align_corners=False
                )
            values = predictions.cpu().numpy()
            hard = truth.numpy().astype(np.bool_)
            for index, mask in enumerate((~hard, hard)):
                subset = values[mask]
                hist[index] += np.histogram(subset, bins=edges)[0]
                if subset.size:
                    maxima[index] = max(maxima[index], float(subset.max()))
    fp, tp = hist[:, ::-1].cumsum(axis=1)[:, ::-1]
    positives = int(tp[0])
    predicted = tp + fp
    precision = np.divide(tp, predicted, where=predicted > 0, out=np.zeros_like(tp, dtype=float))
    scores = 2 * tp / (positives + predicted)
    if not np.isclose(
        scores[np.searchsorted(edges, config.threshold)], record.oof_score, atol=1e-12, rtol=0
    ):
        raise ValueError(f"{run_id}: checkpoint inference differs from saved OOF")
    return {
        "max": maxima.tolist(),
        "quantiles_10_50_90_99": [
            edges[
                np.searchsorted(row.cumsum(), row.sum() * np.array([0.1, 0.5, 0.9, 0.99]))
            ].tolist()
            for row in hist
        ],
        "prevalence": positives / int(predicted[0]),
        "pr_auc_average_precision_binned": float(precision @ hist[1] / positives),
        "thresholds": {
            str(threshold): {
                "dice": float(scores[i]),
                "precision": float(precision[i]) if predicted[i] else None,
                "recall": float(tp[i] / positives),
                "predicted_rate": float(predicted[i] / predicted[0]),
            }
            for threshold, i in zip(THRESHOLDS, np.searchsorted(edges, cutoffs), strict=True)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest, digest = load_manifest()
    with args.output.open("x", encoding="utf-8") as out:
        for run_id in ("E00", "E01", "E02", "E03"):
            data = json.dumps({run_id: diagnose(run_id, manifest, digest)}, allow_nan=False)
            print(data, flush=True)
            out.write(data + "\n")
            out.flush()


if __name__ == "__main__":
    main()
