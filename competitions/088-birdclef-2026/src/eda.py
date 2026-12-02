"""事前診断と公式データの集計。"""

import argparse
import json
from collections import Counter

import numpy as np
import torch
from dataset import Dataset
from model import predict
from train import COMP, ROOT, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    data = Dataset(ROOT)
    payload = {
        "focal_recordings": len(data.focal),
        "focal_species": len(set(data.focal_labels)),
        "labeled_recordings": len(data.groups),
        "labeled_windows": len(data.windows),
        "groups": len(set(data.groups.values())),
        "windows_per_fold": dict(Counter(map(int, data.folds))),
        "constant_reference": evaluate(data, np.full(data.targets.shape, 0.5, dtype=np.float32)),
    }
    if not args.summary_only:
        from sanity import overfit

        torch.set_num_threads(4)
        payload["focal_sanity"] = overfit(data, predict)
    output = COMP / "outputs"
    output.mkdir(exist_ok=True)
    (output / "eda.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
