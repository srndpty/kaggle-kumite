"""#060 の画像キャッシュがないため、保存した凍結特徴から E01 の摂動検査を行う。"""

import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from kumite.checks import check_label_independence, shift_labels
from kumite.crossfit import folds_to_splits
from kumite.provenance import file_sha256


def main():
    d = next(Path("competitions").glob("060-state-farm-*"))
    sys.path.insert(0, str(d / "src"))
    t = import_module("leak_check")
    train = import_module("dataset").load_train()
    folds = t.SPLITS["driver"][1](train)
    t.check_driver_disjoint(train, folds)
    try:
        t.check_driver_disjoint(train, t.SPLITS["random"][1](train))
    except ValueError:
        pass
    else:
        raise ValueError("ランダム分割の異常対照")

    def load(part: str):
        p = d / "outputs/features" / f"resnet50.a1_in1k_240x320_{part}.npy"
        meta = json.loads(p.with_suffix(".json").read_bytes())
        if file_sha256(p) != meta["files"][p.name]["sha256"] or meta["meta"][
            "images"
        ] != file_sha256(d / "data/cache_manifest_320x240.json"):
            raise ValueError("ハッシュ不一致")
        return np.load(p)

    x, xt = load("train"), load("test")
    tr, va = folds_to_splits(folds)[0]
    y = train.label.to_numpy()
    hide = np.zeros(len(y), bool)
    hide[va] = True

    def build(labels: NDArray[np.int64]):
        a, b, _ = t.linear_probe(x[tr], labels[tr], x[va], xt, t.EXPERIMENTS["E01"].params["C"])
        return [a, b]

    check_label_independence(build, y, shift_labels(y, hide, t.N_CLASSES))
    print("E01", len(va), "OK")


if __name__ == "__main__":
    main()
