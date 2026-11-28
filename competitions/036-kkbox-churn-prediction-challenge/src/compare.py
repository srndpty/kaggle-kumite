"""検証月の保存予測を会員単位で比較する。"""

import argparse
import json
from dataclasses import asdict

import numpy as np
from features import ID
from prepare import COMP, load_snapshots
from train import evaluation_for, logloss, point_loss

from kumite.bootstrap import group_bootstrap_diff
from kumite.quality_gates import dense_oof, verify_cv_run
from kumite.runs import RunStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidates", nargs="+")
    args = parser.parse_args()
    (feb, mar), digest = load_snapshots("feb", "mar")
    labels, splits, evaluation = evaluation_for(feb, mar, digest)
    assess = dense_oof(
        labels, splits, logloss, expected_shape=labels.shape, data_hash=evaluation.data_hash
    )
    valid = splits[0][1]
    store = RunStore(COMP)
    users = mar[ID].to_numpy()
    previous_users = set(feb[ID].to_list())
    previous = np.asarray([user in previous_users for user in users], dtype=np.bool_)
    counts = mar["total_count"].fill_null(0).to_numpy()
    slices = {
        "returning": previous,
        "first_in_label_cohort": ~previous,
        "no_history": counts == 0,
        "1_to_5": (counts >= 1) & (counts <= 5),
        "6_plus": counts >= 6,
    }

    def losses(run_id: str) -> np.ndarray:
        verify_cv_run(store, run_id, assess)
        return point_loss(labels[valid], store.load_array(run_id, "oof.npy")[valid])

    baseline = losses(args.baseline)
    for run_id in args.candidates:
        values = losses(run_id)
        diff = group_bootstrap_diff(
            baseline, values, users, transform=lambda v: v, n_bootstrap=1000
        )
        print(
            json.dumps(
                {
                    "run": run_id,
                    "logloss": float(values.mean()),
                    "difference": asdict(diff),
                    "slices": {
                        name: {
                            "members": int(mask.sum()),
                            "delta": float((values[mask] - baseline[mask]).mean()),
                        }
                        for name, mask in slices.items()
                        if mask.any()
                    },
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
