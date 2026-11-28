"""保存済み OOF の区分別 ROC-AUC とユーザー単位のペア bootstrap。"""

import argparse
import json

import numpy as np
from features import PAIR, SEED, load_events
from train import COMP, DATA, auc, evaluation_for

from kumite.provenance import files_sha256
from kumite.quality_gates import dense_oof, verify_cv_run
from kumite.runs import RunStore


class WeightedAUC:
    """スコア順と同点区間を固定し、再標本化のたびにソートする費用を省く。"""

    def __init__(self, labels: np.ndarray, scores: np.ndarray, users: np.ndarray):
        order = np.argsort(scores)
        ranked = scores[order]
        self.starts = np.r_[0, 1 + np.flatnonzero(ranked[1:] != ranked[:-1])]
        self.positive = labels[order] == 1
        self.users = users[order]

    def score(self, weights: np.ndarray) -> float:
        rows = weights[self.users]
        positives = np.add.reduceat(rows * self.positive, self.starts)
        negatives = np.add.reduceat(rows, self.starts) - positives
        pairs = positives.sum() * negatives.sum()
        if not pairs:
            return float("nan")
        return float(np.dot(positives, np.cumsum(negatives) - 0.5 * negatives) / pairs)


def report(ids: list[str], draws: int) -> dict[str, object]:
    events = load_events(DATA, "train")
    digest = files_sha256(DATA / name for name in ("train.csv", "songs.csv"))
    labels, splits, _ = evaluation_for(events, digest)
    assess = dense_oof(labels, splits, auc, expected_shape=labels.shape, data_hash=digest)
    store = RunStore(COMP)
    scores = {}
    for run_id in ids:
        verify_cv_run(store, run_id, assess)
        scores[run_id] = store.load_array(run_id, "oof.npy")
    _, user_ids = np.unique(events["msno"].to_numpy(), return_inverse=True)
    user_count = int(user_ids.max()) + 1
    counts = np.zeros((2, len(labels)), dtype=np.int32)
    for train, valid in splits:
        for i, key in enumerate(PAIR):
            counts[i, valid] = (
                events[valid]
                .select(key)
                .join(events[train].group_by(key).len(), on=key, how="left", maintain_order="left")[
                    "len"
                ]
                .fill_null(0)
                .to_numpy()
            )

    slices = {}
    for name, mask in {
        "unseen_user": counts[0] == 0,
        "unseen_song": counts[1] == 0,
        "song_1_to_5": (counts[1] >= 1) & (counts[1] <= 5),
        "song_6_to_49": (counts[1] >= 6) & (counts[1] <= 49),
        "song_50_plus": counts[1] >= 50,
    }.items():
        y = labels[mask]
        slices[name] = {
            "rows": len(y),
            "positive_rate": float(y.mean()) if len(y) else None,
            "auc": {run_id: auc(y, values[mask]) for run_id, values in scores.items()}
            if np.unique(y).size == 2
            else None,
        }

    # 各モデルに同じユーザー再標本化を適用する。
    intervals = {}
    baseline = None
    for run_id, values in scores.items():
        ranking = WeightedAUC(labels, values, user_ids)
        rng = np.random.default_rng(SEED)
        replicates = np.array(
            [
                ranking.score(
                    np.bincount(rng.integers(user_count, size=user_count), minlength=user_count)
                )
                for _ in range(draws)
            ]
        )
        if baseline is None:
            baseline = replicates
            continue
        delta = replicates - baseline
        valid_delta = delta[np.isfinite(delta)]
        intervals[run_id] = {
            "delta": auc(labels, values) - auc(labels, scores[ids[0]]),
            "valid_draws": len(valid_delta),
            "interval_95": np.quantile(valid_delta, [0.025, 0.975]).tolist()
            if len(valid_delta)
            else None,
        }
    return {"baseline": ids[0], "draws": draws, "intervals": intervals, "slices": slices}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--draws", type=int, default=200)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws は正の整数が必要です")
    print(json.dumps(report(args.run_ids, args.draws), allow_nan=False))


if __name__ == "__main__":
    main()
