"""公式 API とローカル再生で共用する推論経路。"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from replay import COLUMNS, INPUTS, Replay


class Predictor:
    def __init__(self, path: Path, model: lgb.Booster) -> None:
        self.model = model
        columns = json.loads((path / "columns.json").read_bytes())
        if columns != model.feature_name():
            raise ValueError("Export columns differ from model")
        self.indices = [COLUMNS.index(name) for name in columns]
        with np.load(path / "questions.npz", allow_pickle=False) as lookup:
            self.replay = Replay(lookup["parts"], lookup["tags"])
        with np.load(path / "initial.npz", allow_pickle=False) as initial:
            for role in (-1, 0, 1, 2):
                self.replay.restore(
                    initial[f"state_{role}"], initial[f"rings_{role}"], initial[f"container_{role}"]
                )

    def predict(self, batch: pd.DataFrame, expected: np.ndarray) -> pd.DataFrame:
        events = np.column_stack(
            [batch[name].to_numpy(dtype=np.float64, na_value=np.nan) for name in INPUTS]
        )
        if not np.array_equal(events[events[:, 3] == 0, 0], expected):
            raise ValueError("Sample row IDs differ from predicted question rows")
        ids, features = self.replay.step(
            events,
            batch["user_id"].to_numpy(),
            batch["task_container_id"].to_numpy(),
            batch["prior_group_answers_correct"].iloc[0],
        )
        prediction = (
            np.asarray(self.model.predict(features[:, self.indices], num_threads=12))
            if len(ids)
            else np.empty(0, dtype=np.float64)
        )
        if (
            prediction.shape != ids.shape
            or not np.isfinite(prediction).all()
            or ((prediction < 0) | (prediction > 1)).any()
        ):
            raise ValueError("Invalid submission probability")
        return pd.DataFrame({"row_id": ids, "answered_correctly": prediction})
