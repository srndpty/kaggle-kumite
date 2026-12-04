"""公式逐次 API 用の推論入口。F00 とコンペの src を Notebook に配置する。"""

import argparse
import importlib
import sys
from pathlib import Path

import lightgbm as lgb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1] / "src")
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    serving = importlib.import_module("serving")
    model = lgb.Booster(model_file=str(args.export / "model.txt"))
    pipeline = serving.Predictor(args.export, model)
    environment = importlib.import_module("riiideducation").make_env()
    for batch, sample in environment.iter_test():
        environment.predict(pipeline.predict(batch, sample["row_id"].to_numpy()))


if __name__ == "__main__":
    main()
