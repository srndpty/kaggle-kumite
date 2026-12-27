"""7位の強い拡張から学習時の左右反転だけを取り出す。候補外の独立検証。"""

import argparse
from dataclasses import replace
from typing import Any

import torch
from experiment import PLAN, run


def flip(x: torch.Tensor) -> torch.Tensor:
    mask = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5
    return torch.where(mask, x.flip(-1), x)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", default="")
    args = parser.parse_args()
    cfg: dict[str, Any] = dict(PLAN.configuration or {})
    cfg.update(augmentation="train_horizontal_flip_p0.5", recipes={"E04": cfg["recipes"]["E00"]})
    independent = replace(PLAN, candidates=("E04",), configuration=cfg)
    run("E04", args.attempt, plan=independent, augment=flip, extra=("reproduce",))
