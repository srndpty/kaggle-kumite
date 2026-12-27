"""P6 選定外。E00 に学習時の左右反転だけを加える。"""

import argparse

import numpy as np
import torch
from experiment import load, run
from network import setup


def horizontal_flip(images: torch.Tensor, epoch: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng([seed, epoch, 61])
    mask = torch.as_tensor(rng.random(len(images)) < 0.5, device=images.device)
    return torch.where(mask[:, None, None, None], images.flip(-1), images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", default="")
    setup()
    run(
        load(),
        "P60",
        attempt=parser.parse_args().attempt,
        aug=horizontal_flip,
        extra=("src/replicate.py",),
    )
