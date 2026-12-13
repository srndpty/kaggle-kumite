"""Sigmoid で範囲内に見える異常なロジットを前段で拒否する。"""

import pytest
import torch
from ink_model import probabilities
from torch import nn


class InfiniteLogits(nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return torch.full_like(value, torch.inf)


def test_raw_infinite_logits_are_rejected_before_sigmoid():
    with pytest.raises(ValueError, match="ロジットが非有限"):
        probabilities(InfiniteLogits(), torch.zeros((1, 1, 2, 2)), False)
