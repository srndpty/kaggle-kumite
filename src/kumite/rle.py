"""１始まりのランレングス符号化。"""

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Mask:
    starts: np.ndarray
    ends: np.ndarray

    @property
    def area(self) -> int:
        return int((self.ends - self.starts).sum())


def parse(encoded: str, shape: tuple[int, int]) -> Mask:
    pixels = shape[0] * shape[1]
    tokens = np.asarray(encoded.split(), dtype=np.int64)
    if len(tokens) % 2:
        raise ValueError("RLE の区間指定が不完全です")
    if np.any((tokens[::2] < 1) | (tokens[::2] > pixels)):
        raise ValueError("RLE の開始画素が範囲外です")
    starts, lengths = tokens[::2] - 1, tokens[1::2]
    if np.any((lengths < 1) | (lengths > pixels - starts)):
        raise ValueError("RLE の区間が範囲外です")
    ends = starts + lengths
    if np.any(ends[:-1] > starts[1:]):
        raise ValueError("RLE の区間が重複または未整列です")
    return Mask(starts, ends)


def decode(encoded: str, shape: tuple[int, int], *, order: Literal["C", "F"]) -> np.ndarray:
    rle = parse(encoded, shape)
    mask = np.zeros(shape[0] * shape[1], dtype=bool)
    for start, end in zip(rle.starts, rle.ends, strict=True):
        mask[start:end] = True
    return mask.reshape(shape, order=order)


def encode(mask: np.ndarray, *, order: Literal["C", "F"]) -> str:
    if mask.ndim != 2 or mask.dtype != np.dtype(bool):
        raise ValueError("RLE マスクは２次元の bool 配列が必要です")
    edges = np.flatnonzero(np.diff(mask.ravel(order=order), prepend=False, append=False))
    edges[1::2] -= edges[::2]
    edges[::2] += 1
    return " ".join(edges.astype(str))
