"""合成データのコンペ一式。CV の入口を通すテストで共有する。"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import experiment
import pytest
from data import Dataset, load_dataset
from experiment import SOURCE_FILES
from synthetic import BACKBONE, write_competition, write_weights


def _small_plan(sha: str, plan_file: str) -> str:
    """本番の計画から、モデル・エポック数・候補だけを小さくしたもの。"""
    text = (experiment.CODE_DIR / plan_file).read_text(encoding="utf-8")
    for key, value in {
        "epochs": "6", "batch_size": "8", "new_per_batch": "4", "embedding": "16", "lr": "0.002",
        "backbone": f'"{BACKBONE}"', "weights_sha256": f'"{sha}"', "scale": "10.0",
    }.items():  # fmt: skip
        text, n = re.subn(rf"(?m)^{key} = .*$", f"{key} = {value}", text)
        assert n == 1, key
    if plan_file == "selection.toml":
        text = text.replace('"E04", "E03", "E02"]', '"E04", "E02"]')
        text = re.sub(r"\[recipes\.E03\].*?(?=\[recipes\.E04\])", "", text, flags=re.S)
    return text


@pytest.fixture(scope="module")
def comp(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("comp") / "038-humpback-whale-identification"
    write_competition(root)
    for name in SOURCE_FILES:
        if name != "source_files.json":
            (root / name).parent.mkdir(exist_ok=True)
            shutil.copy2(experiment.CODE_DIR / name, root / name)
    sha = write_weights(root)
    for plan in ("selection.toml", "diagnostics.toml"):
        (root / plan).write_text(_small_plan(sha, plan), encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def data(comp: Path) -> Dataset:
    return load_dataset(comp, build=True)
