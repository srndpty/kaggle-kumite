"""Kaggle 提出・前処理用 Notebook とメタデータの生成。"""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class NotebookSpec:
    """Kaggle Notebook と `kernel-metadata.json` の仕様。"""

    kernel_id: str
    title: str
    competition_sources: tuple[str, ...] = ()
    dataset_sources: tuple[str, ...] = ()
    kernel_sources: tuple[str, ...] = ()
    code_file: str = "submit.ipynb"
    is_private: bool = True
    enable_gpu: bool = False
    enable_internet: bool = False

    def __post_init__(self) -> None:
        if "/" not in self.kernel_id or not all(self.kernel_id.split("/", 1)):
            raise ValueError(f"kernel_id は 'owner/slug' 形式が必要です: {self.kernel_id!r}")
        if not self.title:
            raise ValueError("title は空にできません")
        if not self.code_file.endswith(".ipynb") or "/" in self.code_file or "\\" in self.code_file:
            raise ValueError(
                f"code_file はディレクトリを含まない .ipynb 名が必要です: {self.code_file!r}"
            )


def _payloads(source: str, spec: NotebookSpec) -> tuple[tuple[str, dict[str, object]], ...]:
    notebook: dict[str, object] = {
        "cells": [
            {
                "cell_type": "code",
                "id": "inference",
                "metadata": {},
                "source": source.splitlines(keepends=True),
                "execution_count": None,
                "outputs": [],
            }
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    metadata: dict[str, object] = {
        "id": spec.kernel_id,
        "title": spec.title,
        "code_file": spec.code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": spec.is_private,
        "enable_gpu": spec.enable_gpu,
        "enable_internet": spec.enable_internet,
        "competition_sources": list(spec.competition_sources),
    }
    if spec.dataset_sources:
        metadata["dataset_sources"] = list(spec.dataset_sources)
    if spec.kernel_sources:
        metadata["kernel_sources"] = list(spec.kernel_sources)
    return ((spec.code_file, notebook), ("kernel-metadata.json", metadata))


def write_notebook(output: Path, source: str, spec: NotebookSpec) -> None:
    """仕様に従った Notebook と `kernel-metadata.json` を書き出す。"""
    output.mkdir(parents=True, exist_ok=True)
    for name, value in _payloads(source, spec):
        (output / name).write_text(json.dumps(value, indent=2), encoding="utf-8", newline="\n")


def validate_notebook(output: Path, source: str, spec: NotebookSpec) -> str:
    """生成したコードと実行設定を仕様と厳密照合する。"""
    for name, expected in _payloads(source, spec):
        actual = json.loads((output / name).read_text(encoding="utf-8"))
        if actual != expected:
            raise ValueError(f"Notebook のコードまたは実行設定が不正です: {name}")
    compile(source, spec.code_file, "exec")
    return source


def write_cpu_notebook(
    output: Path, source: str, *, kernel_id: str, title: str, competition: str
) -> None:
    """非公開・インターネット無効の CPU 提出 Notebook を書き出す。"""
    write_notebook(
        output,
        source,
        NotebookSpec(kernel_id=kernel_id, title=title, competition_sources=(competition,)),
    )


def validate_cpu_notebook(
    output: Path, source: str, *, kernel_id: str, title: str, competition: str
) -> str:
    """生成したコードと実行設定を照合する。"""
    return validate_notebook(
        output,
        source,
        NotebookSpec(kernel_id=kernel_id, title=title, competition_sources=(competition,)),
    )
