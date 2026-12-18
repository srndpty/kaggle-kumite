import json
from pathlib import Path

import pytest

from kumite.kaggle_notebook import (
    NotebookSpec,
    validate_cpu_notebook,
    validate_notebook,
    write_cpu_notebook,
    write_notebook,
)

KERNEL = {"kernel_id": "test/kernel", "title": "Kernel", "competition": "sample"}
SOURCE = "print('valid')\n"


def test_cpu_notebook_accepts_generated_payload(tmp_path: Path) -> None:
    write_cpu_notebook(tmp_path, SOURCE, **KERNEL)
    assert validate_cpu_notebook(tmp_path, SOURCE, **KERNEL) == SOURCE


def test_cpu_notebook_is_written_with_lf(tmp_path: Path) -> None:
    write_cpu_notebook(tmp_path, SOURCE, **KERNEL)
    for name in ("submit.ipynb", "kernel-metadata.json"):
        data = (tmp_path / name).read_bytes()
        assert b"\n" in data and b"\r" not in data


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("is_private", False),
        ("enable_internet", True),
        ("enable_gpu", True),
        ("competition_sources", ["other"]),
        ("id", "other/kernel"),
    ],
)
def test_cpu_notebook_rejects_metadata(tmp_path: Path, key: str, value: object) -> None:
    write_cpu_notebook(tmp_path, SOURCE, **KERNEL)
    path = tmp_path / "kernel-metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata[key] = value
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_cpu_notebook(tmp_path, SOURCE, **KERNEL)


@pytest.mark.parametrize("extra_cell", [False, True])
def test_cpu_notebook_rejects_modified_code(tmp_path: Path, extra_cell: bool) -> None:
    write_cpu_notebook(tmp_path, SOURCE, **KERNEL)
    path = tmp_path / "submit.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    if extra_cell:
        notebook["cells"].append(notebook["cells"][0].copy())
    else:
        notebook["cells"][0]["source"] = ["print('changed')\n"]
    path.write_text(json.dumps(notebook), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_cpu_notebook(tmp_path, SOURCE, **KERNEL)


def test_cpu_notebook_rejects_invalid_syntax(tmp_path: Path) -> None:
    write_cpu_notebook(tmp_path, "if:", **KERNEL)
    with pytest.raises(SyntaxError):
        validate_cpu_notebook(tmp_path, "if:", **KERNEL)


@pytest.mark.parametrize("name", ["submit.ipynb", "kernel-metadata.json"])
def test_cpu_notebook_requires_files(tmp_path: Path, name: str) -> None:
    write_cpu_notebook(tmp_path, SOURCE, **KERNEL)
    (tmp_path / name).unlink()
    with pytest.raises(FileNotFoundError):
        validate_cpu_notebook(tmp_path, SOURCE, **KERNEL)


def test_generic_notebook_supports_gpu_and_datasets(tmp_path: Path) -> None:
    spec = NotebookSpec(
        kernel_id="shion5/gldv2-prep",
        title="GLDv2 Prep",
        competition_sources=("landmark-recognition-2020",),
        dataset_sources=("shion5/kumite-wheel",),
        code_file="prep.ipynb",
        enable_gpu=True,
    )
    write_notebook(tmp_path, SOURCE, spec)
    assert validate_notebook(tmp_path, SOURCE, spec) == SOURCE
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is True
    assert meta["dataset_sources"] == ["shion5/kumite-wheel"]
    assert "kernel_sources" not in meta
    assert meta["code_file"] == "prep.ipynb"

    with pytest.raises(ValueError):
        validate_notebook(
            tmp_path,
            SOURCE,
            NotebookSpec(
                kernel_id=spec.kernel_id,
                title=spec.title,
                competition_sources=spec.competition_sources,
                dataset_sources=("shion5/other",),
                code_file=spec.code_file,
                enable_gpu=True,
            ),
        )
