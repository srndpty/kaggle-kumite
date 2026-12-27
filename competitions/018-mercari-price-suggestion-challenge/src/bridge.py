"""Kaggle スクリプト生成と、実行済み固定標本の照合。"""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from design import CONFIG, ROOT
from portable import fixture

from kumite.contracts import CheckRecorder

PORTABLE = Path(__file__).with_name("portable.py")
PARITY = ROOT / "outputs/parity/fixture.json"


def program() -> str:
    return PORTABLE.read_text(encoding="utf-8").replace("\r\n", "\n")


def parity_script() -> str:
    code = program()
    recipes = CONFIG["configuration"]["features"]["recipes"]
    return (
        code
        + f"""
import shutil
print("7z",shutil.which("7z"))
records={{name:fixture({{"hash":spec}}) for name,spec in {recipes!r}.items()}}
records["source"]={hashlib.sha256(code.encode()).hexdigest()!r}
Path("fixture.json").write_text(json.dumps(records))
"""
    )


def metadata(key: str) -> dict[str, Any]:
    return dict(
        id="shion5/kumite-mercari-018-" + key,
        title="Kumite Mercari 018 " + key.title(),
        code_file="run.py",
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=False,
        enable_internet=False,
        competition_sources=[ROOT.name[4:]],
    )


def bundle(dest: Path, key: str, code: str) -> None:
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "run.py").write_text(code, encoding="utf-8", newline="\n")
    (dest / "kernel-metadata.json").write_text(json.dumps(metadata(key)), encoding="utf-8")


def compare(rec: CheckRecorder, cfg: dict[str, Any]) -> None:
    remote = json.loads(PARITY.read_text(encoding="utf-8"))
    if remote["source"] != hashlib.sha256(program().encode()).hexdigest():
        raise ValueError("Notebook のコードが不一致")
    left = fixture(cfg)
    right = remote[cfg["recipe"]]
    if set(left) != set(right):
        raise ValueError("Notebook 標本の項目が不一致")
    for key in left:
        rec.verify_parity(
            "execution_path_parity" if key == "prediction" else "fixture_" + key,
            boundary="feature_build",
            left_label="local",
            right_label="Kaggle",
            left=np.atleast_1d(left[key]),
            right=np.atleast_1d(right[key]),
            rtol=1e-5 if key in ("unit", "prediction") else 0,
            atol=1e-5 if key in ("unit", "prediction") else 0,
            subject_paths={"fixture": PARITY},
        )


if __name__ == "__main__":
    bundle(ROOT / "outputs/fixture-script", "parity", parity_script())
