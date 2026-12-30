"""全体検査でも掲載文書を固定スナップショットと照合する。"""

import subprocess
import sys
from pathlib import Path


def test_reviewed_documents() -> None:
    subprocess.run(
        [sys.executable, "-I", "-S", "tools/phase5b/check.py"],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
