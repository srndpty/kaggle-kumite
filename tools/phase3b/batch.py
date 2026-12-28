import concurrent.futures
import os
import subprocess
import sys
from pathlib import Path

mode = sys.argv[1]
out = Path(sys.argv[2])
if mode not in ("analysis", "rescore") or out.resolve().parent != Path("tmp").resolve():
    raise ValueError("監査の種類または出力先が不正です")
if not sys.argv[3:] or not set(sys.argv[3:]) <= {str(i) for i in range(1, 101)}:
    raise ValueError("番号は 1〜100 の整数です")
if len(set(sys.argv[3:])) != len(sys.argv[3:]):
    raise ValueError("番号重複")
out.mkdir()
(out / "targets.txt").write_text(" ".join(sys.argv[3:]), encoding="ascii")
env = dict(
    os.environ,
    TMP=str(out.resolve()),
    TEMP=str(out.resolve()),
    NUMBA_CACHE_DIR=str(out.resolve()),
    PYTHONUTF8="1",
    HF_HUB_OFFLINE="1",
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    POLARS_MAX_THREADS="4",
    OPENBLAS_NUM_THREADS="1",
)


def execute(n: str):
    with (out / (n + ".log")).open("x") as f:
        try:
            code = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-I",
                    "-X",
                    "utf8",
                    f"tools/phase3b/{mode}.py",
                    n,
                    str(out / (n + ".jsonl")),
                ],
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                timeout=1800,
            ).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    print(n, code, flush=True)
    return code


with concurrent.futures.ThreadPoolExecutor(2) as pool:
    codes = list(pool.map(execute, sys.argv[3:]))
    sys.exit(2 if any(codes) else 0)
