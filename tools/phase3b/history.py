"""分析コードの宣言値に対して同一パスの Git 本文を検索する。履歴は実行しない。"""

import json
import subprocess
import sys
from functools import cache
from hashlib import sha256
from pathlib import Path


@cache
def previous(name: str):
    objects = (
        subprocess.check_output(
            ["git", "log", "HEAD", "--format=", "--raw", "--no-abbrev", "--", name]
        )
        .decode()
        .splitlines()
    )
    hashes: dict[str, dict[str, str]] = {}
    for line in objects:
        if not line.startswith(":"):
            continue
        oid = line.split()[3]
        if not oid.strip("0"):
            continue
        raw = subprocess.check_output(["git", "cat-file", "blob", oid])
        for encoding, b in (
            ("git", raw),
            ("crlf", raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")),
        ):
            hashes.setdefault(sha256(b).hexdigest(), dict(blob=oid, mode=encoding))
    return hashes


def main():
    paths = subprocess.run(
        ["git", "grep", "-l", '"analysis_id"', "--", "competitions/*.json"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    with Path(sys.argv[1]).open("x", encoding="utf8") as f:
        for k in paths:
            doc = json.loads(Path(k).read_text("utf8"))
            entries: dict[str, dict[str, str]] = {}
            for path, h in doc["code_files"].items():
                p = Path(path)
                if not path.startswith(("competitions/", "src/kumite/")):
                    p = Path(*Path(k).parts[:2]) / p
                if p.is_absolute() or ".." in p.parts:
                    raise ValueError(path)
                if p.is_file() and sha256(p.read_bytes()).hexdigest() == h:
                    continue
                entries[p.as_posix()] = previous(p.as_posix()).get(h, dict(mode="unknown"))
            print(json.dumps(dict(path=k, changed=entries)), file=f, flush=True)


if __name__ == "__main__":
    main()
