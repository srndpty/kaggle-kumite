"""現行契約を変更せず、過去の封印ソースを一時 checkout に戻す監査入口。"""

import argparse
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import review_archive
from experiment import COMP


def historical_checkout(root: Path, directory: Path, names: set[str]) -> Path:
    clean = ORIGINAL_CHECKOUT(root, directory, names)
    environment = dict(os.environ)
    environment["GIT_CEILING_DIRECTORIES"] = str(directory)
    subprocess.run(
        ["git", "apply", "--reverse", "--unidiff-zero", str(COMP / "historical-source.patch")],
        cwd=clean,
        env=environment,
        check=True,
    )
    return clean


ORIGINAL_CHECKOUT = review_archive.checkout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit", "verify"), default="audit")
    args = parser.parse_args()
    with patch.object(review_archive, "checkout", historical_checkout):
        review_archive.projection(COMP, args.mode)


if __name__ == "__main__":
    main()
