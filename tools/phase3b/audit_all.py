"""全枠の対象を先に照合し、個別の監査 ID で analysis 水準を要求する。"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kumite.audit.cli import catalog, check_scope, run
from kumite.catalog import Competition


def main():
    root = Path.cwd()
    rows = catalog(root)
    check_scope(rows, (root / "PROGRESS.md").read_text("utf8"), range(1, 101))
    prefix = sys.argv[1]

    def inspect(c: Competition):
        rc = run(root, c.number, "analysis", f"{prefix}-{c.number:03}")
        print("DONE", c.number, rc, flush=True)
        return rc

    with ThreadPoolExecutor(3) as pool:
        return max(pool.map(inspect, sorted(rows, key=lambda c: c.number not in (18, 61, 100))))


if __name__ == "__main__":
    sys.exit(main())
