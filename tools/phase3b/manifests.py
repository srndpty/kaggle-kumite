"""追跡された分析マニフェストを当時の基準ディレクトリで照合する。"""

import json
import subprocess
import sys
from pathlib import Path

from kumite.catalog import load_catalog
from kumite.contracts import verify_analysis_bundle
from kumite.provenance import file_sha256
from kumite.runs import RunStore

root = Path.cwd()
catalog = {c.dir_name: c for c in load_catalog(root / "catalog/kaggle100_catalog.csv")}
paths = subprocess.run(
    ["git", "grep", "-l", '"analysis_id"', "--", "competitions/*.json"],
    capture_output=True,
    text=True,
    check=True,
).stdout.splitlines()
with Path(sys.argv[1]).open("x", encoding="utf8") as target:
    for path in paths:
        c = catalog[Path(path).parts[1]]
        n = c.number
        if sys.argv[2:] and str(n) not in sys.argv[2:]:
            continue
        d = root / "competitions" / c.dir_name
        repo = d if n in (76, 78, 79) else root
        external = {
            29: d / "outputs",
            67: root,
            97: d / "outputs",
            100: d / "outputs/exports/outputs/runs/final",
        }.get(n, d)
        if n == 66:
            external = (d / "outputs").resolve().parent
        result = {"path": path, "sha256": file_sha256(Path(path)), "number": n}
        try:
            manifest = verify_analysis_bundle(
                Path(path),
                cv_store=RunStore(d),
                export_store=RunStore(d / "outputs/exports"),
                repo_root=repo,
                external_root=external,
            )
            if manifest.competition_id not in (str(n), f"{n:03}", c.slug, c.dir_name):
                raise ValueError("所属不一致")
            result.update(status="match")
        except (OSError, ValueError, LookupError) as exc:
            result.update(
                status="missing" if isinstance(exc, FileNotFoundError) else "review",
                reason=type(exc).__name__,
            )
            print(path, str(exc)[:270], flush=True)
        print(json.dumps(result), file=target, flush=True)
