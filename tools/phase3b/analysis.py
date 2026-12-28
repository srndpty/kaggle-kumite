"""読み取り専用の個別集計を別プロセスで照合する。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rescore import ROOT, RunStore, guard, import_module, load_catalog


def verify(n: int):
    c = next(c for c in load_catalog(ROOT / "catalog/kaggle100_catalog.csv") if c.number == n)
    d = ROOT / "competitions" / c.dir_name
    sys.path.insert(0, str(d / "src"))
    sys.addaudithook(guard)
    if n in (27, 28, 29, 32, 38, 39):
        args = {
            27: "--base E00 --runs E01 E02 E03 E04 E05 --audit p4-bootstrap-r3",
            28: "--errors P04 --audit p7-errors-P04-r2",
            29: "--errors P04 --audit p7-errors-P04",
            32: "errors R00 --audit p7-errors-r2",
            38: "--errors P02 --audit p7-errors-r3",
            39: "--errors P04 --audit p7-errors-r3",
        }
        if import_module("analyze").main(args[n].split()) not in (None, 0):
            raise ValueError("audit")
    elif n == 81:
        t = import_module("analyze")
        t.verify_analysis_bundle(
            d / "analysis/p7.json",
            cv_store=RunStore(d),
            repo_root=ROOT,
            external_root=d,
            recompute=t.compute,
            require_level="analysis_reproduced",
        )
    elif n in (64, 65, 66, 97):
        sys.argv = ["audit", "verify"]
        if n == 66:
            sys.argv += ["--analysis-id", "p7_e06_vs_e08_v2", "--runs", "E06", "E08"]
        import_module("p4_analysis" if n == 66 else "analyze").main()
    elif n == 98:
        import_module("analyze").verify_p7_manifest()
    else:
        raise ValueError("unknown")
    print("ANALYSIS_OK", n, flush=True)


if __name__ == "__main__":
    verify(int(sys.argv[1]))
