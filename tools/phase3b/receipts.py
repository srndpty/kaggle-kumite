"""配置が異なる標準形式の選定記録を保存集計値で照合。独自形式は識別だけを行う。"""

import json
import sys
from pathlib import Path

from kumite.audit.cli import catalog
from kumite.audit.inventory import Audit, InvalidEvidence, logs
from kumite.audit.selection import check_receipt
from kumite.quality_gates import load_gate_policy
from kumite.runs import RunStore


def main():
    root = Path.cwd()
    with Path(sys.argv[1]).open("x", encoding="utf8") as f:
        for c in catalog(root):
            a = Audit(root, c, "integrity", "", "")
            d = a.directory
            policy = load_gate_policy(RunStore(d))
            a.result["contract"] = policy.version if policy else 0
            logs(a)
            for p in sorted(
                {
                    p
                    for folder in [d, d / "outputs", d / "outputs/selections"]
                    for p in folder.glob("*.json")
                    if ("selection" in p.name or folder.name == "selections")
                    and "plan" not in p.name
                }
            ):
                a.checks.clear()
                row = dict(number=c.number, path=a.relative(p), sha256=a.digest(p), status="custom")
                try:
                    doc = a.json(p)
                    if {"winner", "scores", "plan", "evidence"} <= doc.keys():
                        ok = check_receipt(a, doc, "saved")
                        row.update(
                            status="match" if ok else a.checks[-1]["status"],
                            reason=a.checks[-1]["reason"],
                        )
                        if ok:
                            row.update(winner=doc["winner"], runs=doc["plan"]["candidates"])
                except (InvalidEvidence, json.JSONDecodeError):
                    row["status"] = "invalid"
                print(json.dumps(row, ensure_ascii=False), file=f, flush=True)


if __name__ == "__main__":
    main()
