"""採点された test 行のうち、復元できない行の割合を Late の 2 件から逆算する（事後の推定）。

`python scored_rows.py --write <ID>` / `--audit <ID>`。入力は `analysis/` の
p7-late-r2.json と p6-selection-r2.json。

P00（置換なし）と R00（置換あり）は同じ生予測で、復元できた行だけが違う。復元値が正しいなら
    R00² = s b²,  P00² = (1 - s) a² + s b²    （s: 復元できない行の割合、a・b: 復元できる・できない行の RMSLE）
である。a と b の比だけは分からないので CV の値を借り、比を 0.8〜1.2 に動かした結果も残す。
"""

from __future__ import annotations

import json
from typing import Any

from report_io import ANALYSIS_DIR, run_report

from kumite.provenance import file_sha256

INPUTS = ("p7-late-r2.json", "p6-selection-r2.json")
RATIOS = (0.8, 0.9, 1.0, 1.1, 1.2)


def unrecovered_share(raw: float, replaced: float, ratio: float) -> float:
    """ratio は b / a。"""
    q = (replaced / raw) ** 2
    return q / (ratio**2 * (1 - q) + q)


def compute() -> dict[str, Any]:
    late = json.loads((ANALYSIS_DIR / INPUTS[0]).read_text(encoding="utf-8"))["results"]
    raw_cv = late["P00"]["cv"]
    selection = json.loads((ANALYSIS_DIR / INPUTS[1]).read_text(encoding="utf-8"))
    recovered = selection["results"]["evaluation"]["P00"]["recovered_rows"]
    ratio = raw_cv["unrecovered_rows"] / recovered
    share = {
        name: unrecovered_share(late["P00"][name], late["R00"][name], ratio)
        for name in ("public", "private")
    }
    return {
        "inputs": {name: file_sha256(ANALYSIS_DIR / name) for name in INPUTS},
        "cv_ratio_unrecovered_to_recovered": ratio,
        "cv_check": unrecovered_share(raw_cv["pooled"], late["R00"]["cv"]["pooled"], ratio),
        "unrecovered_share": share,
        "unrecovered_share_by_ratio": {
            str(r): {n: unrecovered_share(late["P00"][n], late["R00"][n], r) for n in share}
            for r in RATIOS
        },
        "unrecovered_rmsle": {n: late["R00"][n] / s**0.5 for n, s in share.items()},
    }


if __name__ == "__main__":
    run_report(compute)
