"""P2 の検査を原本データで実行し、要約を analysis/<ID>.json に書く（既存のファイルは上書きしない）。

uv run python competitions/028-web-traffic-time-series-forecasting/src/audit_p2.py p2-audit-r2

検査は `experiment.record_invariants` と同じ関数を使う。未来独立性は、統計量の Baseline（E00）と、
前年同期の特徴まで含む GBDT の学習入力（E04。学習はしない）の両方で確かめる。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from data import EXPECTED_SHA256
from experiment import (
    COMPETITION_DIR,
    SOURCE_FILES,
    check_key_mapping,
    check_zero_convention,
    load_dataset,
    load_plan,
    observer,
)
from metric import pooled_smape
from split import (
    build_inner,
    build_origins,
    check_future_independence,
    forecast_test_origin,
    target_view,
    verify_inner,
    verify_origins,
)

from kumite.provenance import file_sha256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audit_id")
    path = Path(COMPETITION_DIR) / "analysis" / f"{parser.parse_args().audit_id}.json"
    if path.exists():
        raise FileExistsError(f"既存の監査記録は上書きしません: {path}")
    data = load_dataset()
    series = data.series
    origins = build_origins()
    bundle = load_plan(COMPETITION_DIR)
    per_origin = {}
    for o in origins:
        target = target_view(series, o)
        observed = target[~np.isnan(target)]
        per_origin[o.name] = {
            "valid_cells": len(observed),
            "nan_share": round(float(np.isnan(target).mean()), 4),
            "zero_share_observed": round(float((observed == 0).mean()), 4),
            # 指標の疎通確認（全 0 予測）。モデルの評価ではない
            "smape_all_zero_pred": round(pooled_smape(target, np.zeros_like(target)), 4),
        }
    out: dict[str, object] = {
        "data_hash": data.data_hash,
        "input_files": {
            n: EXPECTED_SHA256[n] for n in ("train_2.csv", "key_2.csv", "sample_submission_2.csv")
        },
        "code_files": {
            n: file_sha256(COMPETITION_DIR / n)
            for n in (*SOURCE_FILES, "selection.toml", "src/audit_p2.py")
        },
        "split_time_order_with_gap": verify_origins(origins, series.days[-1]),
        "inner_target_separation": {
            o.name: verify_inner(build_inner(o.input_last), o.input_last)
            for o in (*origins, forecast_test_origin())
        },
        "feature_future_independence": {
            name: [
                check_future_independence(
                    series, o, observer([bundle.recipes[name]], bundle.common)
                )
                for o in origins
            ]
            for name in ("E00", "E04")
        },
        "metric_zero_convention": check_zero_convention(),
        "submission_key_mapping": check_key_mapping(data),
        "per_origin": per_origin,
    }
    path.write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"written: {path}")


if __name__ == "__main__":
    main()
