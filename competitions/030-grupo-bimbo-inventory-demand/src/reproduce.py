"""P6 独立対照。E00 に営業所×商品別の平均 log1p 需要だけを加える。"""

import argparse
from dataclasses import replace
from typing import Any

import polars as pl
from design import TARGET, WEEK
from experiment import run
from protocol import PLAN

NAME = "agency_product_mean_log"
KEY = ["Agencia_ID", "Producto_ID"]


def local_mean(x: pl.DataFrame, history: pl.DataFrame, origin: int) -> pl.DataFrame:
    if not (history[WEEK] <= origin).all() or history.is_empty():
        raise ValueError("集約に未来週が混入または履歴なし")
    stats = history.group_by(KEY).agg(pl.col(TARGET).cast(pl.Float64).log1p().mean().alias(NAME))
    return x.join(stats, on=KEY, how="left", maintain_order="left", validate="m:1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True, choices=["E04"])
    parser.add_argument("--attempt", default="")
    args = parser.parse_args()
    cfg: dict[str, Any] = dict(PLAN.configuration or {})
    cfg.update(features={"E04": [NAME]}, stage="P6", reference="E00", eligible=False)
    run(
        args.recipe,
        args.attempt,
        plan=replace(PLAN, candidates=("E04",), configuration=cfg),
        extra=local_mean,
        files=("src/reproduce.py",),
    )
