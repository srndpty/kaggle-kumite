"""#066 のターゲットの構造と、公式 metric の重み。

公式 Evaluation（https://www.kaggle.com/competitions/rsna-2023-abdominal-trauma-detection/overview/evaluation）
と公式 metric Notebook（https://www.kaggle.com/code/metric/rsna-trauma-metric/notebook、Apache 2.0）に従う。
"""

BINARY_GROUPS = ("bowel", "extravasation")
TRIPLE_GROUPS = ("kidney", "liver", "spleen")
ALL_GROUPS = BINARY_GROUPS + TRIPLE_GROUPS

# 公式の sample weight。healthy は全群 1。
INJURY_WEIGHTS: dict[str, dict[str, float]] = {
    "bowel": {"healthy": 1.0, "injury": 2.0},
    "extravasation": {"healthy": 1.0, "injury": 6.0},
    "kidney": {"healthy": 1.0, "low": 2.0, "high": 4.0},
    "liver": {"healthy": 1.0, "low": 2.0, "high": 4.0},
    "spleen": {"healthy": 1.0, "low": 2.0, "high": 4.0},
}
ANY_INJURY_WEIGHTS: dict[int, float] = {0: 1.0, 1: 6.0}


def levels(group: str) -> tuple[str, ...]:
    """群の水準。2 値群は healthy/injury、3 値群は healthy/low/high。"""
    if group in BINARY_GROUPS:
        return ("healthy", "injury")
    if group in TRIPLE_GROUPS:
        return ("healthy", "low", "high")
    raise ValueError(f"知らない群です: {group}")


def group_columns(group: str) -> tuple[str, ...]:
    return tuple(f"{group}_{level}" for level in levels(group))


def target_columns() -> tuple[str, ...]:
    return tuple(column for group in ALL_GROUPS for column in group_columns(group))


def submission_columns() -> tuple[str, ...]:
    return ("patient_id", *target_columns())


def healthy_columns() -> tuple[str, ...]:
    return tuple(f"{group}_healthy" for group in ALL_GROUPS)
