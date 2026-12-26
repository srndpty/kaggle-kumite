"""#066 の P1 EDA。ローカルに置いた公式ラベル・メタデータだけを集計して JSON に書く。

実行（リポジトリの根で）:
`uv run python competitions/066-rsna-2023-abdominal-trauma-detection/src/eda.py`
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from data import (
    ANALYSIS_DIR,
    load_demographics,
    load_image_level_labels,
    load_labels,
    load_sample_submission,
    load_series_meta,
)
from metric import any_injury_labels, trauma_score
from sources import verify_sources
from targets import ALL_GROUPS, INJURY_WEIGHTS, group_columns, levels


def _label_summary(labels: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {"n_patients": len(labels)}
    counts: dict[str, dict[str, int]] = {}
    for group in ALL_GROUPS:
        columns = group_columns(group)
        values = labels[list(columns)].to_numpy(dtype=np.int64)
        counts[group] = {level: int(values[:, i].sum()) for i, level in enumerate(levels(group))}
        if not np.array_equal(values.sum(axis=1), np.ones(len(values), dtype=np.int64)):
            raise ValueError(f"群の中でちょうど 1 つが 1 になっていません: {group}")
    summary["counts"] = counts
    summary["rates"] = {
        group: {level: n / len(labels) for level, n in group_counts.items()}
        for group, group_counts in counts.items()
    }
    # 公式 metric は any_injury を「各群の 1 - p(healthy) の最大値」として導く。
    # 配布の any_injury 列がそれと一致するかを確かめる。
    derived = any_injury_labels(labels).astype(np.int64)
    given = labels["any_injury"].to_numpy(dtype=np.int64)
    summary["any_injury"] = {
        "n_positive": int(given.sum()),
        "rate": float(given.mean()),
        "derived_matches_column": bool(np.array_equal(derived, given)),
        "n_mismatch": int((derived != given).sum()),
    }
    injured_groups = (1 - labels[[f"{g}_healthy" for g in ALL_GROUPS]].to_numpy(np.int64)).sum(
        axis=1
    )
    summary["injured_group_count"] = {
        str(k): int(v) for k, v in sorted(pd.Series(injured_groups).value_counts().items())
    }
    return summary


def _series_summary(series: pd.DataFrame, labels: pd.DataFrame) -> dict[str, Any]:
    per_patient = series.groupby("patient_id").size()
    aortic = series["aortic_hu"]
    return {
        "n_series": len(series),
        "n_patients": int(series["patient_id"].nunique()),
        "series_per_patient": {
            str(k): int(v) for k, v in sorted(per_patient.value_counts().items())
        },
        "patients_with_multiple_series": int((per_patient > 1).sum()),
        "incomplete_organ_rate": float(series["incomplete_organ"].mean()),
        "patients_with_incomplete_organ": int(
            series.loc[series["incomplete_organ"] == 1, "patient_id"].nunique()
        ),
        "aortic_hu": {
            "min": float(aortic.min()),
            "p10": float(aortic.quantile(0.10)),
            "median": float(aortic.median()),
            "p90": float(aortic.quantile(0.90)),
            "max": float(aortic.max()),
            "n_missing": int(aortic.isna().sum()),
        },
        "patients_in_labels_without_series": len(
            set(labels["patient_id"]) - set(series["patient_id"])
        ),
        "patients_in_series_without_labels": len(
            set(series["patient_id"]) - set(labels["patient_id"])
        ),
    }


def _image_level_summary(image_labels: pd.DataFrame, labels: pd.DataFrame) -> dict[str, Any]:
    by_name = image_labels["injury_name"].value_counts()
    out: dict[str, Any] = {
        "n_rows": len(image_labels),
        "n_patients": int(image_labels["patient_id"].nunique()),
        "n_series": int(image_labels["series_id"].nunique()),
        "by_injury_name": {str(k): int(v) for k, v in by_name.items()},
        "instance_number": {
            "min": int(image_labels["instance_number"].min()),
            "median": float(image_labels["instance_number"].median()),
            "max": int(image_labels["instance_number"].max()),
        },
    }
    # 画像レベルのラベルが付く患者が、患者レベルの該当ラベルと整合するか。
    for name, column in (
        ("Bowel", "bowel_injury"),
        ("Active_Extravasation", "extravasation_injury"),
    ):
        patients = set(image_labels.loc[image_labels["injury_name"] == name, "patient_id"])
        positive = set(labels.loc[labels[column] == 1, "patient_id"])
        out[f"{name}_patients"] = {
            "n_with_image_labels": len(patients),
            "n_patient_level_positive": len(positive),
            "image_labels_not_patient_positive": len(patients - positive),
            "patient_positive_without_image_labels": len(positive - patients),
        }
    return out


def _demographics_summary(demographics: pd.DataFrame) -> dict[str, Any]:
    """`Age` は数値ではない。`90+`（上限打ち切り）と `Unknown` が混ざる。"""
    age = demographics["Age"].astype("string")
    numeric = pd.to_numeric(age, errors="coerce")
    non_numeric = age[numeric.isna()]
    return {
        "n_patients": len(demographics),
        "age": {
            "non_numeric_values": {str(k): int(v) for k, v in non_numeric.value_counts().items()},
            "n_numeric": int(numeric.notna().sum()),
            "min": float(numeric.min()),
            "p10": float(numeric.quantile(0.10)),
            "median": float(numeric.median()),
            "p90": float(numeric.quantile(0.90)),
            "max": float(numeric.max()),
        },
        "sex": {str(k): int(v) for k, v in demographics["Sex"].value_counts().items()},
    }


def _uniform_baseline(labels: pd.DataFrame) -> dict[str, Any]:
    """公式 sample_submission と同じ一様予測を、train のラベルでローカル採点する。

    2 値群は 0.5、3 値群は 1/3。群ごとの loss は ln 2 と ln 3 に等しくなり、陽性率に依らない。
    any_injury だけが陽性率で決まるので、Late Submission の実測から
    隠しテストの加重陽性率を読み取る手がかりになる。
    """
    submission = pd.DataFrame({"patient_id": labels["patient_id"]})
    for group in ALL_GROUPS:
        columns = group_columns(group)
        for column in columns:
            submission[column] = 1.0 / len(columns)
    scored = trauma_score(labels, submission)
    return {
        "description": "2 値群 0.5 / 3 値群 1/3（公式 sample_submission と同じ）",
        **scored.as_dict(),
        "ln2": float(np.log(2.0)),
        "ln3": float(np.log(3.0)),
    }


def _prior_baseline(labels: pd.DataFrame) -> dict[str, Any]:
    """全患者に train の出現割合を出すだけの予測（較正の下限として記録する）。"""
    submission = pd.DataFrame({"patient_id": labels["patient_id"]})
    for group in ALL_GROUPS:
        for column in group_columns(group):
            submission[column] = float(labels[column].mean())
    scored = trauma_score(labels, submission)
    return {"description": "train の出現割合（事後確率）", **scored.as_dict()}


def _weighted_prior_baseline(labels: pd.DataFrame) -> dict[str, Any]:
    """sample-weighted log loss に対する、群内で最適な定数予測。

    クラス k の出現割合を p_k、評価重みを w_k とすると、群内の加重 log loss を最小化する
    定数予測は q_k = w_k p_k / Σ_j w_j p_j になる。重みの大きいクラスへ確率を寄せる分、
    素の出現割合より良くなる。画像を一切使わない下限として記録する。
    """
    submission = pd.DataFrame({"patient_id": labels["patient_id"]})
    weighted: dict[str, dict[str, float]] = {}
    for group in ALL_GROUPS:
        columns = group_columns(group)
        rates = np.array([float(labels[column].mean()) for column in columns])
        weights = np.array([INJURY_WEIGHTS[group][level] for level in levels(group)], dtype=float)
        optimal = weights * rates
        optimal = optimal / optimal.sum()
        weighted[group] = dict(zip(levels(group), optimal.tolist(), strict=True))
        for column, value in zip(columns, optimal, strict=True):
            submission[column] = float(value)
    scored = trauma_score(labels, submission)
    return {
        "description": "加重出現割合 q_k = w_k p_k / Σ w_j p_j（群内の加重 log loss の最適定数）",
        **scored.as_dict(),
        "predictions": weighted,
    }


def main() -> None:
    # 原本が記録と一致していることを確かめてから集計する（P1 の入口での照合）。
    verify_sources()
    labels = load_labels()
    series = load_series_meta()
    image_labels = load_image_level_labels()
    demographics = load_demographics()
    sample = load_sample_submission()

    summary: dict[str, Any] = {
        "labels": _label_summary(labels),
        "series_meta": _series_summary(series, labels),
        "image_level_labels": _image_level_summary(image_labels, labels),
        "demographics": _demographics_summary(demographics),
        "sample_submission": {
            "n_rows_public": len(sample),
            "columns": list(sample.columns),
        },
        "local_baselines": {
            "uniform": _uniform_baseline(labels),
            "train_prior": _prior_baseline(labels),
            "weighted_prior": _weighted_prior_baseline(labels),
        },
    }

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    path = Path(ANALYSIS_DIR) / "p1-eda.json"
    path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
