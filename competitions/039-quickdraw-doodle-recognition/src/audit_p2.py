"""学習前の監査。実データの分割と、全レシピの入力について不変条件を確かめる（学習はしない）。

結果は計画の `audit` が指すファイルに書く。既にあるときは、作り直した結果と一致するかだけを確かめる。
記録には監査したコード・計画・設定のハッシュが入り、学習と export は一致するときだけ動く
（`experiment.read_audit`）。コードや計画を変えたら、計画の `audit` を別名にして監査し直す。
"""

from __future__ import annotations

import argparse
import json

import experiment
import numpy as np
from data import Dataset, load_dataset
from experiment import (
    DEFAULT_PLAN,
    PlanBundle,
    audit_subject,
    check_samples,
    load_plan,
    make_evaluation,
)
from pipeline import (
    check_input_label_independent,
    check_render_row_local,
    check_train_state_validation_independent,
)
from split import verify_drawing_groups_disjoint


def build_audit(data: Dataset, bundle: PlanBundle) -> dict[str, object]:
    ev = make_evaluation(data, bundle)
    n_classes = len(data.classes)
    recipes = [r for r in bundle.recipes.values() if not r.parents]
    sample, test_rows = check_samples(ev)

    splits: list[dict[str, object]] = []
    for k, r in enumerate(ev.repeats):
        pool = np.bincount(data.label[r.pool], minlength=n_classes)
        good = np.bincount(data.label[r.pool[data.recognized[r.pool]]], minlength=n_classes)
        splits.append(
            {
                "repeat": k,
                "pool_rows": len(r.pool),
                "pool_min_per_class": {data.classes[int(pool.argmin())]: int(pool.min())},
                "pool_recognized_min_per_class": {
                    data.classes[int(good.argmin())]: int(good.min())
                },
                "inner_rows": len(r.inner),
                "valid_rows": len(r.valid),
                "valid_recognized_share": round(float(data.recognized[r.valid].mean()), 5),
            }
        )
    lengths = np.diff(data.train.offsets)[ev.rows]
    return {
        **audit_subject(ev, bundle),
        "splits": splits,
        "valid_share_truncated_by_max_points": round(
            float((lengths > bundle.common.max_points).mean()), 5
        ),
        "split_drawing_group_disjoint": verify_drawing_groups_disjoint(
            ev.repeats, data.digest, data.test_digest
        ),
        "recipes": {
            r.name: {
                "input_label_independence": check_input_label_independent(
                    data, sample, r, bundle.common
                ),
                "render_row_locality": {
                    "train": check_render_row_local(data.train, sample, r, bundle.common),
                    "test": check_render_row_local(data.test, test_rows, r, bundle.common),
                },
                "train_state_validation_independence": check_train_state_validation_independent(
                    data, ev.repeats, r
                ),
            }
            for r in recipes
        },
    }


def run_audit(data: Dataset, plan_file: str = DEFAULT_PLAN) -> None:
    bundle = load_plan(experiment.COMPETITION_DIR, plan_file)
    out = experiment.COMPETITION_DIR / bundle.audit_file
    text = json.dumps(build_audit(data, bundle), ensure_ascii=False, indent=1) + "\n"
    if out.exists():
        if out.read_text(encoding="utf-8") != text:
            raise ValueError(f"{out.name} の記録と、作り直した結果が一致しません")
        print("記録と一致")
        return
    out.parent.mkdir(exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"WROTE {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="#039 学習前の監査")
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    run_audit(load_dataset(), parser.parse_args().plan)


if __name__ == "__main__":
    main()
