"""学習前の監査。実データの分割と全レシピの学習入力を検査し、計画の `audit` に書く（学習はしない）。

既に記録があるときは、作り直した結果と一致するかだけを確かめる。コードか計画を変えたら、
計画の `audit` を別名にして監査し直す（学習の前なら、記録を消して作り直してよい）。
"""

from __future__ import annotations

import argparse
import json

import experiment
import numpy as np
from data import Dataset, load_dataset
from experiment import DEFAULT_PLAN, PlanBundle, audit_subject, load_plan, make_evaluation
from pipeline import check_train_state_validation_independent
from split import check_gallery, verify_folds

from kumite.open_set import EMPTY, single_truth_ap


def build_audit(data: Dataset, bundle: PlanBundle) -> dict[str, object]:
    ev = make_evaluation(data, bundle)
    label, n_ids = data.label, data.n_ids
    truth = label[ev.query_rows]
    # 全行 new_whale と答えたときの CV。設計どおりなら unknown_share に一致する
    dummy = np.full((len(truth), 5), EMPTY)
    dummy[:, 0] = n_ids
    ap = single_truth_ap(truth, dummy)
    sizes = np.concatenate(
        [
            np.bincount(label[f.gallery(label)], minlength=n_ids + 1)[label[f.query]]
            for f in ev.folds
        ]
    )[truth < n_ids]
    return {
        **audit_subject(ev, bundle),
        "all_new_whale_map5": {
            "pooled": round(float(ap.mean()), 5),
            "folds": [round(float(ap[a:b].mean()), 5) for a, b in ev.query_bounds()],
        },
        "folds": [
            {
                "train_new_whale": int((label[f.train] == n_ids).sum()),
                "inner_known": int((label[f.inner] < n_ids).sum()),
                "inner_unknown": int((label[f.inner] == n_ids).sum()),
                "query_known": int((label[f.query] < n_ids).sum()),
                "query_unknown": int((label[f.query] == n_ids).sum()),
                "gallery": check_gallery(label, f.gallery(label), n_ids),
            }
            for f in ev.folds
        ],
        "known_queries_by_gallery_images": {
            "1": int((sizes == 1).sum()),
            "2-4": int(((sizes >= 2) & (sizes <= 4)).sum()),
            "5+": int((sizes >= 5).sum()),
        },
        "query_gray_share": {
            "known": round(float(data.gray[ev.query_rows][truth < n_ids].mean()), 4),
            "unknown": round(float(data.gray[ev.query_rows][truth == n_ids].mean()), 4),
        },
        "split_query_gallery_disjoint": verify_folds(ev.folds, label, ev.group, n_ids, ev.sha),
        "training_inputs": {
            r.name: check_train_state_validation_independent(label, ev.folds, r)
            for r in bundle.recipes.values()
        },
    }


def run_audit(data: Dataset, plan_file: str = DEFAULT_PLAN) -> None:
    bundle = load_plan(experiment.COMPETITION_DIR, plan_file)
    out = experiment.COMPETITION_DIR / bundle.audit_file
    text = json.dumps(build_audit(data, bundle), ensure_ascii=False, indent=1) + "\n"
    if out.exists():
        if out.read_text(encoding="utf-8") != text:
            raise ValueError(f"{out.name} の記録と、作り直した結果が一致しません")
        print(f"記録と一致: {out.name}")
        return
    out.parent.mkdir(exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"WROTE {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="#038 学習前の監査")
    parser.add_argument("--plan", nargs="+", default=[DEFAULT_PLAN])
    data = load_dataset()
    for plan in parser.parse_args().plan:
        run_audit(data, plan)


if __name__ == "__main__":
    main()
