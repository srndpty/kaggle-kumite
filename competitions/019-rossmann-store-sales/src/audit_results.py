"""4E r1 の読取専用検算。全3条件が揃った場合だけ集計を出力する。"""

import json
from pathlib import Path
from typing import Any

import numpy as np
from audit_inputs import E09, PLAN, inspect, require
from dataset import OUTPUT_DIR
from pipeline import STORE, Data, Experiment, load_data

from kumite.provenance import array_sha256, file_sha256
from kumite.runs import RunStore

Info = dict[str, Any]


def score(y: np.ndarray, p: np.ndarray) -> float:
    require(p.shape == y.shape and np.isfinite(p).all() and (p >= 0).all(), "予測")
    return float(np.sqrt(np.mean(np.square((p - y) / y))))


def difference(y: np.ndarray, p: np.ndarray, q: np.ndarray) -> Info:
    left, right = score(y, p), score(y, q)
    d = np.abs(p - q)
    return dict(
        rmspe=left,
        delta=left - right,
        absolute=abs(left - right),
        relative=(left - right) / right if right else None,
        pred_mae=float(d.mean()),
        pred_max=float(d.max()),
    )


def result() -> Info:
    data = load_data()
    plan = json.loads(PLAN.read_bytes())
    require(inspect(data) == plan, "入力")
    return verify(
        store=RunStore(OUTPUT_DIR / "phase4e"),
        data=data,
        plan=plan,
        original=STORE.load_array("E09", "oof.npy"),
    )


def verify(
    store: RunStore, data: Data, plan: Info, original: np.ndarray, exp: Experiment = E09
) -> Info:
    ids = {c: f"P4E-{c}-r1" for c in "ABC"}

    idx = np.flatnonzero(np.isfinite(original))
    y = data.y
    rows = [v for _, v in data.splits("time")]
    oof = {}
    evidence = {}
    traces = {}
    comparisons = {}
    deps = {}
    code = set()
    for c, name in ids.items():
        r = store.record(name)
        code.add(r.code_version)
        require(
            r.competition_id == "019"
            and r.metric == "rmspe"
            and not r.greater_is_better
            and r.seed == 42
            and r.model == E09.model
            and r.data_version == "base+gaps7-censored-filled|target=log1p|audit-only"
            and r.split_version == "ts3-48d-teststores-v1"
            and r.split_hash == plan["split"]
            and r.data_hash == plan["data"]
            and r.inputs == deps
            and r.params == dict(exp.params, condition=c, attempt="r1", plan=file_sha256(PLAN)),
            "実行条件・依存",
        )
        path = store.runs_dir / name
        expected = {"comparison.json", "oof.npy", "fold_info.json"}
        if c == "A":
            expected.add("perturbed.npy")
        require(set(r.artifacts) == expected, "成果物集合")
        for f, h in r.artifacts.items():
            require(file_sha256(path / f) == h, f)
            deps[f"{name}/{f}"] = h
        oof[c] = store.load_array(name, "oof.npy")
        require(
            oof[c].shape == original.shape and np.array_equal(np.isnan(oof[c]), np.isnan(original)),
            "対象行",
        )
        traces[c] = json.loads((path / "fold_info.json").read_bytes())
        comparisons[c] = json.loads((path / "comparison.json").read_bytes())
        require(
            len(traces[c]) == 3
            and [score(y[v], oof[c][v]) for v in rows] == r.fold_scores
            and score(y[idx], oof[c][idx]) == r.oof_score,
            "再採点",
        )
        evidence[c] = dict(
            run_id=name,
            seconds=r.runtime_sec,
            peak_mib=r.peak_memory_mb,
            artifacts=r.artifacts,
            inputs=r.inputs,
            fold_scores=r.fold_scores,
            pooled=r.oof_score,
        )
    require(len(code) == 1, "コード混在")
    alt = store.load_array(ids["A"], "perturbed.npy")
    require(
        np.array_equal(np.isnan(alt), np.isnan(original)) and np.isfinite(alt[idx]).all(), "摂動行"
    )
    report = []
    for k, v in enumerate([*rows, idx]):
        a, b, c = (oof[key][v] for key in "ABC")
        target = y[v]
        ab = difference(target, b, a)
        ca = difference(target, c, a)
        bc = difference(target, b, c)
        old = difference(target, a, original[v])
        require(old["absolute"] <= 1e-10 and old["pred_max"] <= 1e-6, "旧A")
        match = ca["absolute"] <= 1e-10 and ca["pred_max"] <= 1e-6
        shift = np.abs(alt[v] - a)
        row: Info = dict(
            n=len(v),
            A_E09=old,
            B_A=ab,
            C_A=ca,
            B_C=bc,
            A_shift_mae=float(shift.mean()),
            A_shift_max=float(shift.max()),
            path_match=match,
        )
        if k < 3:
            aa, bb, cc = (traces[key][k] for key in "ABC")
            start = plan["groups"][k][-1]
            require(aa["y_train"] == array_sha256(np.log1p(y[: aa["train"]])), "外側学習ラベル")
            for x in (aa, bb, cc, aa["perturbed"]):
                require(
                    all(x[key] == value for key, value in plan["windows"][start].items())
                    and x["y_train"] == aa["y_train"],
                    "外側特徴",
                )
            for x, p in [(aa, a), (bb, b), (cc, c), (aa["perturbed"], alt[v])]:
                require(x["pred"] == array_sha256(p), "窓別予測")
            require(
                aa["y_stop"] == array_sha256(np.log1p(target))
                and aa["perturbed"]["y_stop"] == array_sha256(np.log1p(target * 2))
                and row["A_shift_max"] == aa["perturbed_max"]
                and row["A_shift_mae"] == aa["perturbed_mae"],
                "A摂動",
            )
            require(
                bb["perturbed"]
                == {
                    key: val
                    for key, val in bb.items()
                    if key not in ("perturbed", "vs_A", "seconds", "process_peak_mb")
                },
                "B摂動",
            )
            for inner, date in zip(bb["inner"], plan["groups"][k][:2], strict=True):
                require(
                    all(inner[key] == value for key, value in plan["windows"][date].items()),
                    "内側特徴",
                )
                ix = np.flatnonzero(
                    data.train.Date.between(date, inner["end"])
                    & data.train.Store.isin(data.test.Store)
                )
                require(
                    array_sha256(ix) == inner["va"]
                    and inner["y_train"] == array_sha256(np.log1p(y[: inner["train"]]))
                    and inner["y_stop"] == array_sha256(np.log1p(y[ix])),
                    "内側ラベル",
                )
            best = [z["best_iteration"] for z in bb["inner"]]
            require(
                bb["rounds"] == bb["trees"] == round(sum(best) / 2)
                and aa["best_iteration"]
                == cc["trees"]
                == cc["rounds"]
                == plan["folds"][k]["best_iteration"],
                "反復数",
            )
            require(
                ab == bb["vs_A"]
                and ca == cc["vs_A"]
                and bc == cc["B_minus_C"]
                and cc["path_match"] == match,
                "窓別差",
            )
            row.update(
                inner=best,
                start=start,
                end=aa["end"],
                fixed_model=bb["model"],
                peak_mib=[x["process_peak_mb"] for x in (aa, bb, cc)],
                A_rounds=aa["best_iteration"],
                A_shift_rounds=aa["perturbed"]["best_iteration"],
                B_rounds=bb["trees"],
                C_rounds=cc["trees"],
                seconds=[x["seconds"] for x in (aa, bb, cc)],
                B_invariant=True,
            )
        else:
            row["path_match"] = match and all(x["path_match"] for x in report)
            require(
                comparisons
                == dict(
                    A=difference(target, a, a),
                    B=ab,
                    C=dict(ca, B_minus_C=bc, path_match=row["path_match"]),
                ),
                "全体差",
            )
        report.append(row)
    return dict(
        phase="4E",
        competition="019-rossmann-store-sales",
        reference="E09",
        attempt="r1",
        complete=True,
        code=code.pop(),
        input_manifest=file_sha256(PLAN),
        log=file_sha256(store.log_path),
        source="competitions/019-rossmann-store-sales/outputs/phase4e",
        analysis=file_sha256(Path(__file__)),
        conditions="A 外側停止、B 過去2窓平均、C Aの反復数固定。Salesを窓単位で2倍。",
        limits="対象外259店舗の予定を含む。Sales>0固定。過去の選定判断の独立性は未確認。",
        runs=evidence,
        windows=report,
        trace_order=["F0", "F1", "F2", "pooled"],
        scope="追加診断・選定外",
        input_file="src/audit_inputs.json",
        parameters=E09.params,
        split="ts3-48d-teststores-v1",
        score="pooled RMSPE",
    )


if __name__ == "__main__":
    print(json.dumps(result(), ensure_ascii=False, allow_nan=False, indent=2))
