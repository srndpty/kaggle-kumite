"""4E。既存 E09 から独立した追加実験。実データ学習は設計承認後のみ。"""

import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from audit_inputs import E09, PLAN, fingerprint, identity, inner, inspect, matrices, require
from dataset import OUTPUT_DIR
from features import CATEGORICAL
from models import lightgbm
from pipeline import STORE, Data, Experiment, load_data, rmspe

from kumite.crossfit import CrossFitResult, Split, mean_rounds
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.gbdt import fit_lightgbm_fixed
from kumite.provenance import array_sha256, file_sha256, peak_memory_mb
from kumite.runs import RunStore

Info = dict[str, Any]


def fit(
    data: Data, s: Split, exp: Experiment, rounds: int | None = None
) -> tuple[np.ndarray, Info]:
    tr, va = s
    x, v = matrices(data, s, exp)
    y = np.log1p(data.train.Sales.iloc[tr].to_numpy(dtype=float))
    info = identity(data, s)
    info.update(x_train=fingerprint(x), x_valid=fingerprint(v), y_train=array_sha256(y))
    if rounds is None:
        labels = np.log1p(data.train.Sales.iloc[va].to_numpy(dtype=float))
        out = lightgbm(x, y, v, labels, v.iloc[:0], exp.params)
        info.update(out.info, y_stop=array_sha256(labels))
        raw = out.valid
    else:
        params = dict(
            exp.params, objective="regression", early_stopping=None, num_boost_round=rounds
        )
        model = fit_lightgbm_fixed(x, y, params, CATEGORICAL)
        actual = model.current_iteration()
        require(actual == rounds, f"固定反復数の不一致 予定{rounds} 実測{actual}")
        raw = np.asarray(model.predict(v))
        info.update(
            rounds=rounds,
            trees=actual,
            model=hashlib.sha256(model.model_to_string().encode()).hexdigest(),
        )
    require(raw.shape == (len(va),) and np.isfinite(raw).all(), "生予測")
    pred = np.expm1(raw)
    require(np.isfinite(pred).all(), "逆変換")
    pred = np.maximum(pred, 0)
    info["pred"] = array_sha256(pred)
    return pred, info


def past_only(data: Data, outer: Split, exp: Experiment) -> tuple[np.ndarray, Info]:
    history = [fit(data, s, exp)[1] for s in inner(data, outer)]
    pred, info = fit(data, outer, exp, mean_rounds(history))
    return pred, dict(info, inner=history)


def perturb(data: Data, valid: np.ndarray) -> Data:
    train = data.train.copy()
    train.loc[valid, "Sales"] = train.Sales.iloc[valid].to_numpy() * 2
    return replace(data, train=train)


def check_same(original: Info, changed: Info) -> None:
    require(original == changed, "Bのラベル独立性")


def compare(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> Info:
    base, value = rmspe(y, a), rmspe(y, b)
    diff = np.abs(b - a)
    return dict(
        rmspe=value,
        delta=value - base,
        absolute=abs(value - base),
        relative=(value - base) / base if base else None,
        pred_mae=float(diff.mean()),
        pred_max=float(diff.max()),
    )


def within_limit(stats: Info) -> bool:
    return stats["absolute"] <= 1e-10 and stats["pred_max"] <= 1e-6


def reproduce(
    y: np.ndarray, reference: np.ndarray, pred: np.ndarray, rounds: int, expected: int
) -> None:
    require(
        rounds == expected
        and abs(rmspe(y, pred) - rmspe(y, reference)) <= 1e-10
        and np.max(np.abs(pred - reference)) <= 1e-6,
        "AがE09と不一致",
    )


def run(
    data: Data,
    store: RunStore,
    attempt: str,
    plan: Info,
    reference: np.ndarray,
    exp: Experiment = E09,
) -> None:
    plan_hash = file_sha256(PLAN)
    y = data.y
    splits = data.splits("time")
    idx = np.flatnonzero(np.isfinite(reference))
    require(np.array_equal(idx, np.sort(np.concatenate([v for _, v in splits]))), "評価行")
    evaluation = Evaluation(
        "019", "rmspe", False, rmspe, plan["data"], "ts3-48d-teststores-v1", plan["split"], 42
    )
    names = {c: f"P4E-{c}-{attempt}" for c in "ABC"}
    for name in names.values():
        store.ensure_new(name)
    baseline = np.full_like(y, np.nan)
    a_info: list[Info] = []
    past = np.full_like(y, np.nan)
    perturbed = np.full_like(y, np.nan)
    for c, name in names.items():
        with store.reserve(name) as reservation:
            deps: dict[str, str] = {}
            if c != "A":
                for parent in "AB" if c == "C" else "A":
                    for f, h in store.record(names[parent]).artifacts.items():
                        require(file_sha256(store.runs_dir / names[parent] / f) == h, "依存物")
                        deps[f"{names[parent]}/{f}"] = h
            start = time.perf_counter()
            oof = np.full_like(y, np.nan)
            infos: list[Info] = []
            for k, s in enumerate(splits):
                _, v = s
                t = time.perf_counter()
                if c == "A":
                    pred, info = fit(data, s, exp)
                    reproduce(
                        y[v],
                        reference[v],
                        pred,
                        info["best_iteration"],
                        plan["folds"][k]["best_iteration"],
                    )
                    alt, trace = fit(perturb(data, v), s, exp)
                    require(trace["y_stop"] != info["y_stop"], "A摂動不成立")
                    require(
                        all(
                            trace[key] == info[key]
                            for key in info
                            if key not in ("best_iteration", "pred", "y_stop")
                        ),
                        "A摂動時の条件差",
                    )
                    perturbed[v] = alt
                    info.update(
                        perturbed=trace,
                        perturbed_mae=float(np.mean(np.abs(alt - pred))),
                        perturbed_max=float(np.max(np.abs(alt - pred))),
                    )
                elif c == "B":
                    pred, info = past_only(data, s, exp)
                    alt, trace = past_only(perturb(data, v), s, exp)
                    check_same(info, trace)
                    require(np.array_equal(pred, alt), "摂動予測")
                    info["perturbed"] = trace
                else:
                    pred, info = fit(data, s, exp, a_info[k]["best_iteration"])
                for item in [info, *info.get("inner", [])]:
                    expected = plan["windows"][item["start"]]
                    require(
                        all(item[key] == val for key, val in expected.items()), "窓・入力不一致"
                    )
                if c != "A":
                    info["vs_A"] = compare(y[v], baseline[v], pred)
                if c == "C":
                    info["B_minus_C"] = compare(y[v], pred, past[v])
                    info["path_match"] = (
                        within_limit(info["vs_A"]) and info["trees"] == a_info[k]["best_iteration"]
                    )
                oof[v] = pred
                info.update(seconds=time.perf_counter() - t, process_peak_mb=peak_memory_mb())
                infos.append(info)
            if c == "A":
                require(abs(rmspe(y[idx], oof[idx]) - plan["scores"][-1]) <= 1e-10, "A全体")
                baseline, a_info = oof, infos
            summary = compare(y[idx], baseline[idx], oof[idx])
            if c == "B":
                past = oof
            if c == "C":
                summary["B_minus_C"] = compare(y[idx], oof[idx], past[idx])
                summary["path_match"] = within_limit(summary) and all(
                    i["path_match"] for i in infos
                )
            require(file_sha256(PLAN) == plan_hash, "計画変更")
            trial = Trial(
                "外側停止の影響",
                {"A": "E09再現", "B": "内側2窓", "C": "Aの反復数固定"}[c],
                exp.model,
                "base+gaps7-censored-filled|target=log1p|audit-only",
                dict(exp.params, condition=c, attempt=attempt, plan=plan_hash),
                deps,
            )

            def write(path: Path, stats: Info = summary, condition: str = c) -> None:
                if condition == "A":
                    np.save(path / "perturbed.npy", perturbed)
                (path / "comparison.json").write_text(
                    json.dumps(stats, allow_nan=False), encoding="utf8"
                )

            publish_cv_run(
                store,
                reservation,
                evaluation,
                trial,
                y,
                splits,
                CrossFitResult(oof, np.empty(0), infos),
                time.perf_counter() - start,
                write,
                save_query=False,
            )
            require(
                np.array_equal(store.load_array(name, "oof.npy"), oof, equal_nan=True), "保存予測"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--approved", action="store_true", required=True)
    args = parser.parse_args()
    data = load_data()
    plan = json.loads(PLAN.read_bytes())
    require(inspect(data) == plan, "事前固定条件")
    run(
        data,
        RunStore(OUTPUT_DIR / "phase4e"),
        args.attempt,
        plan,
        STORE.load_array("E09", "oof.npy"),
    )


if __name__ == "__main__":
    main()
