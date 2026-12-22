"""#032 の実験入口を、合成データと一時ディレクトリで端から端まで通す。

本番と同じ `run_cv` → `run_selection` → `run_export` を使う。原本データと本番の実験ログは使わない。
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import analyze
import experiment
import numpy as np
import pytest
import training
from experiment import Context, build_context, run_cv, run_export, run_selection
from features import FeatureSpec, build_features, row_statistics, series_statistics
from fold_state import FoldState
from invariants import fit_on_rows
from postprocess import check_raw_log
from recovery import RecoveryPins, canonical_recovery
from structure import Structure
from test_comp032 import AHEAD, TARGET_SERIES, WIDTH, make_synthetic

from kumite.provenance import file_sha256
from kumite.runs import RunStore

COMP_DIR = Path(__file__).resolve().parents[1]
ORDER = ["E07", "E05", "E06", "E04", "E02", "E00", "E01", "E03"]


@pytest.fixture(scope="module")
def context() -> Context:
    return synthetic_context()


def synthetic_context() -> Context:
    """合成データの復元値のハッシュを、本番の P2 と同じように先に確定してから渡す。"""
    data = make_synthetic().data
    draft = build_context(data, RecoveryPins("", "", ""))
    states = {
        f"fold{k}/outer_train": fit_on_rows(draft.x, draft.structure, data.y, train)
        for k, (train, _) in enumerate(draft.splits)
    }
    return replace(draft, pins=canonical_recovery(states, draft.splits, data.n_train).pins())


def smoke_dir(root: Path) -> Path:
    comp = root / "032-smoke"
    (comp / "src").mkdir(parents=True)
    shutil.copy(COMP_DIR / "quality-gates.toml", comp)
    for path in (COMP_DIR / "src").glob("*.py"):
        shutil.copy(path, comp / "src")
    for plan_file in ("selection.toml", "selection-p6.toml"):
        plan = (COMP_DIR / plan_file).read_text(encoding="utf-8")
        for old, new in (
            ("learning_rate = 0.02", "learning_rate = 0.3"),
            ("num_boost_round = 3000", "num_boost_round = 8"),
            ("early_stopping_rounds = 100", "early_stopping_rounds = 3"),
            ("num_threads = 24", "num_threads = 2"),
        ):
            assert plan.count(old) == 1
            plan = plan.replace(old, new)
        (comp / plan_file).write_text(plan, encoding="utf-8")
    return comp


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory, context: Context) -> Path:
    """E00〜E07 を学習し終えたコンペのディレクトリ。"""
    comp = smoke_dir(tmp_path_factory.mktemp("comp"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(experiment, "COMPETITION_DIR", comp)
        for name in sorted(ORDER):
            run_cv(name, context=context)
    return comp


@pytest.fixture
def comp(tmp_path: Path, finished: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    copied = tmp_path / finished.name
    shutil.copytree(finished, copied)
    monkeypatch.setattr(experiment, "COMPETITION_DIR", copied)
    return copied


def test_cv_select_export(comp: Path, context: Context) -> None:
    store = RunStore(comp)
    known = ~np.isnan(store.load_array("E04", "oof_recovered.npy"))
    raw, final = store.load_array("E03", "oof.npy"), store.load_array("E04", "oof.npy")
    np.testing.assert_array_equal(final[~known], raw[~known])
    np.testing.assert_allclose(final[known], np.log1p(context.data.y[known]))

    receipt = comp / "outputs" / "selection.json"
    selection, contract = run_selection(receipt, context=context)
    assert list(selection.scores) == ORDER
    assert contract["winner"] == selection.winner
    assert selection.winner in ORDER[:4]
    out = run_export("F00", receipt, context=context)
    meta = json.loads((out / "export_meta.json").read_text(encoding="utf-8"))
    assert meta["replace_recovered"] and meta["raw_max_abs_diff"] <= 1e-9


def test_export_rejects_replaced_model(comp: Path, context: Context) -> None:
    receipt = comp / "outputs" / "selection.json"
    selection, _ = run_selection(receipt, context=context)
    parent = str(RunStore(comp).record(selection.winner).params["parent"])
    path = comp / "outputs" / "runs" / parent / "model_fold0.txt"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="ハッシュ"):
        run_export("F00", receipt, context=context)


@pytest.mark.parametrize("leak", ["state", "features"])
def test_training_with_unchecked_inputs_is_not_published(
    tmp_path: Path, context: Context, monkeypatch: pytest.MonkeyPatch, leak: str
) -> None:
    """検査は通るが、学習のときだけ stop 行の target や別の特徴量を使う実装を止める。"""
    comp = smoke_dir(tmp_path)
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    original = training.build_inputs

    if leak == "state":

        def fit_with_stop_rows(
            x: np.ndarray, s: Structure, y: np.ndarray, rows: np.ndarray
        ) -> FoldState:
            outer = next(train for train, _ in context.splits if np.isin(rows, train).all())
            return replace(fit_on_rows(x, s, y, outer), rows=rows)

        monkeypatch.setattr(training, "fit_on_rows", fit_with_stop_rows)
    else:

        def with_label(x, structure, y, state, spec, others):
            # 学習のときだけ、fit の行の target を特徴量の 1 列目に写す
            made = original(x, structure, y, state, spec, others)
            x_fit = made.x_fit.copy()
            x_fit[:, 0] = made.y_fit
            return replace(made, x_fit=x_fit)

        def leaky_train(*args):
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(training, "build_inputs", with_label)
                return training.train_folds(*args)

        monkeypatch.setattr(experiment, "train_folds", leaky_train)
    with pytest.raises(ValueError, match="検査した時点と違います"):
        run_cv("E02", context=context)
    assert "E02" not in {r.run_id for r in RunStore(comp).records()}


# --- 復元値の照合（状態は正しいまま、保存・選定・後処理に使う配列だけを変える） ---


def broken(values: np.ndarray, kind: str) -> np.ndarray:
    changed = values.copy()
    known = np.flatnonzero(~np.isnan(values))
    if kind == "hide":
        changed[known[0]] = np.nan
    elif kind == "invent":
        changed[np.flatnonzero(np.isnan(values))[0]] = 30.0
    else:  # マスクは同じで値だけ違う
        changed[known[0]] += 1.0
    return changed


@pytest.mark.parametrize("kind", ["hide", "invent", "value"])
@pytest.mark.parametrize("field", ["oof_recovered", "test_recovered"])
def test_changed_recovery_is_not_published(
    tmp_path: Path, context: Context, monkeypatch: pytest.MonkeyPatch, field: str, kind: str
) -> None:
    comp = smoke_dir(tmp_path)
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)

    def train(*args):
        made = training.train_folds(*args)
        return replace(made, **{field: broken(getattr(made, field), kind)})

    monkeypatch.setattr(experiment, "train_folds", train)
    with pytest.raises(ValueError, match="検査した状態から作った値と違います"):
        run_cv("E02", context=context)
    assert not RunStore(comp).records()


@pytest.mark.parametrize("name", ["oof_recovered.npy", "test_recovered.npy"])
def test_recovery_changed_in_every_run_is_rejected(
    comp: Path, context: Context, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """全 run が同じ間違った復元値を持つと、run どうしの比較では気付けない。"""
    run_cv("E03", attempt="r2", context=context)  # 下の後処理が読む親
    original = RunStore.load_array

    def load(self: RunStore, run_id: str, artifact: str) -> np.ndarray:
        values = original(self, run_id, artifact)
        return broken(values, "hide") if artifact == name else values

    monkeypatch.setattr(RunStore, "load_array", load)
    store, message = RunStore(comp), "検査した状態から作った値と違います"
    with pytest.raises(ValueError, match=message):  # 親の復元値を読む後処理
        run_cv("E04", attempt="r2", context=context)
    with pytest.raises(ValueError, match=message):  # 選定
        run_selection(comp / "outputs" / "selection.json", context=context)
    with pytest.raises(ValueError, match=message):  # 分析
        analyze.pairs(store, context, ["E00:E01"])


def test_export_rejects_changed_recovery(
    comp: Path, context: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt = comp / "outputs" / "selection.json"
    run_selection(receipt, context=context)
    n = context.data.n_train

    def fit(x: np.ndarray, s: Structure, y: np.ndarray, rows: np.ndarray) -> FoldState:
        state = fit_on_rows(x, s, y, rows)
        changed = np.concatenate([state.recovered[:n], broken(state.recovered[n:], "value")])
        return replace(state, recovered=changed)

    monkeypatch.setattr(experiment, "fit_on_rows", fit)
    with pytest.raises(ValueError, match="検査した状態から作った値と違います"):
        run_export("F00", receipt, context=context)


def test_recovery_must_match_the_pins(context: Context) -> None:
    wrong = replace(context, pins=replace(context.pins, selection_mask_sha256="0" * 64))
    with pytest.raises(ValueError, match="P2 で確定したもの"):
        _ = wrong.recovery


# --- fold ごとの生予測 ---


def test_fold_predictions_that_cancel_out_are_rejected(
    tmp_path: Path, context: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    """test の予測が +1000 と −1000 の fold があると、平均は 0 で、平均後の検査は通ってしまう。"""
    n_test = len(context.data.test_x)
    levels = [1000.0, -1000.0, 0.0, 0.0, 0.0]
    check_raw_log(np.mean([np.full(n_test, v) for v in levels], axis=0), n_test)
    remaining = iter(levels)

    class Extreme:
        def __init__(self) -> None:
            self.level = next(remaining)

        def predict(self, x: np.ndarray) -> np.ndarray:
            return np.full(len(x), self.level if len(x) == n_test else 0.0)

    monkeypatch.setattr(experiment, "COMPETITION_DIR", smoke_dir(tmp_path))
    monkeypatch.setattr(training, "fit_lightgbm_fixed", lambda *_: Extreme())
    with pytest.raises(ValueError, match="桁あふれ"):
        run_cv("E02", context=context)


# --- 公開後の分析 ---


def test_integrity_replays_published_runs(
    comp: Path, context: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RunStore(comp)
    found = analyze.integrity(store, context, ["E03", "E04"])
    learned, replaced = (dict(cast("dict[str, object]", found[r])) for r in ("E03", "E04"))
    assert "replay_max_abs_diff" in learned and "replay_max_abs_diff" not in replaced
    original = training.predict
    monkeypatch.setattr(analyze, "predict", lambda m, x: original(m, x) + 1e-3)
    with pytest.raises(ValueError, match="再推論"):
        analyze.integrity(store, context, ["E03"])


def test_row_split_rejects_a_different_recovery(
    comp: Path, context: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    def train(*args):
        made = training.train_folds(*args)
        return replace(made, oof_recovered=broken(made.oof_recovered, "hide"))

    monkeypatch.setattr(analyze, "train_folds", train)
    with pytest.raises(ValueError, match="行単位分割"):
        analyze.row_split(RunStore(comp), context, ["E02"])


@dataclass
class LateCase:
    comp: Path
    store: RunStore
    winner: str
    receipt: dict[str, Any]
    official: dict[str, Any]

    def run(self, context: Context) -> dict[str, Any]:
        """記録を書き直してから照合する。提出一覧のハッシュも書き直した内容に合わせる。"""
        path = self.comp / "kaggle_submissions.json"
        path.write_text(json.dumps(self.official), encoding="utf-8")
        self.receipt["official_sha256"] = file_sha256(path)
        (self.comp / "late_submissions.json").write_text(json.dumps(self.receipt), "utf-8")
        return analyze.late(self.store, context, [self.winner])


@pytest.fixture
def late_case(comp: Path, context: Context, monkeypatch: pytest.MonkeyPatch) -> LateCase:
    receipt = comp / "outputs" / "selection.json"
    selection, _ = run_selection(receipt, context=context)
    out = run_export("F00", receipt, context=context)
    monkeypatch.setattr(analyze, "COMPETITION_DIR", comp)
    monkeypatch.setattr(analyze, "EXPORTS", {selection.winner: "F00"})
    monkeypatch.setattr(analyze, "EXPORT_PLAN", "selection.toml")
    monkeypatch.setattr(analyze, "EXPORT_RECEIPT", "outputs/selection.json")
    sent = comp / "outputs" / "late" / "F00-submission.csv"
    sent.parent.mkdir()
    shutil.copy(out / "submission.csv", sent)
    record = {
        "submission_ref": 2,
        "submitted_at_utc": "2100-01-01T00:00:00Z",
        "description": "final",
        "status": "COMPLETE",
        "public_score": 0.5,
        "private_score": 0.6,
        "file_name": sent.name,
        "file_bytes": sent.stat().st_size,
        "file_mtime_utc": datetime.fromtimestamp(int(sent.stat().st_mtime), UTC).isoformat(),
        "file_sha256": file_sha256(sent),
        "local_path": "outputs/late/F00-submission.csv",
        "run": selection.winner,
        "export": "F00",
    }
    p0 = {**record, "submission_ref": 1, "file_name": "sample_submission.csv", "file_bytes": 10}
    (comp / "p0_submission.json").write_text(json.dumps(p0), encoding="utf-8")
    observed = [
        {
            "ref": r["submission_ref"],
            "date": r["submitted_at_utc"],
            "fileName": r["file_name"],
            "totalBytes": r["file_bytes"],
            "description": r["description"],
            "status": r["status"],
            "publicScore": "0.5",
            "privateScore": "0.6",
        }
        for r in (p0, record)
    ]
    return LateCase(
        comp,
        RunStore(comp),
        selection.winner,
        {"submissions": [record]},
        {"submissions": observed},
    )


def test_late_matches_official_records_and_export(late_case: LateCase, context: Context) -> None:
    found = late_case.run(context)[late_case.winner]
    assert found["submission_ref"] == 2
    assert found["export"]["id"] == "F00"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("ref", 3, "提出番号が違います"),
        ("ref", 1, "重複"),
        ("ref", "F00-submission.csv", "整数ではありません"),
        ("status", "PENDING", "採点状態"),
        ("fileName", "other.csv", "file_name"),
        ("totalBytes", 1, "file_bytes"),
        ("date", "2100-01-01T00:00:01Z", "提出日時"),
        ("publicScore", "0.4", "public スコア"),
        ("privateScore", "0.4", "private スコア"),
    ],
)
def test_late_rejects_official_mismatch(
    late_case: LateCase, context: Context, field: str, value: object, message: str
) -> None:
    late_case.official["submissions"][1][field] = value
    with pytest.raises(ValueError, match=message):
        late_case.run(context)


def test_late_rejects_a_csv_that_is_not_the_export(late_case: LateCase, context: Context) -> None:
    """値が同じでも、正式な export の CSV と中身（バイト列）が違えば止める。"""
    row = late_case.receipt["submissions"][0]
    path = late_case.comp / row["local_path"]
    lines = path.read_text(encoding="utf-8").splitlines()
    head, value = lines[1].split(",")
    lines[1] = f"{head},{value}0" if "." in value else f"{head},{value}.0"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    stat = path.stat()
    row["file_sha256"], row["file_bytes"] = file_sha256(path), stat.st_size
    row["file_mtime_utc"] = datetime.fromtimestamp(int(stat.st_mtime), UTC).isoformat()
    late_case.official["submissions"][1]["totalBytes"] = stat.st_size
    with pytest.raises(ValueError, match=r"export の submission\.csv"):
        late_case.run(context)


def test_late_requires_the_export_id(late_case: LateCase, context: Context) -> None:
    del late_case.receipt["submissions"][0]["export"]
    with pytest.raises(ValueError, match="export から提出した run"):
        late_case.run(context)


def test_p6_recipes_end_to_end(
    tmp_path: Path, context: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    comp = smoke_dir(tmp_path)
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    plan = "selection-p6.toml"
    for name in ("P00", "P01", "P02", "P03", "R00", "R01", "R02", "R03"):
        run_cv(name, plan_file=plan, context=context)
    store = RunStore(comp)

    def folds(run_id: str) -> list[dict[str, int]]:
        path = store.artifact_path(run_id, "fold_states.json")
        return json.loads(path.read_text(encoding="utf-8"))["folds"]

    for base, more in zip(folds("P00"), folds("P03"), strict=True):
        assert more["n_fit_rows"] > base["n_fit_rows"]
        assert more["n_features"] == base["n_features"] + 6 * len(context.structure.order)
    receipt = comp / "outputs" / "selection-p6.json"
    selection, _ = run_selection(receipt, plan_file=plan, context=context)
    assert selection.winner.startswith("R")
    run_export("F00", receipt, plan_file=plan, context=context)


def test_augmentation_uses_only_test_rows_of_other_chains(context: Context) -> None:
    y, n = context.data.y, context.data.n_train
    train, valid = context.splits[0]
    state = fit_on_rows(context.x, context.structure, y, train)
    extra = training.augmentation_rows(context.structure, state, y)
    assert len(extra) and extra.min() >= n
    low, high = y[train].min(), y[train].max()
    assert ((state.recovered[extra] >= low) & (state.recovered[extra] <= high)).all()
    chain = context.structure.chain.copy()
    chain[extra[0]] = chain[valid[0]]
    with pytest.raises(ValueError, match="同じ鎖"):
        training.augmentation_rows(replace(context.structure, chain=chain), state, y)


def test_series_statistics_match_a_plain_computation(context: Context) -> None:
    columns = context.structure.order
    made = series_statistics(context.x[:30], columns)
    for i in range(30):
        for g in range(len(columns)):
            v = np.log1p(context.x[i, columns[g]])
            hit = v[v > 0]
            assert made[f"series_count40_{g}"][i] == len(hit)
            if len(hit):
                assert made[f"series_latest_{g}"][i] == hit[0]
                assert made[f"series_max_{g}"][i] == hit.max()
                assert made[f"series_mean40_{g}"][i] == pytest.approx(hit.mean())
            else:
                assert np.isnan(made[f"series_latest_{g}"][i])
            assert made[f"series_count14_{g}"][i] == (v[:14] > 0).sum()


def test_plan_rejects_unknown_key(comp: Path) -> None:
    path = comp / "selection.toml"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("row_stats = true", "row_stat = true", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="項目が違います"):
        experiment.load_plan()


# --- 特徴量 ---


def test_row_statistics_match_a_plain_computation() -> None:
    rng = np.random.default_rng(0)
    x = np.where(rng.random((20, 50)) < 0.3, np.round(rng.random((20, 50)) * 5), 0.0)
    x[3] = 0.0
    stats = row_statistics(x)
    for i, row in enumerate(x):
        v = np.log1p(row[row != 0])
        assert stats["row_nonzero"][i] == len(v)
        assert stats["row_kinds"][i] == len(np.unique(v))
        if len(v) == 0:
            assert np.isnan(stats["row_mean"][i]) and np.isnan(stats["row_q50"][i])
            continue
        for name, value in (
            ("row_mean", v.mean()),
            ("row_std", v.std()),
            ("row_max", v.max()),
            ("row_q25", np.quantile(v, 0.25)),
            ("row_q90", np.quantile(v, 0.9)),
        ):
            assert stats[name][i] == pytest.approx(value)


def test_time_features_read_the_series_from_the_latest_step() -> None:
    synthetic = make_synthetic()
    data = synthetic.data
    ctx = synthetic_context()
    state = fit_on_rows(ctx.x, ctx.structure, data.y, ctx.splits[0][0])
    spec = FeatureSpec(raw_columns=False, row_stats=False, time_features=True)
    x, names = build_features(ctx.x, ctx.structure, state, spec)
    latest = ctx.x[:, synthetic.order[TARGET_SERIES, WIDTH - 1]]  # 正解の並びで最も新しい時刻
    assert AHEAD > 0
    np.testing.assert_allclose(x[:, names.index("time_target_last")], np.log1p(latest))
    assert (x[:, names.index("time_target_distance")] == 0).all()
    # 行をまたがない: 1 行だけで作っても同じ値になる
    one, _ = build_features(ctx.x[5:6], ctx.structure, state, spec)
    np.testing.assert_allclose(one[0], x[5], rtol=1e-12)
