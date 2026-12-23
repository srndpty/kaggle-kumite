"""最終決定・参考提出・Late 照合の検査を、合成データで学習した run と export に通す。"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

import analyze
import audit_p2
import balance
import experiment
import final
import late
import numpy as np
import pytest
from audited_source import audited_files, audited_workspace, changed_files, recover_from_git
from data import Dataset, load_dataset, read_submission
from experiment import SOURCE_FILES, load_plan, make_evaluation, run_cv
from metric import top_classes
from synthetic import write_competition

from kumite.provenance import file_sha256
from kumite.runs import RunStore

COMMON = """
metric = "map@3"
higher_is_better = true
score_basis = "pooled"
tolerance = 0.001
candidates = {candidates}
audit = "analysis/{audit}.json"

[split]
version = "drawing-hash-3rep-s42-v1"
valid_per_class = 4
inner_per_class = 1

[common]
seed = 42
samples_seen = 1280
batch_size = 32
checkpoints = 1
lr = 0.002
weight_decay = 0.01
warmup_share = 0.2
image_size = 32
max_points = 16
"""
RECIPE = """
[recipes.{name}]
description = "{name}"
changed_one_thing = "{name}"
{body}
"""
IMAGE = 'model_kind = "image"\nper_class = 40'
OLD_CODE = "src/models.py"  # P4 の監査と学習の後、P6 の前に変わったことにするファイル
SEQUENCE = 'model_kind = "sequence"\nper_class = 40'


def _plan(audit: str, recipes: dict[str, str]) -> str:
    head = COMMON.format(candidates=json.dumps(list(recipes)), audit=audit)
    return head + "".join(RECIPE.format(name=n, body=b) for n, b in recipes.items())


# --- 規則そのもの（学習なし） ---


@pytest.mark.parametrize(
    ("p4", "p6", "expected"),
    [
        (857_300, {"P00": 856_000, "P03": 856_200, "P04": 857_800}, "E05"),  # レビューの反例 +0.0005
        (857_300, {"P00": 856_000, "P04": 858_300}, "E05"),  # ちょうど +0.001 は「大きく上回る」ではない
        (857_300, {"P00": 856_000, "P04": 858_301}, "P04"),
        (857_300, {"P00": 856_000, "P04": 857_000}, "E05"),
        (857_308, {"P00": 856_662, "P04": 867_817}, "P04"),  # 実測に近い値
    ],
)  # fmt: skip
def test_choose_applies_the_registered_rule(p4: int, p6: dict[str, int], expected: str) -> None:
    rows = 1_000_000
    winner, gains = final.choose(
        ("E05", p4 * final.AP_UNIT), "P04", {k: v * final.AP_UNIT for k, v in p6.items()}, rows
    )
    assert winner == expected
    assert gains["P04"] == Fraction(p6["P04"] - p4, rows)


def test_boundary_would_be_wrong_with_floats() -> None:
    """小数のままだと、ちょうど 0.001 の差が 0.001 を超えてしまう。"""
    assert 0.858 - 0.857 > 0.001
    winner, _ = final.choose(("E05", 857 * 6), "P04", {"P04": 858 * 6}, 1000)
    assert winner == "E05"


# --- 学習した run を使う検査 ---


def new_code() -> bytes:
    return (experiment.CODE_DIR / OLD_CODE).read_bytes()


def old_code() -> bytes:
    return new_code() + b"# P4 version\n"


def recover(name: str, _digest: str) -> bytes:
    """合成データの P4 の版は git にないので、ここから渡す。"""
    assert name == OLD_CODE
    return old_code()


@pytest.fixture(scope="module")
def comp(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("final") / "039-quickdraw-doodle-recognition"
    root.mkdir()
    write_competition(root, per_class=800, test_per_class=10)
    for name in SOURCE_FILES:
        if name != "source_files.json":
            (root / name).parent.mkdir(exist_ok=True)
            shutil.copy2(experiment.CODE_DIR / name, root / name)
    plans = {
        "selection.toml": _plan("audit-p4", {"E00": IMAGE, "E04": SEQUENCE}),
        "selection-p6.toml": _plan(
            "audit-p6",
            {
                "P00": IMAGE + '\nimage_mode = "order"',
                "P02": SEQUENCE.replace("40", "60"),
                "P03": 'model_kind = "blend"\nparents = ["P00", "P02"]',
            },
        ),
    }
    for name, text in plans.items():
        (root / name).write_text(text, encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def data(comp: Path) -> Dataset:
    data = load_dataset(comp, build=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(experiment, "COMPETITION_DIR", comp)
        for stage in (final.FALLBACK, final.MAIN):
            (comp / OLD_CODE).write_bytes(old_code() if stage is final.FALLBACK else new_code())
            audit_p2.run_audit(data, stage.plan_file)
            for name in load_plan(comp, stage.plan_file).candidates:
                run_cv(name, plan_file=stage.plan_file, data=data)
            experiment.run_selection(comp / stage.receipt, plan_file=stage.plan_file)
    return data


@pytest.fixture(autouse=True)
def use_comp(comp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)


def _force(monkeypatch: pytest.MonkeyPatch, *, main_wins: bool) -> None:
    """P6 の候補の点だけを差し替えて、両方の分岐を通す。"""

    def points(_store: RunStore, ev: Any, run_id: str) -> int:
        rows = len(ev.rows) * final.AP_UNIT
        return rows if run_id.startswith("P") == main_wins else rows // 2

    monkeypatch.setattr(final, "exact_points", points)


def test_exact_points_match_the_logged_score(comp: Path, data: Dataset) -> None:
    ev, store = make_evaluation(data, load_plan(comp)), RunStore(comp)
    points = final.exact_points(store, ev, "E00")
    assert points / (6 * len(ev.rows)) == pytest.approx(store.record("E00").oof_score, abs=1e-12)


def test_final_export_follows_the_decision(
    comp: Path, data: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """フォールバックなら P4 の勝者を、そうでなければ P6 の勝者を export し、逆の export は拒否する。"""
    made: dict[bool, tuple[final.Decision, str]] = {}
    for main_wins, export_id in ((True, "F00"), (False, "F01")):
        with monkeypatch.context() as patch:
            _force(patch, main_wins=main_wins)
            out = final.export_final(export_id, data, recover)
            decision = final.decide(data)
        stage = final.MAIN if main_wins else final.FALLBACK
        winner = json.loads((comp / stage.receipt).read_text(encoding="utf-8"))["winner"]
        assert (decision.winner, decision.stage) == (winner, stage)
        assert decision.record["fallback_applied"] is not main_wins
        top = read_submission(out / "submission.csv", data.test_key_id, data.classes)
        saved = RunStore(comp).load_array(winner, "test_prob.npy")
        np.testing.assert_array_equal(top, top_classes(saved))
        made[main_wins] = (decision, export_id)
    for main_wins in (True, False):
        with pytest.raises(ValueError, match="最終モデル"):
            final.verify_final_export(made[main_wins][0], made[not main_wins][1])


def test_fallback_export_uses_the_audited_code(comp: Path, data: Dataset) -> None:
    """P4 の計画は、いまのコードでは export できない。監査した版を復元したときだけ export できる。"""
    stage = final.FALLBACK
    assert changed_files(stage.plan_file) == [OLD_CODE]
    assert changed_files(final.MAIN.plan_file) == []
    with pytest.raises(ValueError, match="監査した source_files"):
        experiment.run_export("STALE", comp / stage.receipt, plan_file=stage.plan_file)
    before = {p: p.read_bytes() for p in (comp / "analysis").glob("audit-*.json")}
    out = final.export_with_audited_source("OLD", stage.plan_file, stage.receipt, recover)
    record = json.loads((out / "export_evidence.json").read_text(encoding="utf-8"))
    sealed = json.loads(record["source"])["files"]
    assert sealed[OLD_CODE] == hashlib.sha256(old_code()).hexdigest()
    assert (comp / OLD_CODE).read_bytes() == new_code()  # 作業中のコードには触れない
    assert before == {p: p.read_bytes() for p in before}


def test_audited_workspace_keeps_the_linked_directories(comp: Path, data: Dataset) -> None:
    """一時ディレクトリの後始末で、つないだ先のデータと成果物を消さない（途中で失敗しても）。"""
    names = [sorted(p.name for p in (comp / d).iterdir()) for d in ("data", "outputs")]
    with (
        pytest.raises(RuntimeError, match="途中"),
        audited_workspace(final.FALLBACK.plan_file, recover) as work,
    ):
        assert (work / "data" / "sample_submission.csv").is_file()
        assert (work / OLD_CODE).read_bytes() == old_code()
        raise RuntimeError("途中で失敗")
    assert not work.parent.exists()
    assert names == [sorted(p.name for p in (comp / d).iterdir()) for d in ("data", "outputs")]


def test_audited_workspace_rejects_other_code(comp: Path, data: Dataset) -> None:
    with (
        pytest.raises(ValueError, match="監査記録と一致しません"),
        audited_workspace(final.FALLBACK.plan_file, lambda *_: new_code()),
    ):
        raise AssertionError("違うコードで作業場所ができました")


def test_changed_files_are_recovered_from_the_git_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """本番の P4・P6 の監査の後で変えたファイルは、監査した版を履歴から取り出せること。"""
    monkeypatch.setattr(experiment, "COMPETITION_DIR", experiment.CODE_DIR)
    for stage in (final.FALLBACK, final.MAIN):
        audited = audited_files(stage.plan_file)
        for name in changed_files(stage.plan_file):
            digest = audited[name]
            assert hashlib.sha256(recover_from_git(name, digest)).hexdigest() == digest
    assert {"src/models.py", "src/render.py"} <= set(changed_files(final.FALLBACK.plan_file))
    with pytest.raises(ValueError, match="履歴にありません"):
        recover_from_git("src/models.py", "0" * 64)


@pytest.mark.parametrize("stage", [final.FALLBACK, final.MAIN], ids=["p4", "p6"])
def test_decide_rejects_a_rewritten_receipt(comp: Path, data: Dataset, stage: final.Stage) -> None:
    path = comp / stage.receipt
    original = path.read_bytes()
    doc = json.loads(original)
    doc["winner"] = next(r for r in doc["scores"] if r != doc["winner"])
    try:
        path.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ValueError, match="選定記録"):
            final.decide(data)
    finally:
        path.write_bytes(original)


def test_decide_rejects_plans_with_different_conditions(comp: Path) -> None:
    base = load_plan(comp)
    text = (comp / "selection-p6.toml").read_text(encoding="utf-8")
    path = comp / "other.toml"
    for old, new in (("lr = 0.002", "lr = 0.003"), ("tolerance = 0.001", "tolerance = 0.002")):
        path.write_text(text.replace(old, new), encoding="utf-8")
        with pytest.raises(ValueError, match="計画"):
            final._same_conditions(base, load_plan(comp, "other.toml"))  # pyright: ignore[reportPrivateUsage]
    path.unlink()


# --- 参考提出 ---


@pytest.fixture(scope="module")
def exported(comp: Path, data: Dataset) -> str:
    """P6 の勝者から作った export（規則は P6 側に倒す）。"""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(experiment, "COMPETITION_DIR", comp)
        _force(patch, main_wins=True)
        final.export_final("G00", data, recover)
    return "G00"


@pytest.fixture(autouse=True)
def fixed_coefficients(monkeypatch: pytest.MonkeyPatch) -> None:
    """合成 test は均等なので、探索では候補が変わらない。中身の違いを試すため、係数を固定する。"""
    monkeypatch.setattr(
        balance, "class_coefficients", lambda prob: np.array([1e-3, *[1.0] * (prob.shape[1] - 1)])
    )


def test_reference_is_written_once_and_reproduced(comp: Path, data: Dataset, exported: str) -> None:
    path = comp / "outputs" / "late" / "once.csv"
    balance.write_reference(exported, path, data)
    before = path.read_bytes()
    found = balance.reference_record(exported, path, data)
    assert found["output"] == {
        "path": "outputs/late/once.csv",
        "bytes": len(before),
        "sha256": file_sha256(path),
    }
    with pytest.raises(FileExistsError, match="上書き"):
        balance.write_reference(exported, path, data)
    assert path.read_bytes() == before
    path.write_bytes(_swap_first_two(before))
    with pytest.raises(ValueError, match="作り直した参考提出"):
        balance.reference_record(exported, path, data)


def _swap_first_two(raw: bytes) -> bytes:
    """1 行目の 1 位と 2 位を入れ替える（バイト数は同じ）。"""
    lines = raw.decode().split("\n")
    key, words = lines[1].split(",")
    a, b, c = words.split(" ")
    lines[1] = f"{key},{b} {a} {c}"
    return "\n".join(lines).encode()


@pytest.mark.parametrize("name", ["submission.csv", "new.csv"])
def test_reference_refuses_official_artifact_directories(
    comp: Path, data: Dataset, exported: str, name: str
) -> None:
    exports = RunStore(comp / analyze.EXPORT_DIR)
    official = exports.artifact_path(exported, "submission.csv")
    before = official.read_bytes()
    listing = sorted(p.name for p in official.parent.iterdir())
    for path in (
        official.parent / name,
        comp / "outputs" / "late" / ".." / "exports" / "outputs" / "runs" / exported / name,
        RunStore(comp).artifact_path("P00", "states.json").parent / name,
    ):
        with pytest.raises(ValueError, match="直下だけ"):
            balance.write_reference(exported, path, data)
    assert official.read_bytes() == before
    assert sorted(p.name for p in official.parent.iterdir()) == listing


def test_reference_refuses_other_data_and_damaged_export(
    comp: Path, data: Dataset, exported: str
) -> None:
    with pytest.raises(ValueError, match="いまのデータ"):
        balance.build_reference(exported, replace(data, data_hash="0" * 64))
    path = RunStore(comp / analyze.EXPORT_DIR).artifact_path(exported, "submission.csv")
    original = path.read_bytes()
    try:
        path.write_bytes(_swap_first_two(original))
        with pytest.raises(ValueError):
            balance.build_reference(exported, data)
    finally:
        path.write_bytes(original)


# --- 分析の入力 ---


def test_balance_analysis_requires_the_logged_score(
    comp: Path, data: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    ev, store = make_evaluation(data, load_plan(comp)), RunStore(comp)
    record = store.record("E00")
    changed = replace(record, oof_score=record.oof_score + 0.01)
    monkeypatch.setattr(RunStore, "record", lambda *_: changed)
    with pytest.raises(ValueError, match="記録と一致しません"):
        balance.compute(store, ev, ["E00"])


@pytest.mark.parametrize("target", ["selection.toml", "experiment.py", "late_submissions.py"])
def test_analysis_audit_detects_changed_config_and_code(
    comp: Path, data: Dataset, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    ev, store = make_evaluation(data, load_plan(comp)), RunStore(comp)
    analysis_id = f"pairs-{target.split('.')[0]}"

    def run(audit: bool) -> None:
        analyze.write_or_audit(
            analysis_id,
            ev,
            store,
            ["E00"],
            {},
            lambda: {"value": 1},
            audit=audit,
            shared_code=late.SHARED_CODE,
        )

    run(False)
    run(True)
    saved = json.loads((comp / "analysis" / f"{analysis_id}.json").read_text(encoding="utf-8"))
    assert f"{analyze.CODE_ROOT}/experiment.py" in saved["code_files"]
    assert "src/kumite/late_submissions.py" in saved["code_files"]
    if target.endswith(".py"):  # 結果は同じで、コードだけが変わった場合
        original_hash = analyze.file_sha256
        monkeypatch.setattr(
            analyze,
            "file_sha256",
            lambda p: "0" * 64 if Path(p).name == target else original_hash(p),
        )
        with pytest.raises(ValueError):
            run(True)
        return
    path = comp / target
    original = path.read_bytes()
    try:
        path.write_bytes(original + b"# changed\n")
        with pytest.raises(ValueError):
            run(True)
    finally:
        path.write_bytes(original)


# --- Late の照合 ---


class LateCase:
    def __init__(self, comp: Path, data: Dataset, exported: str) -> None:
        self.comp, self.data = comp, data
        folder = comp / "outputs" / "late"
        folder.mkdir(parents=True, exist_ok=True)
        baseline, reference = folder / "E00-3avg.csv", folder / "balanced.csv"
        if not baseline.exists():
            experiment.write_cv_submission("E00", baseline)
        if not reference.exists():
            balance.write_reference(exported, reference, data)
        official = RunStore(comp / analyze.EXPORT_DIR).artifact_path(exported, "submission.csv")
        evidence = official.parent / "export_evidence.json"
        decision, found = final.compute(data, exported)
        self._save("t-final", found)
        self._save("t-reference", balance.reference_record(exported, reference, data))
        common = {"run": decision.winner, "export": exported}
        self.p0 = self._row(1, comp / "data" / "sample_submission.csv")
        self.rows: list[dict[str, Any]] = [
            self._row(2, baseline) | {"role": "baseline", "run": "E00"},
            self._row(3, official)
            | common
            | {
                "role": "final",
                "decision": "t-final",
                "export_evidence_sha256": file_sha256(evidence),
            },
            self._row(4, reference) | common | {"role": "reference", "record": "t-reference"},
        ]
        self.official = [self._official(r) for r in (self.p0, *self.rows)]

    def _save(self, name: str, results: dict[str, object]) -> None:
        path = self.comp / "analysis" / f"{name}.json"
        path.write_text(json.dumps({"results": results}), encoding="utf-8")

    def _row(self, ref: int, path: Path) -> dict[str, Any]:
        made = datetime.fromtimestamp(int(path.stat().st_mtime), UTC)
        return {
            "submission_ref": ref,
            "file_name": path.name,
            "file_bytes": path.stat().st_size,
            "file_sha256": file_sha256(path),
            "file_mtime_utc": made.isoformat(),
            "local_path": path.relative_to(self.comp).as_posix(),
            "description": f"d{ref}",
            "status": "COMPLETE",
            "submitted_at_utc": "2100-01-01T00:00:00Z",
            "public_score": ref / 10,
            "private_score": ref / 20,
        }

    @staticmethod
    def _official(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "ref": row["submission_ref"],
            "fileName": row["file_name"],
            "totalBytes": row["file_bytes"],
            "description": row["description"],
            "status": "COMPLETE",
            "date": row["submitted_at_utc"],
            "publicScore": str(row["public_score"]),
            "privateScore": str(row["private_score"]),
        }

    def run(self) -> dict[str, Any]:
        def save(name: str, doc: object) -> None:
            (self.comp / name).write_text(json.dumps(doc), encoding="utf-8")

        save(late.P0, self.p0)
        save(late.OFFICIAL, {"submissions": self.official})
        digest = file_sha256(self.comp / late.OFFICIAL)
        save(late.RECEIPT, {"official_sha256": digest, "submissions": self.rows})
        return late.check_late(self.data)


@pytest.fixture
def case(
    comp: Path, data: Dataset, exported: str, monkeypatch: pytest.MonkeyPatch
) -> LateCase:  # fmt: skip
    _force(monkeypatch, main_wins=True)
    return LateCase(comp, data, exported)


def test_late_accepts_consistent_records(case: LateCase) -> None:
    found = case.run()
    assert found["final"]["private_score"] == 3 / 20
    assert found["reference"]["selected"] is False
    assert found["final"]["file_sha256"] != found["reference"]["file_sha256"]


FILE_KEYS = ("file_name", "file_bytes", "file_sha256", "file_mtime_utc", "local_path")
SCORE_KEYS = ("submission_ref", "description", "public_score", "private_score")


def _swap(case: LateCase, keys: tuple[str, ...]) -> None:
    a, b = case.rows[1], case.rows[2]
    for key in keys:
        a[key], b[key] = b[key], a[key]


def _swap_files_everywhere(case: LateCase) -> None:
    """正式と参考の CSV を、提出一覧まで含めて矛盾なく入れ替える。中身の作り直しでしか見つからない。"""
    _swap(case, FILE_KEYS)
    case.official = [case._official(r) for r in (case.p0, *case.rows)]  # pyright: ignore[reportPrivateUsage]


def _official_copy_as_reference(case: LateCase) -> None:
    """正式な CSV の複製を、許された場所に置いて参考提出として記録する。"""
    path = case.comp / "outputs" / "late" / "copy.csv"
    shutil.copy2(case.comp / case.rows[1]["local_path"], path)
    case.rows[2] |= {k: v for k, v in case._row(4, path).items() if k in FILE_KEYS}  # pyright: ignore[reportPrivateUsage]
    case.official[3] = case._official(case.rows[2])  # pyright: ignore[reportPrivateUsage]


def _swap_scores(case: LateCase) -> None:
    _swap(case, SCORE_KEYS)


def _swap_only_scores(case: LateCase) -> None:
    _swap(case, ("public_score", "private_score"))


def _swap_roles(case: LateCase) -> None:
    _swap(case, ("role",))


def _drop_p0(case: LateCase) -> None:
    case.official = case.official[1:]


def _other_model(case: LateCase) -> None:
    case.rows[1]["run"] = "E00"


def _baseline_from_other_run(case: LateCase) -> None:
    path = case.comp / "outputs" / "late" / "E04-3avg.csv"
    if not path.exists():
        experiment.write_cv_submission("E04", path)
    case.rows[0] |= {k: v for k, v in case._row(2, path).items() if k in FILE_KEYS}  # pyright: ignore[reportPrivateUsage]
    case.official[1] = case._official(case.rows[0])  # pyright: ignore[reportPrivateUsage]


def _stale_decision(case: LateCase) -> None:
    path = case.comp / "analysis" / "t-final.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["results"]["decision"]["fallback_applied"] = True
    path.write_text(json.dumps(doc), encoding="utf-8")


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_swap_files_everywhere, "直下だけ"),
        (_official_copy_as_reference, "作り直した参考提出"),
        (_swap_scores, "一致しません"),
        (_swap_only_scores, "スコア"),
        (_swap_roles, "役割"),
        (_drop_p0, "提出番号"),
        (_other_model, "元の run"),
        (_baseline_from_other_run, "E00 の確率"),
        (_stale_decision, "t-final"),
    ],
)
def test_late_rejects_mismatched_records(
    case: LateCase, damage: Callable[[LateCase], None], message: str
) -> None:
    damage(case)
    with pytest.raises(ValueError, match=message):
        case.run()


def test_final_check_alone_rejects_the_reference_csv(case: LateCase) -> None:
    """参考提出の検査に頼らず、正式提出の検査だけでも参考 CSV を拒否する。"""
    _swap(case, FILE_KEYS)
    row = case.rows[1]
    with pytest.raises(ValueError, match="正式な成果物の場所"):
        late.check_final(row, case.comp / row["local_path"], case.data)
