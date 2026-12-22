"""Late Submission の照合（verify_p7）と、分析スクリプトのコードの記録のテスト（合成データ）。"""

from __future__ import annotations

import ast
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import analyze
import audit_inputs
import eda
import experiment
import pytest
import verify_p7
from data import EXPECTED_SHA256, SubmissionKey, write_submission
from experiment import Dataset
from test_experiment028 import plan_text, run_all, smoke

from kumite.provenance import file_sha256
from kumite.runs import RunStore

__all__ = ["smoke"]  # fixture

SRC = Path(__file__).resolve().parent
Docs = dict[str, Any]


def local_imports(path: Path) -> set[str]:
    """path から import でたどれる src/ のモジュールのファイル名（path 自身を含む）。"""
    seen: set[str] = set()
    todo = [path.name]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        for node in ast.walk(ast.parse((SRC / name).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                found = [node.module]
            else:
                continue
            todo += [f"{m}.py" for m in found if (SRC / f"{m}.py").exists()]
    return seen


@pytest.mark.parametrize("module", [analyze, audit_inputs, verify_p7])
def test_analysis_code_files_cover_all_local_imports(module: Any) -> None:
    recorded = {Path(f).name for f in module.CODE_FILES if f.endswith(".py")}
    assert recorded == local_imports(Path(module.__file__))


# --- EDA の記録 ---


def test_eda_record_is_never_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """本番の入口で、新しい ID だけに書け、照合は読み取り専用で、違いがあれば止まる。"""
    (tmp_path / "analysis").mkdir()
    monkeypatch.setattr(eda, "SRC_DIR", tmp_path / "src")
    result = {"code_files": {"eda.py": "a"}, "pages": 3}
    monkeypatch.setattr(eda, "compute", lambda: dict(result))
    assert eda.main(["--write", "p1"]) == 0
    path = tmp_path / "analysis" / "p1.json"
    before = path.read_bytes()
    assert eda.main(["--audit", "p1"]) == 0

    for key, value in (("code_files", {"eda.py": "b"}), ("pages", 4)):
        monkeypatch.setattr(eda, "compute", lambda k=key, v=value: {**result, k: v})
        with pytest.raises(ValueError, match=key):
            eda.main(["--audit", "p1"])
        with pytest.raises(FileExistsError):
            eda.main(["--write", "p1"])
        with pytest.raises(FileExistsError):
            eda.write_record(path, eda.compute())
    with pytest.raises(FileNotFoundError):
        eda.main(["--audit", "missing"])
    assert path.read_bytes() == before


# --- Late Submission ---


@pytest.fixture
def late(smoke: tuple[Path, Dataset]) -> tuple[Path, SubmissionKey]:
    """合成の run・選定・export・提出 CSV と、それに合う提出記録・提出一覧を作る。"""
    comp, data = smoke
    (comp / "blend.toml").write_text(plan_text("E07"), encoding="utf-8")
    run_all(data, "blend.toml")
    selection = comp / verify_p7.SELECTION
    experiment.run_selection(selection, plan_file="blend.toml", dataset=data)
    out = experiment.run_export("F00", selection, plan_file="blend.toml", dataset=data)
    p3 = comp / "outputs" / "late" / "E00.csv"
    p3.parent.mkdir(parents=True)
    write_submission(p3, data.key, RunStore(comp).load_array("E00", "test_pred.npy"))

    def entry(phase: str, ref: int, path: Path, **extra: object) -> Docs:
        mtime = datetime(2026, 12, 21, 5, 0, ref, tzinfo=UTC)
        os.utime(path, (mtime.timestamp(), mtime.timestamp()))
        return {
            "phase": phase,
            "ref": ref,
            "local_path": path.relative_to(comp).as_posix(),
            "file_sha256": file_sha256(path),
            "file_bytes": path.stat().st_size,
            "file_mtime_local": mtime.isoformat(),
            "submitted_at_utc": "2026-12-21 06:00:00",
            "public": "40.1",
            "private": "40.2",
            **extra,
        }

    sample = "sample_submission_2.csv"
    p0: Docs = {
        "phase": "P0",
        "ref": 1,
        "file_sha256": EXPECTED_SHA256[sample],
        "file_bytes": 10,
        "public": "197.0",
        "private": "197.0",
    }
    subs = [
        p0,
        entry("P3", 2, p3, run="E00"),
        entry(
            "P7",
            3,
            out / "submission.csv",
            export="F00",
            winner="E07",
            model_runs=["E04", "E06"],
            selection_receipt=verify_p7.SELECTION,
        ),
    ]
    rows = [
        {
            "ref": s["ref"],
            "fileName": sample if s["phase"] == "P0" else Path(s["local_path"]).name,
            "date": "2026-12-21 06:00:00",
            "status": "SubmissionStatus.COMPLETE",
            "totalBytes": s["file_bytes"],
            "publicScore": s["public"],
            "privateScore": s["private"],
        }
        for s in subs
    ]
    first = {
        "submission_ref": 1,
        "submitted_at_utc": "2026-12-21T06:00:00Z",
        "file_name": sample,
        "file_sha256": EXPECTED_SHA256[sample],
    }
    write_docs(comp, {"subs": subs, "rows": rows, "p0": first})
    return comp, data.key


def write_docs(comp: Path, docs: Docs) -> None:
    observation = comp / "outputs" / "late" / "kaggle_observation.json"
    observation.write_text(json.dumps(docs["rows"]), encoding="utf-8")
    receipt = {
        "observation": {
            "path": observation.relative_to(comp).as_posix(),
            "sha256": file_sha256(observation),
        },
        "submissions": docs["subs"],
    }
    (comp / "late_submissions.json").write_text(json.dumps(receipt), encoding="utf-8")
    (comp / "p0_submission.json").write_text(json.dumps(docs["p0"]), encoding="utf-8")


def read_docs(comp: Path) -> Docs:
    return {
        "subs": verify_p7.read_json(comp / "late_submissions.json")["submissions"],
        "rows": verify_p7.read_json(comp / "outputs" / "late" / "kaggle_observation.json"),
        "p0": verify_p7.read_json(comp / "p0_submission.json"),
    }


def compute(comp: Path, key: SubmissionKey) -> dict[str, object]:
    return verify_p7.compute(comp, RunStore(comp), RunStore(comp / "outputs" / "exports"), key)


Edit = Callable[[Docs], object]
CASES: dict[str, tuple[Edit, str]] = {
    "記録が空": (lambda d: d["subs"].clear(), "1 件ずつ"),
    "P3 の欠落": (lambda d: d["subs"].pop(1), "1 件ずつ"),
    "P7 の欠落": (lambda d: d["subs"].pop(2), "1 件ずつ"),
    "P7 の重複": (lambda d: d["subs"].append(d["subs"][2]), "1 件ずつ"),
    "番号の重複": (lambda d: d["subs"][1].update(ref=3), "重複"),
    "一覧の番号の重複": (lambda d: d["rows"].append(d["rows"][0]), "重複"),
    "一覧に無い提出": (lambda d: d["rows"].pop(1), "提出番号が一致しません"),
    "記録に無い提出": (lambda d: d["rows"].append({**d["rows"][0], "ref": 9}), "提出番号が"),
    "ファイル名": (lambda d: d["rows"][2].update(fileName="other.csv"), "ファイル名"),
    "P0 のファイル名": (lambda d: d["rows"][0].update(fileName="other.csv"), "ファイル名"),
    "バイト数": (lambda d: d["rows"][2].update(totalBytes=1), "バイト数"),
    "提出日時": (lambda d: d["rows"][1].update(date="2026-12-21 07:00:00"), "提出日時"),
    "未採点": (lambda d: d["rows"][2].update(status="SubmissionStatus.PENDING"), "採点状態"),
    "スコア": (lambda d: d["rows"][2].update(privateScore="1.0"), "private スコア"),
    "提出より後の更新": (
        lambda d: d["subs"][2].update(file_mtime_local="2026-12-21T15:00:01+09:00"),
        "提出日時より後",
    ),
    "更新日時の記録違い": (
        lambda d: d["subs"][2].update(file_mtime_local="2026-12-21T13:00:00+09:00"),
        "更新日時が一致",
    ),
    "P3 の run": (lambda d: d["subs"][1].update(run="E03"), "run"),
    "P7 の export": (lambda d: d["subs"][2].update(export="F01"), "export"),
    "P7 の勝者": (lambda d: d["subs"][2].update(winner="E04"), "勝者"),
    "P7 のモデル": (lambda d: d["subs"][2].update(model_runs=["E04"]), "モデルの run"),
    "ローカルのハッシュ": (lambda d: d["subs"][1].update(file_sha256="0" * 64), "ハッシュ"),
}


def test_late_receipt_checks_official_metadata_and_artifacts(
    late: tuple[Path, SubmissionKey],
) -> None:
    """正常対照が通り、記録・提出一覧のどの 1 か所を壊しても止まる。"""
    comp, key = late
    results = compute(comp, key)
    assert set(results) == {"P0", "P3", "P7", "export"}
    clean = json.dumps(read_docs(comp))
    for name, (edit, message) in CASES.items():
        docs = json.loads(clean)
        edit(docs)
        write_docs(comp, docs)
        with pytest.raises(ValueError, match=message):
            compute(comp, key)
            pytest.fail(f"{name}: 通過しました")
    write_docs(comp, json.loads(clean))
    # 選定記録が export に保存したものと違う（勝者は同じでも止まる）
    selection = comp / verify_p7.SELECTION
    selection.write_bytes(selection.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="選定記録と export"):
        compute(comp, key)
