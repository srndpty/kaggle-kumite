"""Late Submission の記録と、Kaggle の提出一覧・手元の成果物（CV run・export・提出 CSV）の対応を確かめる。

Kaggle の API は提出ファイルのハッシュを返さない。提出一覧で照合できるのは、ファイル名・バイト数・提出日時・
採点状態・スコアまでで、「提出した中身が手元の CSV と同じ」ことは、これらの一致とローカルの更新日時からの推定になる。

    uv run python competitions/028-web-traffic-time-series-forecasting/src/verify_p7.py \
        --write p7-late-receipt-r2    # 保存した集計の照合は --audit
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from data import (
    COMPETITION_DIR,
    EXPECTED_SHA256,
    SubmissionKey,
    load_test_key,
    load_train,
    read_submission,
)

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.runs import RunStore

PHASES = ("P0", "P3", "P7")
P3_RUN = "E00"
EXPORT_RUN = "F00"
SELECTION = "outputs/selection-p6.json"
CODE_FILES = tuple(
    f"competitions/028-web-traffic-time-series-forecasting/src/{name}"
    for name in ("data.py", "verify_p7.py")
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_utc(text: str) -> datetime:
    """時差の表記がない時刻は UTC とみなす（提出一覧の date は UTC）。"""
    t = datetime.fromisoformat(text)
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


def expect(label: str, what: str, actual: object, recorded: object) -> None:
    if actual != recorded:
        raise ValueError(f"{label}: {what}が一致しません（{actual!r} と {recorded!r}）")


def match_official(
    submissions: Sequence[Mapping[str, Any]],
    p0: Mapping[str, Any],
    observed: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    """提出の記録と Kaggle の提出一覧を 1 対 1 に照合し、段階ごとの記録を返す。"""
    if sorted(s["phase"] for s in submissions) != sorted(PHASES):
        raise ValueError(f"提出の記録は {PHASES} が 1 件ずつ必要です")
    rows = {row["ref"]: row for row in observed}
    refs = {s["ref"] for s in submissions}
    if len(refs) != len(submissions) or len(rows) != len(observed):
        raise ValueError("提出番号が重複しています")
    if refs != set(rows):
        raise ValueError(f"記録と提出一覧の提出番号が一致しません: {sorted(refs ^ set(rows))}")
    for sub in submissions:
        phase, row = sub["phase"], rows[sub["ref"]]
        if phase == "P0":
            expect(phase, "提出番号", p0["submission_ref"], sub["ref"])
            expect(phase, "記録どうしのハッシュ", p0["file_sha256"], sub["file_sha256"])
            expect(
                phase,
                "公式サンプルのハッシュ",
                EXPECTED_SHA256[p0["file_name"]],
                sub["file_sha256"],
            )
            name, submitted = p0["file_name"], p0["submitted_at_utc"]
        else:
            name, submitted = Path(sub["local_path"]).name, sub["submitted_at_utc"]
            if parse_utc(sub["file_mtime_local"]) > parse_utc(row["date"]):
                raise ValueError(f"{phase}: ファイルの更新日時が提出日時より後です")
        expect(phase, "採点状態", row["status"], "SubmissionStatus.COMPLETE")
        expect(phase, "ファイル名", row["fileName"], name)
        expect(phase, "バイト数", row["totalBytes"], sub["file_bytes"])
        expect(phase, "提出日時", parse_utc(row["date"]), parse_utc(submitted))
        for side in ("public", "private"):
            float(sub[side])  # 空のスコアどうしの一致を通さない
            expect(phase, f"{side} スコア", row[f"{side}Score"], sub[side])
    return {s["phase"]: s for s in submissions}


def match_file(
    comp_dir: Path,
    sub: Mapping[str, Any],
    path: Path,
    store: RunStore,
    run: str,
    key: SubmissionKey,
) -> dict[str, object]:
    """手元の提出 CSV が記録と同じファイルで、値が run の test 予測と完全に一致すること。"""
    phase = sub["phase"]
    expect(phase, "提出ファイルの場所", (comp_dir / sub["local_path"]).resolve(), path.resolve())
    digest, stat = file_sha256(path), path.stat()
    expect(phase, "手元のファイルのハッシュ", digest, sub["file_sha256"])
    expect(phase, "手元のファイルのバイト数", stat.st_size, sub["file_bytes"])
    expect(
        phase,
        "手元のファイルの更新日時",
        datetime.fromtimestamp(int(stat.st_mtime), UTC),
        parse_utc(sub["file_mtime_local"]),
    )
    pred = store.load_array(run, "test_pred.npy").astype(np.float64)
    if not np.array_equal(read_submission(path, key), pred):
        raise ValueError(f"{phase}: 提出の値が {run} の test_pred.npy と違います")
    return {
        "ref": sub["ref"],
        "run": run,
        "file_sha256": digest,
        "test_pred_sha256": store.record(run).artifacts["test_pred.npy"],
        "max_abs_vs_test_pred": 0.0,
        "official_metadata_matched": True,
    }


def compute(
    comp_dir: Path, store: RunStore, exports: RunStore, key: SubmissionKey
) -> dict[str, object]:
    """記録・提出一覧・選定記録・export・CV run の対応をすべて確かめる。欠けや重複も失敗にする。"""
    receipt = read_json(comp_dir / "late_submissions.json")
    observation = comp_dir / receipt["observation"]["path"]
    if file_sha256(observation) != receipt["observation"]["sha256"]:
        raise ValueError("Kaggle の提出一覧のハッシュが記録と一致しません")
    subs = match_official(
        receipt["submissions"], read_json(comp_dir / "p0_submission.json"), read_json(observation)
    )

    p3, p7 = subs["P3"], subs["P7"]
    expect("P3", "run ", p3["run"], P3_RUN)
    meta = read_json(exports.artifact_path(EXPORT_RUN, "export_meta.json"))
    export_artifacts = dict(exports.record(EXPORT_RUN).artifacts)
    selection_path = comp_dir / SELECTION
    winner = read_json(selection_path)["winner"]
    expect("P7", "export ", p7["export"], EXPORT_RUN)
    expect("P7", "選定記録の場所", p7["selection_receipt"], SELECTION)
    expect(
        "P7",
        "選定記録と export に保存した選定記録",
        file_sha256(selection_path),
        file_sha256(exports.artifact_path(EXPORT_RUN, "selection.json")),
    )
    expect("P7", "勝者（記録と選定）", p7["winner"], winner)
    expect("P7", "勝者（export と選定）", meta["winner"], winner)
    model_runs = store.record(winner).params["parents"] or [winner]
    expect("P7", "モデルの run（記録）", p7["model_runs"], model_runs)
    expect("P7", "モデルの run（export）", meta["model_runs"], model_runs)
    # export が持つモデルのファイルは、勝者を作った run が公開した test モデルそのもの
    published = {
        name: digest
        for run in model_runs
        for name, digest in store.record(run).artifacts.items()
        if Path(name).stem.endswith("_test")
    }
    exported = {n: d for n, d in export_artifacts.items() if Path(n).stem.endswith("_test")}
    expect("P7", "モデルのファイル", exported, published)
    return {
        "P0": {"ref": subs["P0"]["ref"], "official_metadata_matched": True},
        "P3": match_file(
            comp_dir, p3, comp_dir / "outputs" / "late" / "E00.csv", store, P3_RUN, key
        ),
        "P7": match_file(
            comp_dir, p7, exports.artifact_path(EXPORT_RUN, "submission.csv"), store, winner, key
        ),
        "export": {
            "id": EXPORT_RUN,
            "artifacts": export_artifacts,
            "model_runs": model_runs,
            "model_files": published,
            "raw_parity_max_abs": meta["raw_parity_max_abs"],
            "selection_receipt_sha256": file_sha256(selection_path),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", metavar="ANALYSIS_ID")
    group.add_argument("--audit", metavar="ANALYSIS_ID")
    args = parser.parse_args(argv)
    store = RunStore(COMPETITION_DIR)
    exports = RunStore(COMPETITION_DIR / "outputs" / "exports")
    winner = read_json(COMPETITION_DIR / SELECTION)["winner"]
    analysis_id = args.write or args.audit

    def run() -> dict[str, object]:
        return compute(COMPETITION_DIR, store, exports, load_test_key(load_train().pages))

    contract: AnalysisInputContract = {
        "analysis_id": analysis_id,
        "competition_id": "028",
        "input_runs": {
            r: {"test_pred.npy": store.record(r).artifacts["test_pred.npy"]}
            for r in (P3_RUN, winner)
        },
        "code_files": {rel: file_sha256(REPO_ROOT / rel) for rel in CODE_FILES},
        "parameters": {
            f"{name}_sha256": file_sha256(COMPETITION_DIR / f"{name}.json")
            for name in ("late_submissions", "p0_submission")
        },
        "external_outputs": {},
    }
    path = COMPETITION_DIR / "analysis" / f"{analysis_id}.json"
    if args.write:
        if path.exists():
            raise FileExistsError(f"既存の分析マニフェストは上書きしません: {path}")
        write_analysis_bundle(path, AnalysisManifest(**contract, results=run()))
        print(path.read_text(encoding="utf-8"))
        return 0
    report = audit_analysis_bundle(
        path,
        cv_store=store,
        repo_root=REPO_ROOT,
        recompute=lambda _m: run(),
        require_level="analysis_reproduced",
        expected_inputs=contract,
    )
    print(f"audited: {path} level={report.level}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
