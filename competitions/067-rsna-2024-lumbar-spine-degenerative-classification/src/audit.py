"""#067 P3〜P8 レビュー後の事後監査。既存の証跡は読むだけで、結果は新しいファイルに保存する。

uv run python audit.py --write ../audit-p8.json

`audit-p7.json` は PR 前の作業ツリーで実行した版。PR #91 のレビュー対応（全件欠損時の頻度予測・分析の入力契約の
照合）でソースが変わったので、`sealed-p7.patch` は作成した時点の commit（PATCH_BASE）のソースに当てる。

1. 改行: コミット予定のファイルを .gitattributes（LF）ごと一時リポジトリに commit して clone し、全ファイルの
   バイト列が作業ツリーと一致することを確かめる
2. 封印済みコード: その clean checkout の src を PATCH_BASE の版に置き換えて `sealed-p7.patch`（修正前の
   ソースへ戻す差分）を当て、P6 の CV・
   export F00・`analysis-p7.json` の封印ハッシュ表と、LF か CRLF の表現で一致させる（封印時の作業ツリーは
   一部が CRLF だった）。一致したコピーで `analyze.py --verify` を再実行する。元のファイルと証跡は変えない
3. ベース選定: 封印時のバイト列の `base-selection.json` を E00〜E02 の保存 OOF の再採点から意味で検証し、
   E03・E04・P6 の記録済み設定のベースと照合する
4. 保存済み重みでの再推論（学習なし）: 検証予測の fold ごとのシリーズ割り当てと、部位ごとの書き込み回数を
   検査し、補正前確率・OOF が保存値と一致することを確かめる
5. export F00: 保存済み重みから補正前確率を再推論して補正の前で検査し、提出 CSV が封印済みの出力と一致する
6. 現行コードの分析: `analysis-p8.json` を、引数と実入力から組み立てた入力契約で照合してから結果全体を再計算する
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from artifacts import MODELS, OOF, RAW
from cache import load
from cv import check_validation, gt_spinal_world, run_crop, run_whole
from experiment import (
    BASE_FILE,
    P6,
    PARENT_TOLERANCE,
    ablation_for,
    base_evidence,
    base_scores,
    check_base_document,
    geometry_index,
    needs_base,
    recipe_for,
    slice_counts,
)
from infer import run as infer_run
from inputs import DATA, Inputs, audit_input
from pipeline import Tracking, finalize

from kumite.provenance import file_sha256
from kumite.runs import RunStore

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
PATCH = ROOT / "sealed-p7.patch"
# sealed-p7.patch を作った作業ツリーをそのまま commit した版（PR #91 の最初の commit）
PATCH_BASE = "0111a77390c88f59f49d1ae11c2285bd6e030fb2"
ANALYSIS = ROOT / "analysis-p7.json"
CURRENT_ANALYSIS = ROOT / "analysis-p8.json"
LATE_CSV = ROOT / "outputs" / "late.csv"
EXPORT_ID = "F00"
P6_RUNS = tuple(P6)
# 重みの持ち主 → その重みの補正前確率を共有する run（E01・S02 は親の重みで再推論した run）
REINFER = {
    "E00": ("E00", "E01"),
    "E02": ("E02",),
    "E03": ("E03",),
    "E04": ("E04",),
    "S00": ("S00", "S02"),
    "S01": ("S01",),
}
AUDIT_CODE = ("audit", "cv", "experiment", "infer", "pipeline", "routing")


def _git(*args: str, cwd: Path = REPO) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout


def committed_files() -> list[str]:
    """コミット予定の 067 のファイル（リポジトリ相対の POSIX パス）。"""
    relative = ROOT.relative_to(REPO).as_posix()
    tracked = _git("ls-files", relative).split()
    others = _git("ls-files", "--others", "--exclude-standard", relative).split()
    return sorted(set(tracked) | set(others))


def clean_checkout(temp: Path, files: list[str]) -> tuple[Path, dict[str, object]]:
    """files を .gitattributes ごと一時リポジトリに commit して clone し、作業ツリーと同じバイト列か確かめる。"""
    origin, clone = temp / "origin", temp / "clone"
    origin.mkdir()
    shutil.copy2(REPO / ".gitattributes", origin / ".gitattributes")
    for f in files:
        (origin / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / f, origin / f)
    _git("init", "-q", cwd=origin)
    _git("add", "-A", cwd=origin)
    _git("-c", "user.name=audit", "-c", "user.email=audit@local", "commit", "-qm", "x", cwd=origin)
    _git("-c", "core.autocrlf=false", "clone", "-q", str(origin), str(clone), cwd=temp)
    changed = [f for f in files if file_sha256(clone / f) != file_sha256(REPO / f)]
    if changed:
        raise ValueError(f"clean checkout でバイト列が変わるファイルがあります: {changed}")
    return clone, {"files": len(files), "clean_checkout_mismatches": 0}


def _source_files(evidence: Path) -> dict[str, str]:
    source = json.loads(evidence.read_text(encoding="utf-8"))["source"]
    return json.loads(source)["files"] if isinstance(source, str) else source["files"]


def sealed_tables(store: RunStore) -> dict[str, dict[str, str]]:
    """封印ハッシュ表: P6 の CV（S00〜S02）と export F00 のソース・選定記録、分析 analysis-p7 のコード。"""
    exports = RunStore(ROOT / "outputs" / "exports")
    tables = {r: _source_files(store.artifact_path(r, "cv_evidence.json")) for r in P6_RUNS}
    tables[EXPORT_ID] = _source_files(exports.artifact_path(EXPORT_ID, "export_evidence.json"))
    tables[ANALYSIS.stem] = json.loads(ANALYSIS.read_text(encoding="utf-8"))["code_files"]
    # export は P6 の選定記録の写しを成果物 selection.json として封印している
    receipt = f"{ROOT.relative_to(REPO).as_posix()}/selection-p6.json"
    tables[f"{EXPORT_ID}:selection"] = {
        receipt: exports.record(EXPORT_ID).artifacts["selection.json"]
    }
    return tables


def _junction(link: Path, target: Path) -> None:
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True
    )


def restore_sealed(clone: Path, tables: dict[str, dict[str, str]]) -> dict[str, object]:
    """clean checkout に復元パッチを当て、封印ハッシュに一致する改行表現（LF / CRLF）で各ファイルを置く。"""
    relative = ROOT.relative_to(REPO).as_posix()
    copy = clone / relative
    for name in _git("ls-tree", "-r", "--name-only", PATCH_BASE, "--", f"{relative}/src").split():
        (clone / name).write_bytes(
            subprocess.run(
                ["git", "show", f"{PATCH_BASE}:{name}"], cwd=REPO, check=True, capture_output=True
            ).stdout
        )
    # サブディレクトリから git apply すると外側のパスは黙って無視されるので、ルートから当てる
    subprocess.run(
        ["git", "apply", "-p1", f"--directory={relative}", str(PATCH)], cwd=clone, check=True
    )
    expected: dict[str, str] = {}
    for name, table in tables.items():
        for key, digest in table.items():
            if expected.setdefault(key, digest) != digest:
                raise ValueError(f"封印ハッシュ表どうしが食い違います: {key}（{name}）")
    forms: dict[str, str] = {}
    for key, digest in sorted(expected.items()):
        inside = key.startswith(f"{relative}/")
        path = clone / key if inside else REPO / key
        data = path.read_bytes()
        candidates = {"lf": data.replace(b"\r\n", b"\n")}
        candidates["crlf"] = candidates["lf"].replace(b"\n", b"\r\n")
        form = next(
            (f for f, b in candidates.items() if hashlib.sha256(b).hexdigest() == digest), None
        )
        if form is None:
            raise ValueError(f"封印ハッシュに一致する表現がありません: {key}")
        if inside:
            path.write_bytes(candidates[form])
        forms[key] = form
    # 分析の外部出力（late.csv）は実体の位置で照合されるので複製し、run の保存先などのディレクトリだけを junction にする
    (copy / "outputs").mkdir()
    for item in (ROOT / "outputs").iterdir():
        if item.is_dir():
            _junction(copy / "outputs" / item.name, item)
        else:
            shutil.copy2(item, copy / "outputs" / item.name)
    _junction(copy / "data", ROOT / "data")
    return {
        "patch_base": PATCH_BASE,
        "patch_sha256": file_sha256(PATCH),
        "tables": {name: len(table) for name, table in tables.items()},
        "files": len(forms),
        "crlf": sorted(k for k, f in forms.items() if f == "crlf"),
    }


def verify_analysis(copy: Path, bundle: Path, *extra: str) -> str:
    """copy の analyze.py で bundle を --verify し、analysis_reproduced で通ることを確かめる。"""
    done = subprocess.run(
        [sys.executable, "-B", str(copy / "src" / "analyze.py"), "--verify", str(bundle), *extra],
        cwd=copy / "src",
        check=False,
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        raise RuntimeError(f"{bundle.name} の再検証が失敗しました:\n{done.stderr[-3000:]}")
    level = done.stdout.strip().splitlines()[-1]
    if level != "analysis_reproduced":
        raise ValueError(f"{bundle.name} の再検証が {level} でした")
    return level


def base_audit(inputs: Inputs, store: RunStore, base_file: Path) -> dict[str, object]:
    """封印時のバイト列のベース選定記録を、保存 OOF の再採点から意味で検証し、記録済み設定と照合する。"""
    data = base_file.read_bytes()
    choice = check_base_document(
        json.loads(data.decode("utf-8")), base_scores(inputs, store), base_evidence(store)
    )
    expected = {"run": choice, "selection_sha256": hashlib.sha256(data).hexdigest()}
    runs = sorted(r for users in REINFER.values() for r in users if needs_base(r))
    for run_id in runs:
        if store.record(run_id).params.get("base") != expected:
            raise ValueError(f"{run_id} の記録済みベースが検証したベース選定と一致しません")
    return {**expected, "runs": runs}


def reinfer(inputs: Inputs, store: RunStore) -> dict[str, object]:
    volumes = load(inputs)
    studies = list(inputs.labels.study_ids)
    counts = slice_counts(inputs)
    gt_world = gt_spinal_world(studies, inputs.coordinates, geometry_index(volumes))
    report: dict[str, object] = {}
    for owner, users in REINFER.items():
        record = store.record(owner)
        models = store.artifact_path(owner, MODELS)
        if file_sha256(models) != record.artifacts[MODELS]:
            raise ValueError(f"{owner} の重みのハッシュが記録と一致しません")
        states = torch.load(models, map_location="cpu", weights_only=True)
        recipe = recipe_for(owner)
        track = Tracking(volumes)
        common = (inputs.labels.grades, inputs.folds, studies, inputs.series, counts, track, None)
        if recipe.mode == "whole":
            result = run_whole(recipe, *common, states=states)
        else:
            result = run_crop(recipe, *common, gt_world, ablation_for(owner), states=states)
        validation = check_validation(
            result, recipe.policy, inputs.series, counts, studies, inputs.folds, track
        )
        entry: dict[str, object] = {
            "models_sha256": record.artifacts[MODELS],
            "validation": validation,
        }
        for run_id in users:
            saved = store.record(run_id)
            raw = np.load(store.artifact_path(run_id, RAW), allow_pickle=False)
            oof = np.load(store.artifact_path(run_id, OOF), allow_pickle=False)
            final = finalize(
                result.raw, recipe_for(run_id).reweight, ablation_for(run_id).spinal_boost
            )
            raw_diff = float(np.abs(result.raw - raw).max())
            oof_diff = float(np.abs(final - oof).max())
            if max(raw_diff, oof_diff) > PARENT_TOLERANCE:
                raise ValueError(
                    f"{run_id} の再推論が保存値と一致しません: {raw_diff} / {oof_diff}"
                )
            diff = {
                "raw_max_abs_diff": raw_diff,
                "oof_max_abs_diff": oof_diff,
                "raw_sha256": saved.artifacts[RAW],
                "oof_sha256": saved.artifacts[OOF],
            }
            entry[run_id] = diff
        report[owner] = entry
        print(f"{owner}: {json.dumps(entry, ensure_ascii=False)}", flush=True)
    return report


def export_audit() -> dict[str, object]:
    exports = RunStore(ROOT / "outputs" / "exports")
    record = exports.record(EXPORT_ID)
    directory = exports.artifact_path(EXPORT_ID, MODELS).parent
    for name in (MODELS, "submission.csv"):
        if file_sha256(directory / name) != record.artifacts[name]:
            raise ValueError(f"export {EXPORT_ID} の {name} が記録と一致しません")
    with TemporaryDirectory() as temp:
        output = Path(temp) / "submission.csv"
        inferred = infer_run(DATA, directory / MODELS, directory / "recipe.json", output)
        same = file_sha256(output) == record.artifacts["submission.csv"]
    if not same:
        raise ValueError(f"export {EXPORT_ID} の提出 CSV が再推論の結果と一致しません")
    raw = inferred.raw
    return {
        "models_sha256": record.artifacts[MODELS],
        "raw": {"shape": list(raw.shape), "min": float(raw.min()), "max": float(raw.max())},
        "raw_row_sum_max_abs_error": float(np.abs(raw.sum(-1) - 1).max()),
        "coverage": inferred.coverage,
        "submission_sha256": record.artifacts["submission.csv"],
        "submission_identical": same,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, required=True)
    args = parser.parse_args()
    if args.write.exists():
        parser.error("既存の監査を保全するため新しい出力先を指定してください")
    inputs = audit_input()
    store = RunStore(ROOT)
    results: dict[str, object] = {}
    with TemporaryDirectory() as temp:
        clone, results["line_endings"] = clean_checkout(Path(temp), committed_files())
        results["sealed_code"] = restore_sealed(clone, sealed_tables(store))
        copy = clone / ROOT.relative_to(REPO)
        results["sealed_analysis"] = verify_analysis(copy, copy / ANALYSIS.name)
        print("sealed code: ok", flush=True)
        results["base_selection"] = base_audit(inputs, store, copy / BASE_FILE.name)
    results["export"] = export_audit()
    print("export: ok", flush=True)
    results["reinference"] = reinfer(inputs, store)
    late = LATE_CSV.relative_to(ROOT / "src", walk_up=True).as_posix()
    results["current_analysis"] = verify_analysis(
        ROOT, CURRENT_ANALYSIS, "--export-id", EXPORT_ID, "--late-csv", late
    )
    document = {
        "audit_id": "067-pr91-review",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_sha256": inputs.data_hash,
        "split_sha256": inputs.split_hash,
        "base_selection_sha256": file_sha256(BASE_FILE),
        "analysis_sha256": file_sha256(ANALYSIS),
        "current_analysis_sha256": file_sha256(CURRENT_ANALYSIS),
        "code_sha256": {f"src/{m}.py": file_sha256(ROOT / "src" / f"{m}.py") for m in AUDIT_CODE},
        "results": results,
    }
    text = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    args.write.write_bytes(text.encode("utf-8"))
    print(hashlib.sha256(text.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    main()
