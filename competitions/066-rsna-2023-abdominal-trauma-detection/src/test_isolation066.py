"""Late 由来の情報が学習・推論の経路に入らないことを静的に検査する。

P0 のダミー提出スコアから逆算した隠しテストの `any_injury` 陽性率は、
**隠しテストの正解ラベルを使った採点結果から復元した情報**である。
個々の患者のラベルが分からなくても、集約統計をモデルの較正に使えば外部評価が
モデル構築に影響するので、診断専用として隔離する。

ここでは「隔離されているつもり」で終わらせないために、実際にソースを解析して
学習・推論に関わるモジュールが `p0_submission` や `p0-submission.json` を
参照していないことを確かめる。新しいモジュールを足したら `PIPELINE_MODULES` に加える。
"""

import ast
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parent

# Late 由来の値を持つもの（診断専用）。
DIAGNOSTIC_ONLY_MODULES = frozenset({"p0_submission"})
DIAGNOSTIC_ONLY_FILES = frozenset({"p0-submission.json"})

# 学習・較正・選定・export に関わるモジュール。ここから診断専用の情報へ触れてはならない。
# 画像や分割を扱うモジュールを足したら、ここにも加える。
PIPELINE_MODULES = (
    "data.py",
    "targets.py",
    "metric.py",
    "folds.py",
    "split_report.py",
    "sources.py",
    "eda.py",
    "baseline.py",
    "ct_prep.py",
    "cache.py",
    "dataset.py",
    "models.py",
    "experiment.py",
    "export.py",
    "final_selection.py",
    "analyze.py",
    "preprocess_kernel.py",
)


def _pipeline_paths() -> list[Path]:
    return [SRC_DIR / name for name in PIPELINE_MODULES if (SRC_DIR / name).is_file()]


def _imported_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            # 相対 import も拾う。このコンペの src はフラットなので module 名がそのまま相手になる。
            names.add(node.module.split(".")[0])
    return names


def test_pipeline_modules_exist_to_be_checked() -> None:
    """検査対象が 1 つも無いまま通る、という状態を避ける。"""
    assert len(_pipeline_paths()) >= 6


def test_pipeline_modules_do_not_import_diagnostic_only_modules() -> None:
    offenders = {
        path.name: sorted(_imported_names(path) & DIAGNOSTIC_ONLY_MODULES)
        for path in _pipeline_paths()
        if _imported_names(path) & DIAGNOSTIC_ONLY_MODULES
    }
    assert not offenders, f"学習・推論経路が診断専用モジュールを import しています: {offenders}"


def test_pipeline_modules_do_not_read_diagnostic_only_files() -> None:
    offenders: dict[str, list[str]] = {}
    for path in _pipeline_paths():
        text = path.read_text(encoding="utf-8")
        hits = sorted(name for name in DIAGNOSTIC_ONLY_FILES if name in text)
        if hits:
            offenders[path.name] = hits
    assert not offenders, f"学習・推論経路が診断専用の記録を参照しています: {offenders}"


def test_the_check_actually_catches_a_violation(tmp_path: Path) -> None:
    """異常対照: 診断専用モジュールを import するファイルを、この検査が捕まえること。"""
    bad = tmp_path / "bad_pipeline.py"
    bad.write_text("import p0_submission\n\nx = p0_submission.PUBLIC_SCORE\n", encoding="utf-8")

    assert _imported_names(bad) & DIAGNOSTIC_ONLY_MODULES == {"p0_submission"}

    bad_json = tmp_path / "bad_reader.py"
    bad_json.write_text(
        'import json\n\nrate = json.load(open("analysis/p0-submission.json"))\n', encoding="utf-8"
    )
    assert any(name in bad_json.read_text(encoding="utf-8") for name in DIAGNOSTIC_ONLY_FILES)


def test_diagnostic_record_declares_its_usage() -> None:
    """記録自身が「診断専用」と宣言していること。"""
    import p0_submission

    record = p0_submission.build_record(0.28916428344455036)
    assert record["derived_any_injury"]["usage"] == "diagnostic_only"
    assert "モデルの較正に使わない" in record["derived_any_injury"]["note"]


def test_baseline_prior_comes_from_training_patients_only() -> None:
    """定数ベースラインの出現割合が、外側 fold の学習患者だけから決まること。

    `baseline.py` を実装したら、Late 由来の値ではなく学習患者から数えていることを
    ここで確かめる（実装前はスキップ）。
    """
    baseline = SRC_DIR / "baseline.py"
    if not baseline.is_file():
        pytest.skip("baseline.py は未実装")
    text = baseline.read_text(encoding="utf-8")
    assert "p0_submission" not in text
    assert "p0-submission.json" not in text
