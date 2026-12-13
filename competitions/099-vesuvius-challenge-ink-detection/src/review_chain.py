"""承認済み選定の連鎖と、隔離教師の独立した期待値。"""

import json
import stat
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from experiment import COMP, STORE, CVData, load_plan, recipe_for
from finalize import EVIDENCE, EXPORT_STORE

from kumite.provenance import file_sha256
from kumite.quality_gates import Selection, verify_selection
from kumite.runs import RunStore


def verify_chain(
    data: CVData,
    p4_plan: Path,
    p4_receipt: Path,
    p6_plan: Path,
    p6_receipt: Path | None = None,
    *,
    store: RunStore = STORE,
) -> tuple[Selection, Selection | None]:
    p4 = load_plan(p4_plan)
    p6 = load_plan(p6_plan)
    assert p6.configuration is not None
    if file_sha256(p4_receipt) != p6.configuration.get("p4_selection_sha256"):
        raise ValueError("P4 選定証跡の SHA-256 が P6 計画と一致しません")
    verified = verify_selection(store, p4, p4_receipt, data.assess)
    winner_recipe = verified.winner.split("-", 1)[0]
    control, challenger = p6.candidates
    if (
        p6.configuration.get("control_recipe") != winner_recipe
        or control.split("-", 1)[0] != winner_recipe
        or challenger.split("-", 1)[0] != "E04"
        or recipe_for(control, p6) != recipe_for(verified.winner, p4)
    ):
        raise ValueError("P4 勝者と P6 対照レシピが一致しません")
    baseline = recipe_for(control, p6)
    if baseline.flip or recipe_for(challenger, p6) != replace(baseline, flip=True):
        raise ValueError("E04 の変更が左右反転 TTA のみに限定されていません")
    if p6_receipt is None:
        return verified, None
    selection = verify_selection(store, p6, p6_receipt, data.assess)
    p4_settings = sealed_settings(store, verified.winner)
    control_settings = sealed_settings(store, control)
    trial_settings = sealed_settings(store, challenger)
    if p4_settings != control_settings or control_settings.get("recipe") != asdict(baseline):
        raise ValueError("封印済み P6 対照の実行設定が P4 勝者と一致しません")
    expected = {**control_settings, "recipe": asdict(replace(baseline, flip=True))}
    if trial_settings != expected:
        raise ValueError("封印済み E04 の実行設定が反転のみの変更と一致しません")
    return verified, selection


def sealed_settings(store: RunStore, run_id: str) -> dict[str, Any]:
    evidence = json.loads(store.artifact_path(run_id, "cv_evidence.json").read_bytes())
    source = json.loads(evidence["source"])
    settings = source["execution"]["training"]
    if any(settings.get(key) != value for key, value in source["settings"].items()):
        raise ValueError(f"{run_id}: 封印ソースと実効設定が一致しません")
    return settings


def holdout_digest(
    label: Path,
    cache: Path,
    *,
    store: RunStore = EXPORT_STORE,
    run_id: str = "final-099",
) -> str:
    """公式再取得時に封印済みの期待値を使い、キャッシュとローカル原本を照合する。"""
    sealed: dict[str, Any] = json.loads(store.artifact_path(run_id, EVIDENCE).read_bytes())
    expected = sealed["labels_sha256"]
    if cache.read_text(encoding="utf-8").strip() != expected:
        raise ValueError("隔離教師のキャッシュが封印済み公式取得ハッシュと一致しません")
    metadata = label.lstat()
    if label.resolve() != label or metadata.st_nlink != 1 or not stat.S_ISREG(metadata.st_mode):
        raise ValueError("隔離教師画像の配置が不正です")
    if file_sha256(label) != expected:
        raise ValueError("隔離教師画像が封印済み公式取得ハッシュと一致しません")
    return expected


def nominated_paths(comp: Path = COMP) -> tuple[Path, Path, Path, Path]:
    return (
        comp / "p4-plan.json",
        comp / "outputs/p4-selection.json",
        comp / "p6-plan.json",
        comp / "outputs/p6-selection.json",
    )
