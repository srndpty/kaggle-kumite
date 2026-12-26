"""再推論監査と選定結合の検査。

レビュー指摘 P1-1 が必須とした異常対照を、本番入口（`load_fold_model` /
`verify_selection_binding`）を通して確かめる。生成側と同じ誤りを共有しないよう、
期待値はテスト側で独立に組み立てる。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from checkpoint_audit import checkpoint_paths
from experiment import RECIPES
from oof_reinference import load_fold_model, load_report

# **モジュール全体に skipif を掛けない。** 以前はそうしていたので、GPU が要らない
# 検査（選定結果と違う run の拒否、改変した監査 JSON の拒否、レシピの網羅性）まで
# CPU 環境でスキップされていた（レビュー指摘 P2-3）。
# 実チェックポイントのロードが要るものだけ、個別に `needs_checkpoints` を付ける。
needs_checkpoints = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="チェックポイントのロードに GPU を使う"
)
RUN = "E06"


def _available() -> bool:
    try:
        checkpoint_paths(RUN)
    except FileNotFoundError:
        return False
    return True


requires_checkpoints = pytest.mark.skipif(
    not _available(), reason="チェックポイントが手元にありません"
)


@requires_checkpoints
@needs_checkpoints
def test_load_fold_model_accepts_the_matching_fold() -> None:
    """正常対照: fold 0 のチェックポイントは fold 0 としてロードできる。"""
    device = torch.device("cuda")
    model = load_fold_model(RUN, 0, device=device)
    assert sum(p.numel() for p in model.parameters()) > 0


@requires_checkpoints
@needs_checkpoints
def test_swapping_fold_checkpoints_is_rejected(tmp_path: Path, monkeypatch: Any) -> None:
    """異常対照: fold 0 と fold 1 のチェックポイントを入れ替えると拒否される。

    ファイル名だけ入れ替えても、中身に記録された `fold` が食い違うので落ちる。
    """
    import checkpoint_audit
    import oof_reinference

    original = checkpoint_paths(RUN)
    swapped = [original[1], original[0], *original[2:]]
    monkeypatch.setattr(oof_reinference, "checkpoint_paths", lambda _run, **_kw: swapped)
    del checkpoint_audit, tmp_path
    with pytest.raises(ValueError, match="fold が違います"):
        load_fold_model(RUN, 0, device=torch.device("cuda"))


@requires_checkpoints
@needs_checkpoints
def test_a_different_run_checkpoint_is_rejected(monkeypatch: Any) -> None:
    """異常対照: 別 run（E08）のチェックポイントを E06 として読ませると拒否される。

    E08 は pool_mode が gru なので、recipe の照合で落ちる。構造も違うため
    `load_state_dict(strict=True)` でも落ちるが、**その前に recipe で弾く**ことを確かめる。
    """
    import oof_reinference

    other = [checkpoint_paths("E08")[fold] for fold in range(5)]
    monkeypatch.setattr(oof_reinference, "checkpoint_paths", lambda _run, **_kw: other)
    with pytest.raises(ValueError, match="recipe が違います"):
        load_fold_model(RUN, 0, device=torch.device("cuda"))


@requires_checkpoints
@needs_checkpoints
def test_a_tampered_state_dict_is_rejected(tmp_path: Path, monkeypatch: Any) -> None:
    """異常対照: 同じ構造でも重みを差し替えたファイルは、ハッシュ照合で弾かれる。

    `load_fold_model` 自体は構造しか見ないので、ここで確かめるのは
    **監査記録との突き合わせ**（`verify_selection_binding`）の側である。
    """
    import export

    source = checkpoint_paths(RUN)[0]
    state = torch.load(str(source), map_location="cpu", weights_only=True)
    for key, value in state["state_dict"].items():
        if value.is_floating_point():
            state["state_dict"][key] = value + 1.0
            break
    forged = tmp_path / source.name
    torch.save(state, str(forged))
    replaced = [forged, *checkpoint_paths(RUN)[1:]]
    monkeypatch.setattr(export, "checkpoint_paths", lambda _run, **_kw: replaced)
    with pytest.raises(ValueError, match="監査記録と違います"):
        export.verify_selection_binding(RUN)


def _evidence(**overrides: Any) -> Any:
    """合成した選定証跡。**公式データも実験成果物も要らない**（レビュー指摘 P1-2）。

    以前は `verify_selection_binding("E08")` を直接呼んでいたので、拒否の判定より先に
    公式学習データ・fold 分割記録・E00〜E08 の成果物・P4/P6 の選定記録が要り、
    クリーンな CI では期待する `ValueError` ではなく `FileNotFoundError` が出ていた。
    """
    from export import SelectionEvidence
    from oof_reinference import TRACKED_RUN_ARTIFACTS

    artifacts = {name: f"{index:064d}" for index, name in enumerate(TRACKED_RUN_ARTIFACTS, start=1)}
    checkpoints = {f"{RUN}_fold{fold}.pt": f"{fold + 10:064d}" for fold in range(5)}
    fields: dict[str, Any] = {
        "run_id": RUN,
        "recomputed_winner": RUN,
        "p4_receipt_sha256": "a" * 64,
        "p6_receipt_sha256": "b" * 64,
        "split_hash": "c" * 64,
        "decision": {
            "final_winner": RUN,
            "p4_receipt_sha256": "a" * 64,
            "p6_receipt_sha256": "b" * 64,
            "adopted_stage": "p6",
        },
        "audit_level": "analysis_identity",
        "reinference": {
            "input_runs": {RUN: dict(artifacts)},
            "external_outputs": {f"outputs/checkpoints/{k}": v for k, v in checkpoints.items()},
            "results": {
                "reinference": {
                    "raw_identical": True,
                    "oof_identical": True,
                    "raw_max_abs_diff": 0.0,
                    "oof_max_abs_diff": 0.0,
                    "pooled_abs_diff": 0.0,
                }
            },
        },
        "sealed_artifacts": dict(artifacts),
        "audited_checkpoints": dict(checkpoints),
        "local_checkpoints": dict(checkpoints),
        "reinference_manifest_sha256": "d" * 64,
    }
    fields.update(overrides)
    return SelectionEvidence(**fields)


def test_selection_evidence_accepts_a_consistent_set() -> None:
    """正常対照: 揃った証跡は通る（異常対照が「常に落ちる」だけでないことの裏取り）。"""
    from export import check_selection_evidence

    report = check_selection_evidence(_evidence())
    assert report["run_id"] == RUN
    assert report["selection_recomputed"] is True
    assert report["reinference_pooled_abs_diff"] == 0.0


def test_export_refuses_a_run_that_is_not_the_selected_winner() -> None:
    """異常対照: 選定結果と違う run を export しようとすると落ちる。"""
    from export import check_selection_evidence

    with pytest.raises(ValueError, match="選定結果と違います"):
        check_selection_evidence(_evidence(run_id="E08", decision={"final_winner": "E08"}))


def test_selection_evidence_rejects_a_forged_pooled_difference() -> None:
    """異常対照: `pooled_abs_diff = 100.0` に書き換えた監査記録を拒否すること。

    レビューが前回提示した反例そのもの。フラグだけを読む実装では受理されていた。
    """
    from export import check_selection_evidence

    base = _evidence()
    forged = json.loads(json.dumps(dict(base.reinference)))
    forged["results"]["reinference"]["pooled_abs_diff"] = 100.0
    with pytest.raises(ValueError, match="pooled_abs_diff が 0 ではありません"):
        check_selection_evidence(_evidence(reinference=forged))


def test_selection_evidence_rejects_tampered_artifact_hashes() -> None:
    """異常対照: 成果物ハッシュを全桁 0 に書き換えた監査記録を拒否すること。"""
    from export import check_selection_evidence

    base = _evidence()
    forged = json.loads(json.dumps(dict(base.reinference)))
    forged["input_runs"][RUN] = dict.fromkeys(forged["input_runs"][RUN], "0" * 64)
    with pytest.raises(ValueError, match="封印済みと違います"):
        check_selection_evidence(_evidence(reinference=forged))


def test_selection_evidence_rejects_a_weaker_audit_level() -> None:
    """異常対照: 再推論監査の水準が identity でなければ拒否すること。"""
    from export import check_selection_evidence

    with pytest.raises(ValueError, match="同一性を確認できません"):
        check_selection_evidence(_evidence(audit_level="analysis_reproduced"))


def test_selection_evidence_rejects_swapped_local_checkpoints() -> None:
    """異常対照: 手元のチェックポイントが監査記録と違えば拒否すること。"""
    from export import check_selection_evidence

    base = _evidence()
    swapped = dict(base.local_checkpoints)
    swapped[f"{RUN}_fold0.pt"] = "f" * 64
    with pytest.raises(ValueError, match="監査記録と違います"):
        check_selection_evidence(_evidence(local_checkpoints=swapped))


def test_reinference_report_requires_bit_identical_oof(tmp_path: Path, monkeypatch: Any) -> None:
    """異常対照: 再推論が一致していない監査記録は、読み込みの時点で拒否される。"""
    import oof_reinference

    real = oof_reinference.audit_path()
    if not real.is_file():
        pytest.skip("再推論監査がまだありません")
    data = json.loads(real.read_text(encoding="utf-8"))
    data["results"]["reinference"]["raw_identical"] = False
    forged = tmp_path / real.name
    forged.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(oof_reinference, "audit_path", lambda: forged)
    with pytest.raises(ValueError, match="一致していません"):
        load_report(RUN)


def test_recipes_cover_every_selection_candidate() -> None:
    """選定の振り分けが、全レシピを漏れなく覆っていること（fail-closed の裏取り）。"""
    from final_selection import CONSTANT_RUNS, IMAGE_RUNS

    covered = CONSTANT_RUNS | IMAGE_RUNS
    image_recipes = set(RECIPES)
    assert image_recipes <= covered, f"振り分けに無いレシピ: {sorted(image_recipes - covered)}"


# --- P2-1 回帰テスト（CPU・合成チェックポイントで完結） ----------------------


def _tiny_checkpoint_payload(
    *,
    recipe_name: str,
    fold: int,
    run_id: str | None,
    state_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = RECIPES[recipe_name]
    payload: dict[str, Any] = {
        "state_dict": {"head.weight": torch.zeros((13, 4))} if state_dict is None else state_dict,
        "recipe": cfg.to_dict(),
        "fold": fold,
    }
    if run_id is not None:
        payload["run_id"] = run_id
    return payload


def _publish_sealed_run(
    tmp_path: Path,
    *,
    run_id: str,
    recipe_name: str,
    state_dict: dict[str, Any] | None = None,
) -> Any:
    """RunStore に新形式のチェックポイント 5 fold を封印した合成 run を作る。"""
    from kumite.experiments import ExperimentRecord
    from kumite.runs import RunStore

    store = RunStore(tmp_path)
    cfg = RECIPES[recipe_name]
    record = ExperimentRecord(
        competition_id="rsna-2023-abdominal-trauma-detection",
        run_id=run_id,
        metric="trauma_score",
        greater_is_better=False,
        data_version="v1",
        data_hash="a" * 64,
        split_version="v1",
        split_hash="b" * 64,
        code_version="test",
        seed=cfg.seed,
        hypothesis="test",
        changed_one_thing="test",
        model="test",
        params=cfg.to_dict(),
        fold_scores=[0.5] * 5,
        oof_score=0.5,
    )

    def _write(directory: Path) -> None:
        for fold in range(5):
            torch.save(
                _tiny_checkpoint_payload(
                    recipe_name=recipe_name,
                    fold=fold,
                    run_id=run_id,
                    state_dict=state_dict,
                ),
                directory / f"fold{fold}.pt",
            )

    with store.reserve(run_id) as reservation:
        store.publish(reservation, record, _write)
    return store


def test_check_checkpoint_payload_handles_current_legacy_and_attempt() -> None:
    """P2-1: 新形式（run_id 付き 4 項目）・旧形式（3 項目）・attempt（run_id != recipe）を正しく処理する。"""
    from inference_core import check_checkpoint_payload

    cfg = RECIPES["E06"]
    expected = {
        "backbone": cfg.backbone,
        "pool_mode": cfg.pool_mode,
        "num_slices": cfg.num_slices,
        "image_size": cfg.image_size,
    }
    # 新形式（run_id == recipe）
    assert (
        check_checkpoint_payload(
            _tiny_checkpoint_payload(recipe_name="E06", fold=2, run_id="E06"),
            label="fold2.pt",
            fold=2,
            run_id="E06",
            recipe_name="E06",
            expected=expected,
        )
        == "current"
    )
    # 新形式（--attempt で run_id != recipe）
    assert (
        check_checkpoint_payload(
            _tiny_checkpoint_payload(recipe_name="E06", fold=2, run_id="E06-r2"),
            label="fold2.pt",
            fold=2,
            run_id="E06-r2",
            recipe_name="E06",
            expected=expected,
        )
        == "current"
    )
    # 旧形式（既存 E06 の 3 項目）
    assert (
        check_checkpoint_payload(
            _tiny_checkpoint_payload(recipe_name="E06", fold=2, run_id=None),
            label="E06_fold2.pt",
            fold=2,
            run_id="E06",
            recipe_name="E06",
            expected=expected,
        )
        == "legacy"
    )


def test_check_checkpoint_payload_rejects_wrong_run_fold_and_recipe() -> None:
    """P2-1 異常対照: 別 run・別 fold・別 recipe のチェックポイントを拒否する。"""
    from inference_core import check_checkpoint_payload

    cfg = RECIPES["E06"]
    expected = {
        "backbone": cfg.backbone,
        "pool_mode": cfg.pool_mode,
        "num_slices": cfg.num_slices,
        "image_size": cfg.image_size,
    }
    # 別 run_id
    with pytest.raises(ValueError, match="run_id が違います"):
        check_checkpoint_payload(
            _tiny_checkpoint_payload(recipe_name="E06", fold=0, run_id="E06-r1"),
            label="fold0.pt",
            fold=0,
            run_id="E06-r2",
            recipe_name="E06",
            expected=expected,
        )
    # 別 fold
    with pytest.raises(ValueError, match="fold が違います"):
        check_checkpoint_payload(
            _tiny_checkpoint_payload(recipe_name="E06", fold=1, run_id="E06-r2"),
            label="fold0.pt",
            fold=0,
            run_id="E06-r2",
            recipe_name="E06",
            expected=expected,
        )
    # 別 recipe
    with pytest.raises(ValueError, match="recipe が違います"):
        check_checkpoint_payload(
            _tiny_checkpoint_payload(recipe_name="E08", fold=0, run_id="E06-r2"),
            label="fold0.pt",
            fold=0,
            run_id="E06-r2",
            recipe_name="E06",
            expected=expected,
        )


def test_sealed_checkpoints_are_canonical_and_ignore_tampered_external_files(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """P2-1: 新規 run は RunStore の封印済みファイルを正本とし、外部ファイルの差し替えを使わない。

    1. RunStore に封印された `E06-r2` がある状態で、外部 `outputs/checkpoints/E06-r2/fold0.pt` を
       偽物に差し替えても、`checkpoint_paths()` は RunStore 内の封印済みファイルを返す。
    2. `load_expected()` も RunStore の封印ハッシュを返す。
    3. `resolve_recipe_name("E06-r2", store=store)` は `"E06"` を返す。
    4. RunStore 内の封印ファイル自体を書き換えると、ハッシュ不一致で拒否される。
    """
    import checkpoint_audit

    store = _publish_sealed_run(tmp_path, run_id="E06-r2", recipe_name="E06")
    external_dir = tmp_path / "outputs" / "checkpoints" / "E06-r2"
    external_dir.mkdir(parents=True)
    for fold in range(5):
        (external_dir / f"fold{fold}.pt").write_bytes(b"tampered-external-checkpoint")
    monkeypatch.setattr(checkpoint_audit, "CHECKPOINT_DIR", tmp_path / "outputs" / "checkpoints")

    assert checkpoint_audit.resolve_recipe_name("E06-r2", store=store) == "E06"
    assert checkpoint_audit.checkpoint_provenance("E06-r2", store=store) == "sealed"
    paths = checkpoint_audit.checkpoint_paths("E06-r2", store=store)
    assert all(p.parent == store.runs_dir / "E06-r2" for p in paths)

    expected = checkpoint_audit.load_expected("E06-r2", store=store)
    assert sorted(expected) == [f"E06-r2_fold{fold}.pt" for fold in range(5)]
    assert expected["E06-r2_fold0.pt"] == store.record("E06-r2").artifacts["fold0.pt"]

    # RunStore 内の封印ファイルを改ざんすると拒否される
    paths[0].write_bytes(b"tampered-sealed-checkpoint")
    with pytest.raises(ValueError, match="ハッシュがログと一致しません"):
        checkpoint_audit.checkpoint_paths("E06-r2", store=store)


def test_load_fold_model_and_local_verify_accept_current_attempt_checkpoint(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """P2-1: 新形式 + attempt（E06-r2）を `load_fold_model` と `verify_checkpoints_load_locally` が読み込める。"""
    import export
    import models
    import oof_reinference
    from torch import nn

    class _StubTraumaModel(nn.Module):
        def __init__(self, *, backbone: str, pool_mode: str, pretrained: bool = False) -> None:
            super().__init__()
            del backbone, pool_mode, pretrained
            self.head = nn.Linear(4, 13)

    stub_state = _StubTraumaModel(backbone="x", pool_mode="max").state_dict()
    store = _publish_sealed_run(tmp_path, run_id="E06-r2", recipe_name="E06", state_dict=stub_state)
    monkeypatch.setattr(oof_reinference, "TraumaModel", _StubTraumaModel)
    monkeypatch.setattr(models, "TraumaModel", _StubTraumaModel)

    model = oof_reinference.load_fold_model("E06-r2", 0, device=torch.device("cpu"), store=store)
    assert isinstance(model, _StubTraumaModel)

    report = export.verify_checkpoints_load_locally(RECIPES["E06"], run_id="E06-r2", store=store)
    assert report["n_folds"] == 5
    assert report["formats"] == ["current"] * 5
