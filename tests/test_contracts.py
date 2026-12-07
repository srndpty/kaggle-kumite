import functools
import importlib.util
import json
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from kumite.contracts import (
    AnalysisManifest,
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    DerivedAssetContract,
    DerivedAssetStore,
    JsonSchema,
    NpzSchema,
    PinnedAsset,
    ReconcilerContract,
    ReconciliationPolicy,
    RecorderBinding,
    TableSchema,
    ValidatorContract,
    audit_analysis_bundle,
    canonical_sha256,
    reconcile_json_evidence,
    reconciler_contracts_snapshot,
    stage_pinned_files,
    validate_artifact_dir,
    validate_artifact_file,
    verify_analysis_bundle,
    verify_pinned_asset,
    write_analysis_bundle,
)
from kumite.experiments import ExperimentRecord
from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import SourceSpec
from kumite.runs import RunStore
from kumite.source_audit import imported_top_level_modules


def _sha_dummy(ch: str = "a") -> str:
    return ch * 64


def _validate_named_file(path: Path) -> dict[str, str]:
    return {path.name: file_sha256(path)}


def _reconcile_empty(_directory: Path) -> dict[str, object]:
    return {}


def _test_contract_source() -> SourceSpec:
    return SourceSpec(Path(__file__).parent, (Path(__file__).name,), {})


# --- G301: Artifact Schema Contract ---


def test_array_schema_positive_and_negative_controls(tmp_path: Path) -> None:
    mask_path = tmp_path / "unknown.npy"
    np.save(mask_path, np.array([True, False, True], dtype=np.bool_))
    schema = ArraySchema(shape=(3,), dtype="bool")
    digest = validate_artifact_file(mask_path, schema)
    assert digest == file_sha256(mask_path)

    # 同一 shape だが不正な dtype（#008 の int64 vs bool を再現）
    np.save(mask_path, np.array([1, 0, 1], dtype=np.int64))
    with pytest.raises(ValueError, match="dtype"):
        validate_artifact_file(mask_path, schema)

    # float32 vs float64、NaN/Inf、値域違反
    prob_path = tmp_path / "prob.npy"
    prob_schema = ArraySchema(shape=(None,), dtype="float64", min_value=0.0, max_value=1.0)
    np.save(prob_path, np.array([0.1, 0.5, 0.9], dtype=np.float64))
    assert validate_artifact_file(prob_path, prob_schema) == file_sha256(prob_path)

    np.save(prob_path, np.array([0.1, 0.5, 0.9], dtype=np.float32))
    with pytest.raises(ValueError, match="dtype"):
        validate_artifact_file(prob_path, prob_schema)

    np.save(prob_path, np.array([0.1, np.nan, 0.9], dtype=np.float64))
    with pytest.raises(ValueError, match="非有限値"):
        validate_artifact_file(prob_path, prob_schema)

    np.save(prob_path, np.array([0.1, 1.2, 0.9], dtype=np.float64))
    with pytest.raises(ValueError, match="最大値制約"):
        validate_artifact_file(prob_path, prob_schema)

    # finite="masked": 検証行は有限、未検証行は NaN を強制
    masked_schema = ArraySchema(
        shape=(3,), dtype="float64", finite="masked", min_value=0.0, max_value=10.0
    )
    valid_mask = np.array([False, True, True], dtype=np.bool_)
    np.save(prob_path, np.array([np.nan, 1.0, 2.0], dtype=np.float64))
    validate_artifact_file(prob_path, masked_schema, valid_masks={"prob.npy": valid_mask})

    with pytest.raises(ValueError, match="valid_mask"):
        validate_artifact_file(prob_path, masked_schema)

    np.save(prob_path, np.array([0.0, 1.0, 2.0], dtype=np.float64))
    with pytest.raises(ValueError, match="NaN"):
        validate_artifact_file(prob_path, masked_schema, valid_masks={"prob.npy": valid_mask})

    # finite="allow_nan": NaN は許容するが Inf は拒否
    allow_nan_schema = ArraySchema(shape=(3,), dtype="float64", finite="allow_nan", min_value=0.0)
    np.save(prob_path, np.array([np.nan, 1.0, 2.0], dtype=np.float64))
    validate_artifact_file(prob_path, allow_nan_schema)

    np.save(prob_path, np.array([np.nan, np.inf, 2.0], dtype=np.float64))
    with pytest.raises(ValueError, match="Inf"):
        validate_artifact_file(prob_path, allow_nan_schema)


def test_npz_table_and_json_schema_contracts(tmp_path: Path) -> None:
    npz_path = tmp_path / "state.npz"
    np.savez(
        npz_path,
        ids=np.array([1, 2], dtype=np.int64),
        scores=np.array([0.2, 0.8], dtype=np.float64),
    )
    npz_schema = NpzSchema(
        members={
            "ids": ArraySchema((2,), "int64"),
            "scores": ArraySchema((2,), "float64", min_value=0.0, max_value=1.0),
        }
    )
    assert validate_artifact_file(npz_path, npz_schema) == file_sha256(npz_path)

    np.savez(
        npz_path,
        ids=np.array([1, 2], dtype=np.int64),
        scores=np.array([0.2, 0.8], dtype=np.float64),
        extra=np.array([0], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="未宣言の npz メンバー"):
        validate_artifact_file(npz_path, npz_schema)

    # TableSchema: CSV 正常と各種異常
    csv_path = tmp_path / "submission.csv"
    csv_path.write_text("id,target\n1,0.2\n2,0.8\n", encoding="utf-8")
    table_schema = TableSchema(
        columns=("id", "target"),
        id_column="id",
        expected_ids=("1", "2"),
        non_null_columns=("id", "target"),
        finite_numeric_columns=("target",),
        numeric_bounds={"target": (0.0, 1.0)},
    )
    assert validate_artifact_file(csv_path, table_schema) == file_sha256(csv_path)

    csv_path.write_text("id,target\n1,0.2\n1,0.8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重複"):
        validate_artifact_file(csv_path, table_schema)

    csv_path.write_text("id,target\n1,0.2\n2,NaN\n", encoding="utf-8")
    with pytest.raises(ValueError, match="非有限値"):
        validate_artifact_file(csv_path, table_schema)

    csv_path.write_text("id,target\n1,0.2\n2,1.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="上限"):
        validate_artifact_file(csv_path, table_schema)

    # D1: 未対応形式（.parquet）を無検証で PASS にしない
    parquet_path = tmp_path / "features.parquet"
    parquet_path.write_bytes(b"PAR1dummy")
    with pytest.raises(ValueError, match="未対応形式"):
        validate_artifact_file(parquet_path, table_schema)

    # custom_validator を明示すれば拡張可能
    custom_schema = TableSchema(
        columns=("id", "target"),
        custom_validator=lambda p: {"features.parquet": file_sha256(p)},
    )
    assert validate_artifact_file(parquet_path, custom_schema) == file_sha256(parquet_path)

    # JsonSchema: object / array と NaN 拒否
    json_path = tmp_path / "meta.json"
    json_path.write_text('{"rows": 2, "score": 0.5}', encoding="utf-8")
    obj_schema = JsonSchema(required_keys=("rows", "score"), allowed_keys=("rows", "score"))
    validate_artifact_file(json_path, obj_schema)

    json_path.write_text('{"rows": 2, "score": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="非有限値"):
        validate_artifact_file(json_path, obj_schema)

    json_path.write_text('{"rows": 2, "score": 1e999}', encoding="utf-8")
    with pytest.raises(ValueError, match="非有限値"):
        validate_artifact_file(json_path, obj_schema)

    json_path.write_text('{"nested": [-1e999]}', encoding="utf-8")
    with pytest.raises(ValueError, match="非有限値"):
        validate_artifact_file(json_path, JsonSchema(required_keys=("nested",)))

    arr_path = tmp_path / "fold_info.json"
    arr_path.write_text('[{"fold": 0}, {"fold": 1}]', encoding="utf-8")
    validate_artifact_file(arr_path, JsonSchema(root_type="array", min_items=2, max_items=2))


def test_validate_artifact_dir_rejects_extra_nested_symlinks_and_dangerous_paths(
    tmp_path: Path,
) -> None:
    art_dir = tmp_path / "out"
    art_dir.mkdir()
    np.save(art_dir / "oof.npy", np.array([1.0, 2.0], dtype=np.float64))
    (art_dir / "cv_evidence.json").write_text("{}", encoding="utf-8")

    contract = ArtifactContract(rules={"oof.npy": ArraySchema((2,), "float64")})
    assert not contract.allow_extra
    checked = validate_artifact_dir(
        art_dir, contract, managed_files=frozenset({"cv_evidence.json"})
    )
    assert set(checked) == {"oof.npy"}

    # 未宣言ファイル
    extra = art_dir / "stray.txt"
    extra.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="未宣言の成果物"):
        validate_artifact_dir(art_dir, contract, managed_files=frozenset({"cv_evidence.json"}))
    extra.unlink()

    # 未宣言のネストファイル
    nested = art_dir / "sub" / "hidden.npy"
    nested.parent.mkdir()
    nested.write_bytes(b"123")
    with pytest.raises(ValueError, match="未宣言の成果物"):
        validate_artifact_dir(art_dir, contract, managed_files=frozenset({"cv_evidence.json"}))
    nested.unlink()

    # 空の未宣言サブディレクトリ
    with pytest.raises(ValueError, match="未宣言のディレクトリ"):
        validate_artifact_dir(art_dir, contract, managed_files=frozenset({"cv_evidence.json"}))
    nested.parent.rmdir()

    # シンボリックリンクを拒否
    outside = tmp_path / "outside.npy"
    np.save(outside, np.array([1.0, 2.0], dtype=np.float64))
    link = art_dir / "link.npy"
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="シンボリックリンク"):
        validate_artifact_dir(art_dir, contract, managed_files=frozenset({"cv_evidence.json"}))
    link.unlink()

    # 危険なパス宣言を契約生成時点で拒否
    with pytest.raises(ValueError, match="危険または不正な相対パス"):
        ArtifactContract(rules={"../outside.npy": ArraySchema((2,), "float64")})


# --- G303: Evidence Reconciliation ---


def test_reconcile_json_evidence_full_comparison_and_policy(tmp_path: Path) -> None:
    evidence_path = tmp_path / "holdout.json"
    saved = {
        "rows": 100,
        "labels": {"pos": 20, "neg": 80},
        "scores": {"auc": 0.9123456789, "logloss": 0.25},
        "selection": {"winner": "E01", "active": True},
        "compute_sec": 1.23,
    }
    evidence_path.write_text(json.dumps(saved), encoding="utf-8")
    expected = {
        "rows": 100,
        "labels": {"pos": 20, "neg": 80},
        "scores": {"auc": 0.9123456790, "logloss": 0.25},
        "selection": {"winner": "E01", "active": True},
    }
    policy = ReconciliationPolicy(
        tolerances={"scores.auc": 1e-8},
        unrecomputable=frozenset({"compute_sec"}),
    )
    digest = reconcile_json_evidence(
        evidence_path, expected, expected_sha256=file_sha256(evidence_path), policy=policy
    )
    assert digest == file_sha256(evidence_path)

    # 1 キー欠落
    missing_key = dict(saved)
    del missing_key["rows"]
    evidence_path.write_text(json.dumps(missing_key), encoding="utf-8")
    with pytest.raises(ValueError, match="欠落"):
        reconcile_json_evidence(evidence_path, expected, policy=policy)

    # 未宣言の余剰キー
    extra_key = {**saved, "unverified_extra": 999}
    evidence_path.write_text(json.dumps(extra_key), encoding="utf-8")
    with pytest.raises(ValueError, match="余剰キー"):
        reconcile_json_evidence(evidence_path, expected, policy=policy)

    # 許容差超過
    drifted = {**saved, "scores": {"auc": 0.913, "logloss": 0.25}}
    evidence_path.write_text(json.dumps(drifted), encoding="utf-8")
    with pytest.raises(ValueError, match="許容差"):
        reconcile_json_evidence(evidence_path, expected, policy=policy)

    # bool と int の型混同（True vs 1）を拒否
    bool_int = {**saved, "selection": {"winner": "E01", "active": 1}}
    evidence_path.write_text(json.dumps(bool_int), encoding="utf-8")
    with pytest.raises(ValueError, match="真偽値"):
        reconcile_json_evidence(evidence_path, expected, policy=policy)


# --- G304 / G306: CheckRecorder & Parity ---


def test_check_recorder_failure_persistence_duplicate_and_subject_binding(tmp_path: Path) -> None:
    target = tmp_path / "weights.bin"
    target.write_bytes(b"original-weights")
    binding = RecorderBinding(
        scope="cv",
        competition_dir=tmp_path.resolve().as_posix(),
        run_id="E00",
        token="tok-1",
        source_sha256=_sha_dummy("1"),
        data_hash=_sha_dummy("2"),
    )

    # 失敗・例外を捕捉しても永続記録され assert_clean() が拒否する
    rec = CheckRecorder(binding)
    with pytest.raises(RuntimeError, match="boom"):
        rec.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_paths={"weights": target},
            check=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        )
    # 同じ ID で上書きして PASS にしようとしても拒否される
    with pytest.raises(ValueError, match="重複する検査 ID"):
        rec.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_paths={"weights": target},
            check=lambda: {"ok": True},
        )
    with pytest.raises(ValueError, match="失敗した検査"):
        rec.assert_clean()

    # 空 subject は拒否
    rec_empty = CheckRecorder(binding)
    with pytest.raises(ValueError, match="1 件以上の対象"):
        rec_empty.run("empty", kind="invariant", boundary="prepare", check=lambda: None)
    with pytest.raises(ValueError, match="失敗した検査"):
        rec_empty.assert_clean()

    # 検査後のファイル差し替えを検出
    rec_watch = CheckRecorder(binding)
    rec_watch.run(
        "model_load",
        kind="invariant",
        boundary="model_load",
        subject_paths={"weights": target},
        check=lambda: {"tied": True},
    )
    target.write_bytes(b"tampered-weights")
    with pytest.raises(ValueError, match="検査後に対象ファイルが変更"):
        rec_watch.reverify_watched_paths()

    # 無関係な subject hash による形式的充足を拒否
    rec_fake = CheckRecorder(binding)
    rec_fake.run(
        "custom_inv",
        kind="invariant",
        boundary="feature_build",
        subject_hashes={"unrelated": _sha_dummy("f")},
        check=lambda: {"ok": True},
    )
    with pytest.raises(ValueError, match="結び付いていません"):
        rec_fake.verify_subject_bindings(
            authoritative_digests=frozenset({_sha_dummy("1"), _sha_dummy("2")}),
            published_artifacts={"oof.npy": _sha_dummy("3")},
        )

    # パリティ検証（正常と異常）
    rec_par = CheckRecorder(binding)
    left = np.array([1.0, np.nan, 3.0], dtype=np.float64)
    right = np.array([1.0 + 1e-7, np.nan, 3.0], dtype=np.float64)
    verdict = rec_par.verify_parity(
        "offline_online",
        boundary="feature_build",
        left_label="offline",
        left=left,
        right_label="online",
        right=right,
        subject_hashes={"data_hash": _sha_dummy("2")},
        atol=1e-6,
        equal_nan=True,
    )
    assert verdict.status == "passed"
    assert verdict.details["max_abs_diff"] == pytest.approx(1e-7)

    with pytest.raises(ValueError, match="パリティ違反"):
        rec_par.verify_parity(
            "offline_online_fail",
            boundary="feature_build",
            left_label="offline",
            left=np.array([1.0, 2.0], dtype=np.float64),
            right_label="online",
            right=np.array([1.0, 2.5], dtype=np.float64),
            subject_hashes={"data_hash": _sha_dummy("2")},
            atol=1e-6,
        )
    with pytest.raises(ValueError, match="失敗した検査"):
        rec_par.assert_clean()


# --- G307: PinnedAsset & DerivedAssetStore ---


def test_pinned_asset_and_stage_isolation(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"safe-weights")
    (model_dir / "tokenizer.json").write_text('{"vocab": 10}', encoding="utf-8")
    # 未宣言の別重みファイル（#056 の pytorch_model.bin 混入を再現）
    (model_dir / "pytorch_model.bin").write_bytes(b"unpinned-pickle")

    asset = PinnedAsset(
        name="tiny_lm",
        source_url="https://example.invalid/tiny_lm",
        revision="rev-1",
        files={
            "model.safetensors": file_sha256(model_dir / "model.safetensors"),
            "tokenizer.json": file_sha256(model_dir / "tokenizer.json"),
        },
        hash_origin="upstream_pinned",
    )

    with stage_pinned_files(model_dir, asset) as staged:
        assert sorted(p.name for p in staged.iterdir()) == ["model.safetensors", "tokenizer.json"]

    with pytest.raises(ValueError, match="未宣言ファイル"):
        verify_pinned_asset(model_dir, asset, allow_extra=False)

    (model_dir / "tokenizer.json").write_text('{"vocab": 11}', encoding="utf-8")
    with pytest.raises(ValueError, match="ハッシュが一致しません"):
        verify_pinned_asset(model_dir, asset)


def test_derived_asset_store_atomic_publish_tamper_and_concurrency(tmp_path: Path) -> None:
    # 上位外部資産
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    weights = model_dir / "model.safetensors"
    weights.write_bytes(b"weights-v1")
    asset = PinnedAsset(
        name="lm",
        source_url="https://example.invalid/lm",
        revision="r1",
        files={"model.safetensors": file_sha256(weights)},
        hash_origin="upstream_pinned",
    )

    # D2: SourceSpec を再利用した生成コード契約（ローカル import も自動監査）
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "helper.py").write_text("SCALE = 1.0\n", encoding="utf-8")
    (src_dir / "nll.py").write_text("import helper\n", encoding="utf-8")
    gen_spec = SourceSpec(
        tmp_path, ("src/nll.py", "src/helper.py"), {"max_length": 128}, import_roots=("src",)
    )

    output_contract = ArtifactContract(
        rules={
            "nll.npy": ArraySchema((3,), "float64"),
            "meta.json": JsonSchema(required_keys=("rows",)),
        }
    )
    contract = DerivedAssetContract(
        name="nll_cache",
        schema_version=1,
        input_hashes={"train_texts": _sha_dummy("c")},
        upstream_assets=(asset,),
        generator=gen_spec,
        runtime={"python": "3.12", "device": "cpu"},
        output_contract=output_contract,
    )

    store = DerivedAssetStore()
    cache_dir = tmp_path / "cache"
    calls = 0

    def compute(out_dir: Path) -> None:
        nonlocal calls
        calls += 1
        np.save(out_dir / "nll.npy", np.array([1.0, 2.0, 3.0], dtype=np.float64))
        (out_dir / "meta.json").write_text('{"rows": 3}', encoding="utf-8")

    # 1. 初回生成（キャッシュミス）と 2 回目（キャッシュヒットで再計算しない）
    files_dir, receipt1 = store.get_or_compute(
        cache_dir, contract, upstream_roots={"lm": model_dir}, compute=compute
    )
    assert receipt1["cache_hit"] is False
    assert calls == 1

    files_dir2, receipt2 = store.get_or_compute(
        cache_dir, contract, upstream_roots={"lm": model_dir}, compute=compute
    )
    assert receipt2["cache_hit"] is True
    assert files_dir2 == files_dir
    assert calls == 1  # 高コストな生成処理は再実行されない

    # 2. 生成途中の異常終了でも既存世代と CURRENT が無傷であること
    (src_dir / "helper.py").write_text("SCALE = 2.0\n", encoding="utf-8")

    def failing_compute(out_dir: Path) -> None:
        np.save(out_dir / "nll.npy", np.array([9.0, 9.0, 9.0], dtype=np.float64))
        raise RuntimeError("crash mid-generation")

    with pytest.raises(RuntimeError, match="crash mid-generation"):
        store.get_or_compute(
            cache_dir, contract, upstream_roots={"lm": model_dir}, compute=failing_compute
        )
    # 元の helper に戻すと旧世代のまま正常ヒットする
    (src_dir / "helper.py").write_text("SCALE = 1.0\n", encoding="utf-8")
    _, receipt_after_crash = store.get_or_compute(
        cache_dir, contract, upstream_roots={"lm": model_dir}, compute=compute
    )
    assert receipt_after_crash["cache_hit"] is True
    assert calls == 1

    # 3. 依存ヘルパー変更（生成契約不一致）で新世代へ原子的切替
    (src_dir / "helper.py").write_text("SCALE = 3.0\n", encoding="utf-8")
    files_dir3, receipt3 = store.get_or_compute(
        cache_dir, contract, upstream_roots={"lm": model_dir}, compute=compute
    )
    assert receipt3["cache_hit"] is False
    assert files_dir3 != files_dir
    assert calls == 2

    # 4. キャッシュヒット時の上位原本改変は即拒否
    weights.write_bytes(b"tampered-weights")
    with pytest.raises(ValueError, match="ハッシュが一致しません"):
        store.get_or_compute(cache_dir, contract, upstream_roots={"lm": model_dir}, compute=compute)
    weights.write_bytes(b"weights-v1")

    # 5. 同一生成契約での値ハッシュ不一致は黙って再計算せず即拒否
    np.save(files_dir3 / "nll.npy", np.array([9.0, 2.0, 3.0], dtype=np.float64))
    with pytest.raises(ValueError, match="改ざんまたは破損"):
        store.get_or_compute(cache_dir, contract, upstream_roots={"lm": model_dir}, compute=compute)
    assert calls == 2

    # 6. 不完全公開パターンの全件拒否
    # (a) manifest だけ存在（CURRENT なし）
    c_manifest_only = tmp_path / "c_manifest_only"
    c_manifest_only.mkdir()
    (c_manifest_only / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="CURRENT"):
        store.get_or_compute(
            c_manifest_only, contract, upstream_roots={"lm": model_dir}, compute=compute
        )

    # (b) 派生ファイルだけ存在（CURRENT なし）
    c_files_only = tmp_path / "c_files_only"
    c_files_only.mkdir()
    np.save(c_files_only / "nll.npy", np.array([1.0, 2.0, 3.0], dtype=np.float64))
    with pytest.raises(ValueError, match="CURRENT"):
        store.get_or_compute(
            c_files_only, contract, upstream_roots={"lm": model_dir}, compute=compute
        )

    # (c) CURRENT と manifest.json の世代不一致
    c_gen_mismatch = tmp_path / "c_gen_mismatch"
    gen_dir = c_gen_mismatch / "generations" / "g-aaa"
    (gen_dir / "files").mkdir(parents=True)
    np.save(gen_dir / "files" / "nll.npy", np.array([1.0, 2.0, 3.0], dtype=np.float64))
    (gen_dir / "files" / "meta.json").write_text('{"rows": 3}', encoding="utf-8")
    manifest_p = gen_dir / "manifest.json"
    manifest_p.write_text(
        json.dumps({"generation": "g-bbb", "files": {"nll.npy": _sha_dummy("1")}}),
        encoding="utf-8",
    )
    (c_gen_mismatch / "CURRENT").write_text(
        json.dumps({"generation": "g-aaa", "manifest_sha256": file_sha256(manifest_p)}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="世代 ID"):
        store.get_or_compute(
            c_gen_mismatch, contract, upstream_roots={"lm": model_dir}, compute=compute
        )

    # (d) 生成途中の .tmp-* 残存（強制終了想定）
    c_stray_tmp = tmp_path / "c_stray_tmp"
    (c_stray_tmp / ".tmp-g-partial").mkdir(parents=True)
    with pytest.raises(ValueError, match="一時ディレクトリ"):
        store.get_or_compute(
            c_stray_tmp, contract, upstream_roots={"lm": model_dir}, compute=compute
        )

    # 7. 同時生成の競合テスト（既定 timeout=0 は即拒否、timeout>0 は待機してヒット再利用）
    c_concurrent = tmp_path / "c_concurrent"
    entered = threading.Event()
    release = threading.Event()
    conc_calls = 0

    def slow_compute(out_dir: Path) -> None:
        nonlocal conc_calls
        conc_calls += 1
        entered.set()
        release.wait(timeout=5.0)
        np.save(out_dir / "nll.npy", np.array([1.0, 2.0, 3.0], dtype=np.float64))
        (out_dir / "meta.json").write_text('{"rows": 3}', encoding="utf-8")

    holder: list[dict[str, object]] = []
    t1 = threading.Thread(
        target=lambda: holder.append(
            store.get_or_compute(
                c_concurrent, contract, upstream_roots={"lm": model_dir}, compute=slow_compute
            )[1]
        )
    )
    t1.start()
    assert entered.wait(timeout=5.0)

    # lock_timeout_sec=0.0 は競合を明示拒否
    with pytest.raises(FileExistsError, match="別の処理が生成中"):
        store.get_or_compute(
            c_concurrent, contract, upstream_roots={"lm": model_dir}, compute=compute
        )

    # lock_timeout_sec>0 は先行完了を待ってキャッシュヒットを再利用
    waiting_store = DerivedAssetStore(lock_timeout_sec=5.0)
    waiter_receipt: list[dict[str, object]] = []

    def run_waiter() -> None:
        _, rec = waiting_store.get_or_compute(
            c_concurrent, contract, upstream_roots={"lm": model_dir}, compute=slow_compute
        )
        waiter_receipt.append(rec)

    t2 = threading.Thread(target=run_waiter)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert holder[0]["cache_hit"] is False
    assert waiter_receipt[0]["cache_hit"] is True
    assert conc_calls == 1


# --- G308: Analysis Provenance ---


def test_analysis_manifest_write_and_verify(tmp_path: Path) -> None:
    comp_dir = tmp_path / "comp"
    store = RunStore(comp_dir)
    record = ExperimentRecord(
        competition_id="test",
        run_id="E00",
        metric="mae",
        greater_is_better=False,
        data_version="v1",
        data_hash=_sha_dummy("a"),
        split_version="s1",
        split_hash=_sha_dummy("b"),
        seed=42,
        hypothesis="h",
        changed_one_thing="c",
        model="m",
        code_version="dev",
        fold_scores=[0.1],
        oof_score=0.1,
    )
    with store.reserve("E00") as res:
        run_dir = store.publish(res, record, lambda p: np.save(p / "oof.npy", np.array([1.0, 2.0])))

    code_file = tmp_path / "analyze.py"
    code_file.write_text("print('analyze')\n", encoding="utf-8")
    ext_file = comp_dir / "outputs" / "row_errors.npy"
    ext_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(ext_file, np.array([0.1, 0.2]))

    manifest = AnalysisManifest(
        analysis_id="cohort_audit",
        competition_id="test",
        input_runs={"cv:E00": {"oof.npy": file_sha256(run_dir / "oof.npy")}},
        code_files={"analyze.py": file_sha256(code_file)},
        parameters={"bins": 5},
        results={"overall_mae": 0.15, "n_rows": 2},
        external_outputs={"outputs/row_errors.npy": file_sha256(ext_file)},
    )
    bundle = comp_dir / "analysis" / "cohort_audit.json"
    write_analysis_bundle(bundle, manifest)
    verified = verify_analysis_bundle(
        bundle, cv_store=store, repo_root=tmp_path, external_root=comp_dir
    )
    assert verified == manifest

    # 結果の改ざんを検出
    tampered = json.loads(bundle.read_text(encoding="utf-8"))
    tampered["results"]["overall_mae"] = 0.01
    bundle.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="results_sha256"):
        verify_analysis_bundle(bundle, cv_store=store, repo_root=tmp_path, external_root=comp_dir)
    write_analysis_bundle(bundle, manifest)

    # 分析コード変更を検出
    code_file.write_text("print('changed')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="分析コードのハッシュ"):
        verify_analysis_bundle(bundle, cv_store=store, repo_root=tmp_path, external_root=comp_dir)
    code_file.write_text("print('analyze')\n", encoding="utf-8")

    # 入力 OOF 改ざんを検出
    np.save(run_dir / "oof.npy", np.array([9.0, 9.0]))
    with pytest.raises(ValueError, match="ハッシュ"):
        verify_analysis_bundle(bundle, cv_store=store, repo_root=tmp_path, external_root=comp_dir)


# --- Requirement A: 静的 import 補助検出 ---


def test_imported_top_level_modules_skips_type_checking(tmp_path: Path) -> None:
    (tmp_path / "train.py").write_text(
        "from typing import TYPE_CHECKING\n"
        "import numpy as np\n"
        "if TYPE_CHECKING:\n"
        "    import transformers\n"
        "from safetensors.torch import load_file\n",
        encoding="utf-8",
    )
    mods = imported_top_level_modules(tmp_path, ("train.py",))
    assert "numpy" in mods
    assert "safetensors" in mods
    assert "transformers" not in mods


# --- Phase B.2: 契約強化テスト（P1-1, P2-1, P2-2, P2-3, P2-5, P2-7） ---


def test_p1_1_check_recorder_rejects_kind_boundary_parity_spoof_and_structural_collision(
    tmp_path: Path,
) -> None:
    sample = tmp_path / "weights.bin"
    sample.write_bytes(b"weights")
    dh = _sha_dummy("a")

    # run() で kind="parity" や export_reload を偽装不可
    rec = CheckRecorder()
    with pytest.raises(ValueError, match="verify_parity"):
        rec.run(
            "execution_path_parity",
            kind="parity",
            boundary="feature_build",
            subject_hashes={"d": dh},
            check=lambda: {"fake": True},
        )
    assert len(rec.failures) == 1

    rec2 = CheckRecorder()
    with pytest.raises(ValueError, match="export_reload"):
        rec2.run(
            "export_reload",
            kind="invariant",
            boundary="export_reload",
            subject_paths={"weights": sample},
            check=lambda: {"fake": True},
        )

    # 構造的必須検査 ID との衝突を拒否
    for structural_name in (
        "artifact_schema",
        "oof_schema",
        "dependency_contract",
        "evidence_reconciliation",
    ):
        rec_s = CheckRecorder()
        with pytest.raises(ValueError, match="衝突"):
            rec_s.run(
                structural_name,
                kind="invariant",
                boundary="prepare",
                subject_hashes={"d": dh},
                check=lambda: {},
            )

    # 標準検査の kind / boundary 不一致を拒否
    rec3 = CheckRecorder()
    with pytest.raises(ValueError, match="boundary"):
        rec3.run(
            "model_load",
            kind="invariant",
            boundary="prepare",
            subject_paths={"weights": sample},
            check=lambda: {},
        )
    rec4 = CheckRecorder()
    with pytest.raises(ValueError, match="kind"):
        rec4.run(
            "model_load",
            kind="asset",
            boundary="model_load",
            subject_paths={"weights": sample},
            check=lambda: {},
        )
    rec5 = CheckRecorder()
    with pytest.raises(ValueError, match="boundary"):
        rec5.run(
            "pre_postprocess",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"d": dh},
            check=lambda: {},
        )
    rec6 = CheckRecorder()
    with pytest.raises(ValueError, match="boundary"):
        rec6.verify_parity(
            "export_reload",
            boundary="prepare",
            left_label="a",
            left=np.array([1.0]),
            right_label="b",
            right=np.array([1.0]),
            subject_paths={"weights": sample},
        )

    # 正常な verify_parity は比較実体ハッシュ（left_sha256 / right_sha256）と execution_mode を封印
    rec_ok = CheckRecorder()
    arr = np.array([1.0, 2.0], dtype=np.float64)
    verdict = rec_ok.verify_parity(
        "execution_path_parity",
        boundary="feature_build",
        left_label="local",
        left=arr,
        right_label="notebook",
        right=arr.copy(),
        subject_hashes={"d": dh},
    )
    assert verdict.execution_mode == "parity"
    assert verdict.details["left_sha256"] == array_sha256(arr)
    assert verdict.details["right_sha256"] == array_sha256(arr)


def test_p2_1_derived_asset_contract_snapshot_includes_full_output_schema_and_validator(
    tmp_path: Path,
) -> None:
    gen_file = tmp_path / "gen.py"
    gen_file.write_text("X = 1\n", encoding="utf-8")
    gen_spec = SourceSpec(tmp_path, ("gen.py",), {"ver": 1})

    def _make_contract(out: ArtifactContract) -> DerivedAssetContract:
        return DerivedAssetContract(
            name="features",
            schema_version=1,
            input_hashes={"raw": _sha_dummy("a")},
            upstream_assets=(),
            generator=gen_spec,
            runtime={"python": "3.12"},
            output_contract=out,
        )

    base = _make_contract(
        ArtifactContract(
            rules={
                "feat.npy": ArraySchema(
                    (4, 2), "float64", finite="all", min_value=0.0, max_value=1.0
                )
            }
        )
    )
    _, base_sha = base.snapshot()

    # 同一ファイル名でも dtype / shape / finite / 値域 / validator 契約が変われば別指紋になる
    variants = [
        ArtifactContract(
            rules={
                "feat.npy": ArraySchema(
                    (4, 2), "float32", finite="all", min_value=0.0, max_value=1.0
                )
            }
        ),
        ArtifactContract(
            rules={
                "feat.npy": ArraySchema(
                    (4, 3), "float64", finite="all", min_value=0.0, max_value=1.0
                )
            }
        ),
        ArtifactContract(
            rules={
                "feat.npy": ArraySchema(
                    (4, 2), "float64", finite="allow_nan", min_value=0.0, max_value=1.0
                )
            }
        ),
        ArtifactContract(
            rules={
                "feat.npy": ArraySchema(
                    (4, 2), "float64", finite="all", min_value=0.0, max_value=2.0
                )
            }
        ),
        ArtifactContract(
            rules={
                "feat.npy": ValidatorContract(
                    validator_id="custom_v1",
                    source=_test_contract_source(),
                    settings={"strict": True},
                    validate=_validate_named_file,
                )
            }
        ),
        ArtifactContract(
            rules={
                "feat.npy": ValidatorContract(
                    validator_id="custom_v1",
                    source=_test_contract_source(),
                    settings={"strict": False},
                    validate=_validate_named_file,
                )
            }
        ),
    ]
    hashes = {base_sha}
    for out in variants:
        _, variant_sha = _make_contract(out).snapshot()
        assert variant_sha not in hashes
        hashes.add(variant_sha)


def test_p2_2_derived_asset_store_rejects_mid_compute_mutations_and_preserves_prior_generation(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    weights = model_dir / "model.bin"
    weights.write_bytes(b"v1-weights")
    pinned = PinnedAsset(
        name="base_model",
        source_url="https://example.invalid/m",
        revision="r1",
        files={"model.bin": file_sha256(weights)},
        hash_origin="upstream_pinned",
    )
    gen_file = tmp_path / "gen.py"
    gen_file.write_text("SCALE = 1\n", encoding="utf-8")

    mutable_settings: dict[str, object] = {"scale": 1}

    class _DynamicGenSpec:
        def snapshot(self) -> str:
            return SourceSpec(tmp_path, ("gen.py",), dict(mutable_settings)).snapshot()

    contract = DerivedAssetContract(
        name="nll",
        schema_version=1,
        input_hashes={"train": _sha_dummy("c")},
        upstream_assets=(pinned,),
        generator=_DynamicGenSpec(),
        runtime={"python": "3.12"},
        output_contract=ArtifactContract(rules={"scores.npy": ArraySchema((2,), "float64")}),
    )
    cache_dir = tmp_path / "cache"
    store = DerivedAssetStore()

    # まず正常世代を 1 件公開してベースラインを作る
    good_dir, good_receipt = store.get_or_compute(
        cache_dir,
        contract,
        upstream_roots={"base_model": model_dir},
        compute=lambda out: np.save(out / "scores.npy", np.array([1.0, 2.0], dtype=np.float64)),
    )
    prior_current = (cache_dir / "CURRENT").read_bytes()
    prior_gens = sorted(p.name for p in (cache_dir / "generations").iterdir())
    assert good_receipt["cache_hit"] is False

    # 別世代を作るための新契約（schema_version=2）を用意し、生成途中で 3 パターンの改変を起こす
    contract_v2 = DerivedAssetContract(
        name="nll",
        schema_version=2,
        input_hashes={"train": _sha_dummy("c")},
        upstream_assets=(pinned,),
        generator=_DynamicGenSpec(),
        runtime={"python": "3.12"},
        output_contract=ArtifactContract(rules={"scores.npy": ArraySchema((2,), "float64")}),
    )

    # 1. 生成中に上位モデル資産を変更
    def _mutate_upstream(out: Path) -> None:
        weights.write_bytes(b"tampered-mid-compute")
        np.save(out / "scores.npy", np.array([3.0, 4.0], dtype=np.float64))

    with pytest.raises(ValueError, match="ファイルハッシュが一致しません"):
        store.get_or_compute(
            cache_dir,
            contract_v2,
            upstream_roots={"base_model": model_dir},
            compute=_mutate_upstream,
        )
    weights.write_bytes(b"v1-weights")
    assert (cache_dir / "CURRENT").read_bytes() == prior_current
    assert sorted(p.name for p in (cache_dir / "generations").iterdir()) == prior_gens

    # 2. 生成中に生成コードを変更
    def _mutate_code(out: Path) -> None:
        gen_file.write_text("SCALE = 999\n", encoding="utf-8")
        np.save(out / "scores.npy", np.array([3.0, 4.0], dtype=np.float64))

    with pytest.raises(ValueError, match="生成中に"):
        store.get_or_compute(
            cache_dir,
            contract_v2,
            upstream_roots={"base_model": model_dir},
            compute=_mutate_code,
        )
    gen_file.write_text("SCALE = 1\n", encoding="utf-8")
    assert (cache_dir / "CURRENT").read_bytes() == prior_current
    assert sorted(p.name for p in (cache_dir / "generations").iterdir()) == prior_gens

    # 3. 生成中に設定を変更
    def _mutate_settings(out: Path) -> None:
        mutable_settings["scale"] = 999
        np.save(out / "scores.npy", np.array([3.0, 4.0], dtype=np.float64))

    with pytest.raises(ValueError, match="生成中に"):
        store.get_or_compute(
            cache_dir,
            contract_v2,
            upstream_roots={"base_model": model_dir},
            compute=_mutate_settings,
        )
    mutable_settings["scale"] = 1
    assert (cache_dir / "CURRENT").read_bytes() == prior_current
    assert sorted(p.name for p in (cache_dir / "generations").iterdir()) == prior_gens

    # 4. 生成中に出力契約（カスタム validator 設定）を変更
    mutable_validator_cfg: dict[str, object] = {"strict": True}
    contract_v3 = DerivedAssetContract(
        name="nll",
        schema_version=3,
        input_hashes={"train": _sha_dummy("c")},
        upstream_assets=(pinned,),
        generator=_DynamicGenSpec(),
        runtime={"python": "3.12"},
        output_contract=ArtifactContract(
            rules={
                "scores.npy": ValidatorContract(
                    validator_id="scores_v1",
                    source=_test_contract_source(),
                    settings=mutable_validator_cfg,
                    validate=_validate_named_file,
                )
            }
        ),
    )

    def _mutate_output_contract(out: Path) -> None:
        mutable_validator_cfg["strict"] = False
        np.save(out / "scores.npy", np.array([3.0, 4.0], dtype=np.float64))

    with pytest.raises(ValueError, match="生成中に"):
        store.get_or_compute(
            cache_dir,
            contract_v3,
            upstream_roots={"base_model": model_dir},
            compute=_mutate_output_contract,
        )
    assert (cache_dir / "CURRENT").read_bytes() == prior_current
    assert sorted(p.name for p in (cache_dir / "generations").iterdir()) == prior_gens

    # 異常対照後も、以前の正常世代が破損せず検証通過すること
    verified_dir, verified_receipt = store.verify_cached(
        cache_dir, contract, upstream_roots={"base_model": model_dir}
    )
    assert verified_dir == good_dir
    assert verified_receipt["generation"] == good_receipt["generation"]


def test_p2_3_analysis_bundle_distinguishes_identity_and_reproduced(tmp_path: Path) -> None:
    comp_dir = tmp_path / "comp"
    store = RunStore(comp_dir)
    record = ExperimentRecord(
        competition_id="test",
        run_id="E00",
        metric="mae",
        greater_is_better=False,
        data_version="v1",
        data_hash=_sha_dummy("a"),
        split_version="s1",
        split_hash=_sha_dummy("b"),
        seed=42,
        hypothesis="h",
        changed_one_thing="c",
        model="m",
        code_version="dev",
        fold_scores=[0.1],
        oof_score=0.1,
    )
    with store.reserve("E00") as res:
        run_dir = store.publish(res, record, lambda p: np.save(p / "oof.npy", np.array([1.0, 3.0])))

    code_file = tmp_path / "analyze.py"
    code_file.write_text("print('ok')\n", encoding="utf-8")

    # 誤った results と、それに対応する正しい results_sha256 を保存するケース
    wrong_manifest = AnalysisManifest(
        analysis_id="wrong_agg",
        competition_id="test",
        input_runs={"cv:E00": {"oof.npy": file_sha256(run_dir / "oof.npy")}},
        code_files={"analyze.py": file_sha256(code_file)},
        parameters={},
        results={"mean": 999.0, "count": 2},
    )
    wrong_bundle = comp_dir / "analysis" / "wrong.json"
    write_analysis_bundle(wrong_bundle, wrong_manifest)

    def _recompute(m: AnalysisManifest) -> dict[str, object]:
        _ = m
        arr = np.asarray(
            np.load(store.artifact_path("E00", "oof.npy"), allow_pickle=False), dtype=np.float64
        )
        return {"mean": float(np.mean(arr)), "count": int(arr.size)}

    # 同一性検証だけは通るが、未検証範囲に results_recomputation が明示される
    rep_id = audit_analysis_bundle(wrong_bundle, cv_store=store, repo_root=tmp_path)
    assert rep_id.level == "analysis_identity"
    assert "results_recomputation" in rep_id.unverified_aspects

    # recompute なしで analysis_reproduced を要求すると拒否
    with pytest.raises(ValueError, match="analysis_reproduced"):
        audit_analysis_bundle(
            wrong_bundle,
            cv_store=store,
            repo_root=tmp_path,
            require_level="analysis_reproduced",
        )

    # recompute 付きでは誤った results（results_sha256 は整合していても）を拒否
    with pytest.raises(ValueError, match="不一致"):
        audit_analysis_bundle(
            wrong_bundle,
            cv_store=store,
            repo_root=tmp_path,
            recompute=_recompute,
            require_level="analysis_reproduced",
        )

    # 正しい results なら analysis_reproduced に到達
    good_manifest = AnalysisManifest(
        analysis_id="good_agg",
        competition_id="test",
        input_runs={"cv:E00": {"oof.npy": file_sha256(run_dir / "oof.npy")}},
        code_files={"analyze.py": file_sha256(code_file)},
        parameters={},
        results={"mean": 2.0, "count": 2},
    )
    good_bundle = comp_dir / "analysis" / "good.json"
    write_analysis_bundle(good_bundle, good_manifest)
    rep_repro = audit_analysis_bundle(
        good_bundle,
        cv_store=store,
        repo_root=tmp_path,
        recompute=_recompute,
        require_level="analysis_reproduced",
    )
    assert rep_repro.level == "analysis_reproduced"
    assert rep_repro.unverified_aspects == ()


def test_p2_5_verify_parity_strict_int64_uint64_bool_complex_string_and_unsupported_dtype() -> None:
    dh = _sha_dummy("a")

    # 2^53 を超える int64 / uint64 の 1 差を厳密検出（float64 丸めによる見逃しを防止）
    rec_i64 = CheckRecorder()
    with pytest.raises(ValueError, match="整数配列が厳密一致しません"):
        rec_i64.verify_parity(
            "int64_parity",
            boundary="feature_build",
            left_label="l",
            left=np.array([1 << 53], dtype=np.int64),
            right_label="r",
            right=np.array([(1 << 53) + 1], dtype=np.int64),
            subject_hashes={"d": dh},
        )

    rec_u64 = CheckRecorder()
    with pytest.raises(ValueError, match="整数配列が厳密一致しません"):
        rec_u64.verify_parity(
            "uint64_parity",
            boundary="feature_build",
            left_label="l",
            left=np.array([1 << 63], dtype=np.uint64),
            right_label="r",
            right=np.array([(1 << 63) + 1], dtype=np.uint64),
            subject_hashes={"d": dh},
        )

    # 一致する int64 / uint64 は通過
    rec_ok = CheckRecorder()
    rec_ok.verify_parity(
        "int64_ok",
        boundary="feature_build",
        left_label="l",
        left=np.array([(1 << 53) + 1], dtype=np.int64),
        right_label="r",
        right=np.array([(1 << 53) + 1], dtype=np.int64),
        subject_hashes={"d": dh},
    )
    rec_ok.verify_parity(
        "uint64_ok",
        boundary="feature_build",
        left_label="l",
        left=np.array([(1 << 63) + 1], dtype=np.uint64),
        right_label="r",
        right=np.array([(1 << 63) + 1], dtype=np.uint64),
        subject_hashes={"d": dh},
    )

    # bool は非ゼロ許容差を拒否
    rec_bool = CheckRecorder()
    with pytest.raises(ValueError, match="bool"):
        rec_bool.verify_parity(
            "bool_tol",
            boundary="feature_build",
            left_label="l",
            left=np.array([True, False]),
            right_label="r",
            right=np.array([True, False]),
            subject_hashes={"d": dh},
            atol=1e-3,
        )

    # complex128 は虚部の誤差も含めて正確な複素絶対値誤差を判定
    rec_cplx_fail = CheckRecorder()
    with pytest.raises(ValueError, match="複素配列パリティ違反"):
        rec_cplx_fail.verify_parity(
            "cplx_fail",
            boundary="feature_build",
            left_label="l",
            left=np.array([1.0 + 0.0j], dtype=np.complex128),
            right_label="r",
            right=np.array([1.0 + 1e-3j], dtype=np.complex128),
            subject_hashes={"d": dh},
            atol=1e-4,
        )
    v_cplx = rec_ok.verify_parity(
        "cplx_ok",
        boundary="feature_build",
        left_label="l",
        left=np.array([1.0 + 0.0j], dtype=np.complex128),
        right_label="r",
        right=np.array([1.0 + 1e-3j], dtype=np.complex128),
        subject_hashes={"d": dh},
        atol=1e-2,
    )
    max_diff_obj = v_cplx.details["max_abs_diff"]
    assert isinstance(max_diff_obj, (int, float))
    assert np.isclose(float(max_diff_obj), 1e-3)

    # 固定長文字列配列（U）は厳密一致のみ許可
    rec_ok.verify_parity(
        "str_ok",
        boundary="feature_build",
        left_label="l",
        left=np.array(["a", "b"]),
        right_label="r",
        right=np.array(["a", "b"]),
        subject_hashes={"d": dh},
    )
    rec_str_tol = CheckRecorder()
    with pytest.raises(ValueError, match="文字列配列"):
        rec_str_tol.verify_parity(
            "str_tol",
            boundary="feature_build",
            left_label="l",
            left=np.array(["a"]),
            right_label="r",
            right=np.array(["a"]),
            subject_hashes={"d": dh},
            atol=1e-3,
        )

    # 未対応 dtype（object）は暗黙近似せず明示拒否
    rec_obj = CheckRecorder()
    with pytest.raises(ValueError, match="未対応 dtype"):
        rec_obj.verify_parity(
            "obj_parity",
            boundary="feature_build",
            left_label="l",
            left=np.array([{"a": 1}], dtype=object),
            right_label="r",
            right=np.array([{"a": 1}], dtype=object),
            subject_hashes={"d": dh},
        )


def test_p2_7_reconcile_json_evidence_exact_large_integers_and_int_float_rules(
    tmp_path: Path,
) -> None:
    jp = tmp_path / "big.json"
    jp.write_text(json.dumps({"big": 1 << 53}), encoding="utf-8")

    # 2^53 と 2^53 + 1 の差 1 を厳密に検出（float 変換しない）
    with pytest.raises(ValueError, match="整数が一致しません"):
        reconcile_json_evidence(jp, {"big": (1 << 53) + 1})
    assert reconcile_json_evidence(jp, {"big": 1 << 53}) == file_sha256(jp)

    # 既定では int と float の型混同を拒否
    jp2 = tmp_path / "mixed.json"
    jp2.write_text(json.dumps({"v": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="型が一致しません"):
        reconcile_json_evidence(jp2, {"v": 1.0})

    # allow_int_float=True を明示した場合のみ許容（ただし 2^53+1 vs float(2^53) は依然厳密拒否）
    reconcile_json_evidence(jp2, {"v": 1.0}, policy=ReconciliationPolicy(allow_int_float=True))
    reconcile_json_evidence(
        jp,
        {"big": float(1 << 53)},
        policy=ReconciliationPolicy(allow_int_float=True),
    )
    jp_big1 = tmp_path / "big1.json"
    jp_big1.write_text(json.dumps({"big": (1 << 53) + 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        reconcile_json_evidence(
            jp_big1,
            {"big": float(1 << 53)},
            policy=ReconciliationPolicy(allow_int_float=True),
        )

    # ReconcilerContract の指紋が settings や policy の変更を識別すること
    r1 = ReconcilerContract(
        reconciler_id="rec_a",
        source=_test_contract_source(),
        build_expected=_reconcile_empty,
        settings={"k": 1},
    )
    r2 = ReconcilerContract(
        reconciler_id="rec_a",
        source=_test_contract_source(),
        build_expected=_reconcile_empty,
        settings={"k": 2},
    )
    assert r1.snapshot() != r2.snapshot()


# --- Phase B.3: P1-1 / P2-1 契約検証テスト ---


def _load_temp_module(module_name: str, file_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(module_name, None)
    return mod


def test_b3_p1_1_validator_and_reconciler_effective_contract_and_cross_process(
    tmp_path: Path,
) -> None:
    helper_py = tmp_path / "helper_dep.py"
    helper_py.write_text("FACTOR = 1\n", encoding="utf-8")
    validators_py = tmp_path / "my_validators.py"
    validators_py.write_text(
        "from pathlib import Path\n"
        "import helper_dep\n"
        "from kumite.provenance import file_sha256\n\n"
        "def val_a(path: Path, thresh: float = 1.0, *, mode: str = 'strict') -> dict[str, str]:\n"
        "    _ = (thresh, mode, helper_dep.FACTOR)\n"
        "    return {path.name: file_sha256(path)}\n\n"
        "def val_b(path: Path, thresh: float = 1.0, *, mode: str = 'strict') -> dict[str, str]:\n"
        "    _ = (thresh, mode, helper_dep.FACTOR)\n"
        "    return {path.name: file_sha256(path)}\n\n"
        "def rec_a(directory: Path, scale: int = 1) -> dict[str, object]:\n"
        "    return {'scale': scale * helper_dep.FACTOR, 'dir': directory.name}\n\n"
        "def rec_b(directory: Path, scale: int = 1) -> dict[str, object]:\n"
        "    return {'scale': scale * helper_dep.FACTOR, 'dir': directory.name}\n",
        encoding="utf-8",
    )

    sys.path.insert(0, str(tmp_path))
    try:
        mod = _load_temp_module("b3_val_mod_1", validators_py)
        val_a = mod.val_a
        val_b = mod.val_b
        rec_a = mod.rec_a
        rec_b = mod.rec_b

        # 依存ソース helper_dep.py を SourceSpec から漏らすと静的 import 監査で拒否
        incomplete_source = SourceSpec(tmp_path, ("my_validators.py",), {})
        with pytest.raises(ValueError, match="import"):
            ValidatorContract(validator_id="v1", source=incomplete_source, validate=val_a)

        # 正常対照: 定義ファイル + 依存モジュールを含めた SourceSpec で決定的指紋を構築
        source = SourceSpec(tmp_path, ("my_validators.py", "helper_dep.py"), {"env": "test"})
        vc_a = ValidatorContract(
            validator_id="v1", source=source, validate=val_a, settings={"limit": 10}
        )
        rc_a = ReconcilerContract(
            reconciler_id="r1", source=source, build_expected=rec_a, settings={"ver": 1}
        )
        sha_vc_a = canonical_sha256(vc_a.snapshot())
        sha_rc_a = canonical_sha256(rc_a.snapshot())

        # 異常対照 1: 同じ validator_id / reconciler_id・同じ SourceSpec で実際の検証器だけ差し替え -> 指紋変化
        vc_b = ValidatorContract(
            validator_id="v1", source=source, validate=val_b, settings={"limit": 10}
        )
        rc_b = ReconcilerContract(
            reconciler_id="r1", source=source, build_expected=rec_b, settings={"ver": 1}
        )
        assert canonical_sha256(vc_b.snapshot()) != sha_vc_a
        assert canonical_sha256(rc_b.snapshot()) != sha_rc_a

        # 異常対照 2a: 実効設定（settings）を変更 -> 指紋変化
        vc_cfg = ValidatorContract(
            validator_id="v1", source=source, validate=val_a, settings={"limit": 20}
        )
        rc_cfg = ReconcilerContract(
            reconciler_id="r1", source=source, build_expected=rec_a, settings={"ver": 2}
        )
        assert canonical_sha256(vc_cfg.snapshot()) != sha_vc_a
        assert canonical_sha256(rc_cfg.snapshot()) != sha_rc_a

        # 異常対照 2b: デフォルト引数（位置・キーワード）を変更 -> 指紋変化
        validators_py.write_text(
            validators_py.read_text(encoding="utf-8").replace(
                "thresh: float = 1.0", "thresh: float = 9.0"
            ),
            encoding="utf-8",
        )
        mod_def = _load_temp_module("b3_val_mod_def", validators_py)
        vc_def = ValidatorContract(
            validator_id="v1", source=source, validate=mod_def.val_a, settings={"limit": 10}
        )
        assert canonical_sha256(vc_def.snapshot()) != sha_vc_a
        # 元に戻して kwdefault 変更も確認
        validators_py.write_text(
            validators_py.read_text(encoding="utf-8").replace(
                "thresh: float = 9.0", "thresh: float = 1.0"
            ),
            encoding="utf-8",
        )
        validators_py.write_text(
            validators_py.read_text(encoding="utf-8").replace(
                "mode: str = 'strict'", "mode: str = 'loose'"
            ),
            encoding="utf-8",
        )
        mod_kw = _load_temp_module("b3_val_mod_kw", validators_py)
        vc_kw = ValidatorContract(
            validator_id="v1", source=source, validate=mod_kw.val_a, settings={"limit": 10}
        )
        assert canonical_sha256(vc_kw.snapshot()) != sha_vc_a
        # 元に戻す
        validators_py.write_text(
            validators_py.read_text(encoding="utf-8").replace(
                "mode: str = 'loose'", "mode: str = 'strict'"
            ),
            encoding="utf-8",
        )
        mod_restored = _load_temp_module("b3_val_mod_restored", validators_py)
        assert (
            canonical_sha256(
                ValidatorContract(
                    validator_id="v1",
                    source=source,
                    validate=mod_restored.val_a,
                    settings={"limit": 10},
                ).snapshot()
            )
            == sha_vc_a
        )

        # 異常対照 3: 依存ソース（helper_dep.py）を変更 -> 検証器本体を変えなくても指紋変化
        helper_py.write_text("FACTOR = 2\n", encoding="utf-8")
        assert canonical_sha256(vc_a.snapshot()) != sha_vc_a
        assert canonical_sha256(rc_a.snapshot()) != sha_rc_a
        helper_py.write_text("FACTOR = 1\n", encoding="utf-8")
        assert canonical_sha256(vc_a.snapshot()) == sha_vc_a
        assert canonical_sha256(rc_a.snapshot()) == sha_rc_a

        # 異常対照 4: 別プロセスで同一の固定契約を構築 -> 決定的に同一指紋
        child_script = (
            "import importlib.util, json, sys\n"
            "from pathlib import Path\n"
            "from kumite.contracts import ReconcilerContract, ValidatorContract, canonical_sha256\n"
            "from kumite.quality_gates import SourceSpec\n"
            f"root = Path({str(tmp_path)!r})\n"
            "sys.path.insert(0, str(root))\n"
            "spec = importlib.util.spec_from_file_location('proc_mod', root / 'my_validators.py')\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "source = SourceSpec(root, ('my_validators.py', 'helper_dep.py'), {'env': 'test'})\n"
            "vc = ValidatorContract(validator_id='v1', source=source, validate=mod.val_a, settings={'limit': 10})\n"
            "rc = ReconcilerContract(reconciler_id='r1', source=source, build_expected=mod.rec_a, settings={'ver': 1})\n"
            "print(json.dumps({'vc': canonical_sha256(vc.snapshot()), 'rc': canonical_sha256(rc.snapshot())}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", child_script],
            check=True,
            capture_output=True,
            text=True,
        )
        child_out = json.loads(proc.stdout.strip())
        assert child_out["vc"] == sha_vc_a
        assert child_out["rc"] == sha_rc_a

        # 異常対照 5: 追跡不能な動的 callable（lambda・ローカル関数・クロージャ・callable instance・partial・未ラップ関数）を拒否
        captured = 42

        def _local_closure(path: Path) -> dict[str, str]:
            return {f"{path.name}_{captured}": file_sha256(path)}

        class _StatefulCallable:
            def __init__(self, flag: bool) -> None:
                self.flag = flag

            def __call__(self, path: Path) -> Mapping[str, str]:
                return {path.name: file_sha256(path)}

        with pytest.raises(ValueError, match="lambda"):
            ValidatorContract(
                validator_id="bad_lam",
                source=source,
                validate=lambda p: {p.name: file_sha256(p)},
            )
        with pytest.raises(ValueError, match="ローカル関数"):
            ValidatorContract(validator_id="bad_local", source=source, validate=_local_closure)
        with pytest.raises(ValueError, match="モジュールトップレベル"):
            ValidatorContract(
                validator_id="bad_inst", source=source, validate=_StatefulCallable(True)
            )
        with pytest.raises(ValueError, match="モジュールトップレベル"):
            ValidatorContract(
                validator_id="bad_partial",
                source=source,
                validate=functools.partial(val_a, thresh=2.0),
            )
        # 定義ファイルが SourceSpec に含まれていない関数を拒否
        other_source = SourceSpec(tmp_path, ("helper_dep.py",), {})
        with pytest.raises(ValueError, match="定義ファイル"):
            ValidatorContract(validator_id="wrong_src", source=other_source, validate=val_a)
        # ArtifactContract.snapshot / TableSchema.snapshot / reconciler_contracts_snapshot は未ラップ関数を拒否
        with pytest.raises(ValueError, match="ValidatorContract"):
            ArtifactContract(rules={"a.bin": val_a}).snapshot()
        with pytest.raises(ValueError, match="ValidatorContract"):
            TableSchema(columns=("id",), custom_validator=val_a).snapshot()
        with pytest.raises(ValueError, match="ReconcilerContract"):
            reconciler_contracts_snapshot({"m.json": rec_a})
    finally:
        sys.path.remove(str(tmp_path))


def test_b3_p2_1_analysis_manifest_forbids_unrecomputable_and_distinguishes_external_outputs(
    tmp_path: Path,
) -> None:
    comp = tmp_path / "comp"
    comp.mkdir()
    cv_store = RunStore(comp)
    with cv_store.reserve("E00") as res:
        cv_store.publish(
            res,
            ExperimentRecord(
                competition_id="comp",
                run_id="E00",
                metric="rmse",
                greater_is_better=False,
                data_version="v1",
                data_hash=_sha_dummy("a"),
                split_version="v1",
                split_hash=_sha_dummy("b"),
                seed=42,
                hypothesis="h",
                changed_one_thing="c",
                model="m",
                code_version="abc",
                fold_scores=[0.5],
                oof_score=0.5,
            ),
            lambda out: np.save(out / "oof.npy", np.array([1.0, 2.0], dtype=np.float64)),
        )
    oof_sha = cv_store.record("E00").artifacts["oof.npy"]
    code = comp / "analyze.py"
    code.write_text("VALUE = 1\n", encoding="utf-8")
    ext_file = comp / "outputs" / "summary.npy"
    ext_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(ext_file, np.array([3.0], dtype=np.float64))

    # 1. external_outputs あり・unrecomputable あり -> analysis_reproduced を拒否し、未検証項目を明記
    manifest_with_ext = AnalysisManifest(
        analysis_id="a1",
        competition_id="comp",
        input_runs={"E00": {"oof.npy": oof_sha}},
        code_files={"analyze.py": file_sha256(code)},
        parameters={"k": 1},
        results={"mean": 1.5, "skipped_metric": 99.0},
        external_outputs={"outputs/summary.npy": file_sha256(ext_file)},
    )
    bundle_ext = comp / "analysis_ext.json"
    write_analysis_bundle(bundle_ext, manifest_with_ext)

    partial_policy = ReconciliationPolicy(unrecomputable=frozenset({"skipped_metric"}))
    with pytest.raises(ValueError, match="unrecomputable"):
        audit_analysis_bundle(
            bundle_ext,
            cv_store=cv_store,
            repo_root=comp,
            external_root=comp,
            recompute=lambda _m: {"mean": 1.5},
            policy=partial_policy,
            require_level="analysis_reproduced",
        )

    partial_rep = audit_analysis_bundle(
        bundle_ext,
        cv_store=cv_store,
        repo_root=comp,
        external_root=comp,
        recompute=lambda _m: {"mean": 1.5},
        policy=partial_policy,
        require_level="analysis_identity",
    )
    assert partial_rep.level == "analysis_identity"
    assert "results_recomputation_partial" in partial_rep.verified_checks
    assert "external_outputs_hash" in partial_rep.verified_checks
    assert "unrecomputable_results:skipped_metric" in partial_rep.unverified_aspects
    assert "external_outputs_recomputation" in partial_rep.unverified_aspects

    # 2. 全 results を再生成・external_outputs はハッシュ照合のみ -> 外部出力の未再生成を明記して区別
    repro_with_ext = audit_analysis_bundle(
        bundle_ext,
        cv_store=cv_store,
        repo_root=comp,
        external_root=comp,
        recompute=lambda _m: {"mean": 1.5, "skipped_metric": 99.0},
        require_level="analysis_reproduced",
    )
    assert repro_with_ext.level == "analysis_reproduced"
    assert "results_recomputation" in repro_with_ext.verified_checks
    assert "external_outputs_hash" in repro_with_ext.verified_checks
    assert repro_with_ext.unverified_aspects == ("external_outputs_recomputation",)

    # 3. 正常対照: external_outputs なし・unrecomputable なしで全 results 再生成 -> unverified_aspects == ()
    manifest_pure = AnalysisManifest(
        analysis_id="a2",
        competition_id="comp",
        input_runs={"E00": {"oof.npy": oof_sha}},
        code_files={"analyze.py": file_sha256(code)},
        parameters={"k": 1},
        results={"mean": 1.5},
    )
    bundle_pure = comp / "analysis_pure.json"
    write_analysis_bundle(bundle_pure, manifest_pure)
    pure_rep = audit_analysis_bundle(
        bundle_pure,
        cv_store=cv_store,
        repo_root=comp,
        recompute=lambda _m: {"mean": 1.5},
        require_level="analysis_reproduced",
    )
    assert pure_rep.level == "analysis_reproduced"
    assert pure_rep.unverified_aspects == ()


def _top_level_validator_with_context(
    path: Path,
    *,
    settings: Mapping[str, object],
    input_paths: Mapping[str, Path],
) -> Mapping[str, str]:
    expected_rows = settings["rows"]
    assert isinstance(expected_rows, int)
    ref_bytes = input_paths["reference"].read_bytes()
    actual = path.read_bytes()
    if len(actual) != expected_rows or actual != ref_bytes:
        raise ValueError("validator mismatch")
    return {"checked": file_sha256(path), "ref": file_sha256(input_paths["reference"])}


def _top_level_reconciler_with_context(
    directory: Path,
    *,
    settings: Mapping[str, object],
    input_paths: Mapping[str, Path],
) -> Mapping[str, object]:
    return {
        "tag": settings["tag"],
        "artifact_sha": file_sha256(directory / "payload.bin"),
        "ref_sha": file_sha256(input_paths["reference"]),
    }


def test_validator_and_reconciler_contract_settings_and_input_paths(tmp_path: Path) -> None:
    """Phase C 最小修正: トップレベル関数が封印された settings と input_paths を受け取り、パス非依存に決定的な指紋になる。"""
    from kumite.contracts import ReconcilerContract, ValidatorContract
    from kumite.quality_gates import SourceSpec

    src = SourceSpec(root=Path(__file__).parent, files=(Path(__file__).name,), settings={})
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    ref_a = dir_a / "ref.bin"
    ref_b = dir_b / "ref.bin"
    ref_a.write_bytes(b"hello")
    ref_b.write_bytes(b"hello")
    payload = dir_a / "payload.bin"
    payload.write_bytes(b"hello")

    vc_a = ValidatorContract(
        validator_id="ctx_val",
        source=src,
        validate=_top_level_validator_with_context,
        settings={"rows": 5},
        input_paths={"reference": ref_a},
    )
    vc_b = ValidatorContract(
        validator_id="ctx_val",
        source=src,
        validate=_top_level_validator_with_context,
        settings={"rows": 5},
        input_paths={"reference": ref_b},
    )
    # 異なる絶対パスでもファイル内容が同一なら snapshot と契約ハッシュが完全一致する
    assert vc_a.snapshot() == vc_b.snapshot()
    assert canonical_sha256(vc_a.snapshot()) == canonical_sha256(vc_b.snapshot())
    checked = vc_a(payload)
    assert checked["ref"] == file_sha256(ref_a)

    # input_paths の参照先が改変されると snapshot が変化する
    ref_a.write_bytes(b"HELLO")
    assert vc_a.snapshot() != vc_b.snapshot()
    with pytest.raises(ValueError, match="validator mismatch"):
        vc_a(payload)

    # ReconcilerContract も同様に settings と input_paths を受け取り内容ハッシュで封印する
    rc_a = ReconcilerContract(
        reconciler_id="ctx_rec",
        source=src,
        build_expected=_top_level_reconciler_with_context,
        settings={"tag": "v3"},
        input_paths={"reference": ref_b},
    )
    rebuilt = rc_a(dir_a)
    assert rebuilt["tag"] == "v3"
    assert rebuilt["ref_sha"] == file_sha256(ref_b)
    assert "input_hashes" in rc_a.snapshot()

    # 存在しない input_paths は生成時に拒否
    with pytest.raises(FileNotFoundError, match="input_paths"):
        ValidatorContract(
            validator_id="missing_ref",
            source=src,
            validate=_top_level_validator_with_context,
            settings={"rows": 5},
            input_paths={"reference": tmp_path / "does_not_exist.bin"},
        )
