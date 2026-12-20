"""#065 推論 Notebook の端到端パリティ（正常対照・異常対照）。

Notebook 生成 → 生成済み .ipynb のコア部を独立名前空間で実行 → ローカル学習経路
（ct_prep → 決定論 tar → StudySliceDataset → strict ロード済みモデル）と照合する。
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest
import torch
from cache import RegisteredShardCache
from ct_prep import extract_study_slices
from experiment import RecipeConfig
from export import (
    N_FOLDS,
    compare_kaggle_parity,
    verify_synthetic_notebook_parity,
    write_inference_notebook,
    write_synthetic_ct_study,
)
from models import CervicalSpineMILModel

from kumite.kaggle_assets import write_deterministic_tar
from kumite.provenance import file_sha256

CFG = RecipeConfig(
    recipe="T00",
    hypothesis="test",
    changed_one_thing="test",
    backbone="resnet18",
    image_size=64,
    seq_len=4,
)


def _make_models(models_dir: Path) -> tuple[list[CervicalSpineMILModel], dict[str, str]]:
    models_dir.mkdir(parents=True)
    models: list[CervicalSpineMILModel] = []
    shas: dict[str, str] = {}
    for f in range(N_FOLDS):
        torch.manual_seed(100 + f)
        model = CervicalSpineMILModel(
            CFG.backbone, pool_mode=CFG.pool_mode, pretrained=False, verify_pinned=False
        ).eval()
        path = models_dir / f"model_fold_{f}.pt"
        torch.save(model.state_dict(), path)
        models.append(model)
        shas[path.name] = file_sha256(path)
    return models, shas


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    root = tmp_path_factory.mktemp("nb")
    models, shas = _make_models(root / "models")
    nb_dir = root / "submit"
    write_inference_notebook(
        nb_dir,
        cfg=CFG,
        model_sha256s=shas,
        model_dataset="owner/models",
        kernel_id="owner/submit",
        title="Test Submit",
        mode="submit",
    )
    return {"root": root, "models": models, "nb": nb_dir / "submit.ipynb"}


def _tampered_notebook(setup: dict[str, object], old: str, new: str, name: str) -> Path:
    src = Path(str(setup["nb"]))
    text = src.read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    out = Path(str(setup["root"])) / f"{name}.ipynb"
    out.write_text(text.replace(old, new), encoding="utf-8")
    return out


def _verify(setup: dict[str, object], notebook: Path, cfg: RecipeConfig = CFG) -> dict[str, object]:
    return verify_synthetic_notebook_parity(
        notebook_path=notebook,
        models_dir=Path(str(setup["root"])) / "models",
        local_models=list(setup["models"]),  # type: ignore[arg-type]
        cfg=cfg,
    )


def test_notebook_matches_local_training_path(setup: dict[str, object]) -> None:
    result = _verify(setup, Path(str(setup["nb"])))
    assert result["jpeg_and_input_tensor"] == "exact"
    assert float(result["max_logit_error_ratio"]) <= 1.0  # type: ignore[arg-type]
    assert result["n_models"] == N_FOLDS


def test_notebook_rejects_config_mismatch(setup: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="CALIBRATE_K083"):
        _verify(setup, Path(str(setup["nb"])), replace(CFG, calibrate_k083=True))


def test_notebook_rejects_tampered_input_normalization(setup: dict[str, object]) -> None:
    nb = _tampered_notebook(setup, "[0.229, 0.224, 0.225]", "[0.230, 0.224, 0.225]", "norm")
    with pytest.raises(ValueError, match="入力テンソル パリティ不一致"):
        _verify(setup, nb)


def test_notebook_rejects_tampered_slice_order(setup: dict[str, object]) -> None:
    # Z ソート（頭側->尾側、同一 Z はファイル番号昇順）をファイル番号順に壊すと、Notebook 内の Z 検証で止まる
    nb = _tampered_notebook(setup, "key=lambda h: (-h[2], h[1])", "key=lambda h: (h[1],)", "order")
    with pytest.raises(ValueError, match="頭側->尾側"):
        _verify(setup, nb)


def test_notebook_rejects_tampered_ct_window(setup: dict[str, object]) -> None:
    # HU 窓の丸めを変えると、生 DICOM から作る JPEG がローカル派生キャッシュ経路と一致しない
    nb = _tampered_notebook(setup, "np.rint(norm * 255.0)", "np.floor(norm * 255.0)", "window")
    with pytest.raises(ValueError, match="JPEG パリティ不一致"):
        _verify(setup, nb)


def test_notebook_rejects_tampered_ensemble_order(setup: dict[str, object]) -> None:
    nb = _tampered_notebook(
        setup,
        "for k in range(fold_logits.shape[0])], axis=0).mean(axis=0)",
        "for k in range(fold_logits.shape[0])], axis=0).max(axis=0)",
        "ens",
    )
    with pytest.raises(ValueError, match="アンサンブル確率パリティ不一致"):
        _verify(setup, nb)


def test_notebook_rejects_model_hash_mismatch(setup: dict[str, object], tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    _make_models(models_dir)
    torch.save({"x": torch.zeros(1)}, models_dir / "model_fold_3.pt")
    with pytest.raises(ValueError, match="model sha256 mismatch"):
        verify_synthetic_notebook_parity(
            notebook_path=Path(str(setup["nb"])),
            models_dir=models_dir,
            local_models=list(setup["models"]),  # type: ignore[arg-type]
            cfg=CFG,
        )


def _kaggle_parity_case(
    setup: dict[str, object], tmp_path: Path
) -> tuple[Path, RegisteredShardCache, dict[str, dict[str, object]]]:
    """生 DICOM → Notebook コア相当の出力と、派生キャッシュ相当の tar を用意する。"""
    from export import load_notebook_core

    nb = load_notebook_core(Path(str(setup["nb"])))
    write_synthetic_ct_study(tmp_path / "s1", n_slices=71, seed=7)
    entries = [
        (f"s1/{i:03d}.jpg", jpg)
        for i, jpg in enumerate(extract_study_slices(tmp_path / "s1", CFG.ct_spec())[0])
    ]
    files = tmp_path / "cache"
    files.mkdir()
    write_deterministic_tar(files / "shard_000.tar", entries)
    cache = RegisteredShardCache(
        cache_id="t", files_dir=files, receipt={}, manifest={}, num_shards=1
    )
    tensor, shas = nb["study_input_tensor"](tmp_path / "s1")
    batch = torch.from_numpy(tensor).unsqueeze(0)
    cpu = torch.device("cpu")
    logits = nb["predict_fold_logits"](
        nb["load_fold_models"](Path(str(setup["root"])) / "models", cpu), batch, cpu
    )
    report: dict[str, dict[str, object]] = {
        "s1": {
            "jpeg_sha256": shas,
            "input_sha256": hashlib.sha256(tensor.tobytes()).hexdigest(),
            "logits_cpu_fp32": logits[:, 0].tolist(),
            "logits_device": logits[:, 0].tolist(),
            "device": "cpu",
        }
    }
    return tmp_path / "parity.json", cache, report


def test_kaggle_parity_normal_and_negative_controls(
    setup: dict[str, object], tmp_path: Path
) -> None:
    path, cache, report = _kaggle_parity_case(setup, tmp_path)
    models = list(setup["models"])  # type: ignore[arg-type]

    def run(rep: dict[str, dict[str, object]]) -> dict[str, object]:
        path.write_text(json.dumps(rep), encoding="utf-8")
        return compare_kaggle_parity(
            parity_json=path,
            cache=cache,
            local_models=models,
            cfg=CFG,
            study_ids=("s1",),
            expected_device="cpu",
        )

    assert run(report)["jpeg_vs_cache"] == "exact"

    def mutated(key: str, value: object) -> dict[str, dict[str, object]]:
        rep = json.loads(json.dumps(report))
        rep["s1"][key] = value
        return rep

    n_folds = len(models)
    # 異常対照: 非有限値（JSON リテラル）・broadcasting で通ってしまう形状・項目不足
    path.write_text(
        json.dumps(report).replace(
            json.dumps(report["s1"]["logits_device"]), json.dumps([[float("nan")] * 8] * n_folds)
        ),
        encoding="utf-8",
    )
    assert "NaN" in path.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="非有限値リテラル NaN"):
        compare_kaggle_parity(
            parity_json=path,
            cache=cache,
            local_models=models,
            cfg=CFG,
            study_ids=("s1",),
            expected_device="cpu",
        )
    first_fold = cast(list[list[float]], report["s1"]["logits_cpu_fp32"])[:1]
    with pytest.raises(ValueError, match="形状"):
        run(mutated("logits_cpu_fp32", first_fold))
    with pytest.raises(ValueError, match="形状"):
        run(mutated("logits_device", 0.0))
    with pytest.raises(ValueError, match="形状"):
        run(mutated("logits_device", []))
    no_device = json.loads(json.dumps(report))
    del no_device["s1"]["device"]
    with pytest.raises(ValueError, match="項目"):
        run(no_device)
    # 異常対照: CUDA を要求したときに CPU フォールバックの出力を受理しない
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="cuda ではありません"):
        compare_kaggle_parity(
            parity_json=path, cache=cache, local_models=models, cfg=CFG, study_ids=("s1",)
        )

    bad_jpeg = json.loads(json.dumps(report))
    bad_jpeg["s1"]["jpeg_sha256"][5] = "0" * 64
    with pytest.raises(ValueError, match="キャッシュと一致しません"):
        run(bad_jpeg)

    bad_logit = json.loads(json.dumps(report))
    bad_logit["s1"]["logits_cpu_fp32"] = (
        np.asarray(bad_logit["s1"]["logits_cpu_fp32"]) + 0.01
    ).tolist()
    with pytest.raises(ValueError, match="パリティ不一致"):
        run(bad_logit)

    missing = {"other": report["s1"]}
    with pytest.raises(ValueError, match="対象症例"):
        run(missing)


def test_max_ratio_rejects_nan_shape_mismatch_and_scalar_broadcast() -> None:
    from export import _max_ratio  # pyright: ignore[reportPrivateUsage]

    good = np.zeros((5, 8))
    assert _max_ratio(good, good, rtol=1e-3, atol=1e-3) == 0.0
    for bad in (np.full((5, 8), np.nan), np.zeros((1, 8)), 0.0, np.zeros((8, 5)), np.zeros((0,))):
        with pytest.raises(ValueError):
            _max_ratio(bad, good, rtol=1e-3, atol=1e-3)
    with pytest.raises(ValueError, match="期待値"):
        _max_ratio(good, np.full((5, 8), np.inf), rtol=1e-3, atol=1e-3)
    with pytest.raises(ValueError, match="誤差比"):
        _max_ratio(good + 1.0, good, rtol=0.0, atol=0.0)


PUBLIC_TEST_CSV_BYTES = (
    b"row_id,StudyInstanceUID,prediction_type\n"
    b"1.2.826.0.1.3680043.10197_C1,1.2.826.0.1.3680043.10197,C1\n"
    b"1.2.826.0.1.3680043.10454_C1,1.2.826.0.1.3680043.10454,C1\n"
    b"1.2.826.0.1.3680043.10690_C1,1.2.826.0.1.3680043.10690,C1\n"
)


def test_notebook_inference_targets_scoring_public_and_rejections(
    setup: dict[str, object], tmp_path: Path
) -> None:
    from export import load_notebook_core
    from inputs import TEST_CSV_SHA256

    resolve = load_notebook_core(Path(str(setup["nb"])))["resolve_inference_targets"]
    # 既知の公開版 test.csv（214 バイト）。data/ のない CI でも同じ条件で検査するため埋め込む
    public_test = PUBLIC_TEST_CSV_BYTES
    assert hashlib.sha256(public_test).hexdigest() == TEST_CSV_SHA256
    test_df = pd.read_csv(io.BytesIO(public_test))
    sids = list(dict.fromkeys(test_df["StudyInstanceUID"].astype(str)))

    def make(root: Path, dirs: list[str], test_bytes: bytes) -> Path:
        (root / "test_images").mkdir(parents=True)
        for d in dirs:
            (root / "test_images" / d).mkdir()
        (root / "test.csv").write_bytes(test_bytes)
        return root

    # 正常対照 1: 全症例が揃えば採点モード（test.csv の順）
    mode, ids, dirs = resolve(make(tmp_path / "a", sids, public_test), test_df)
    assert mode == "scoring" and ids == sids and [p.name for p in dirs] == sids
    # 正常対照 2: 公開版 test.csv で全欠落なら test_images の実症例で公開コミットモード
    mode, ids, dirs = resolve(make(tmp_path / "b", ["x2", "x1"], public_test), test_df)
    assert mode == "public_commit" and ids == sids and [p.name for p in dirs] == ["x1", "x2"]
    # 異常対照: 一部欠落・未知の test.csv での全欠落・公開版でも推論対象なし
    with pytest.raises(FileNotFoundError, match="DICOM がありません"):
        resolve(make(tmp_path / "c", sids[:1], public_test), test_df)
    with pytest.raises(FileNotFoundError, match="DICOM がありません"):
        resolve(make(tmp_path / "d", ["x1"], public_test + b"\n"), test_df)
    with pytest.raises(FileNotFoundError, match="推論できる test_images"):
        resolve(make(tmp_path / "e", [], public_test), test_df)
