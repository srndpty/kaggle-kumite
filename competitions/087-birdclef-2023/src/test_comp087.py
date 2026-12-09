"""#087 BirdCLEF 2023 の正常対照・異常対照（targeted mutation）・Quality Gate v3 統合テスト。"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from analyze import verify_p7_analysis, write_p7_analysis
from experiment import (
    run_cv_recipe,
    run_export,
    run_select,
    run_verify_cv,
    run_verify_export,
)
from export import (
    BUNDLE_FILENAME,
    execute_submission_notebook_locally,
    write_and_validate_submission_notebook,
)
from metric import padded_cmap, verify_padded_cmap5_exact
from model import BirdClefNet, fit_temperature_on_train, logits_to_probs, save_fold_bundle
from split import build_author_group_splits, verify_author_and_audio_disjoint

from kumite.checks import check_label_independence
from kumite.provenance import file_sha256

COMP_DIR = Path(__file__).resolve().parents[1]


def test_padded_cmap5_exact_and_invalid_inputs() -> None:
    res = verify_padded_cmap5_exact()
    assert res["perfect_score"] == pytest.approx(1.0, abs=1e-12)
    assert res["inverted_score"] == pytest.approx(41.0 / 42.0, abs=1e-12)

    y_true = np.array([[1, 0], [0, 1]], dtype=np.int8)
    with pytest.raises(ValueError, match="NaN or Inf"):
        padded_cmap(y_true, np.array([[np.nan, 0.2], [0.1, 0.9]], dtype=np.float64))
    with pytest.raises(ValueError, match="out of"):
        padded_cmap(y_true, np.array([[1.2, 0.2], [0.1, 0.9]], dtype=np.float64))
    with pytest.raises(ValueError, match="out of"):
        padded_cmap(y_true, np.array([[-0.1, 0.2], [0.1, 0.9]], dtype=np.float64))
    with pytest.raises(ValueError, match="binary"):
        padded_cmap(
            np.array([[0.5, 0.0], [0.0, 1.0]], dtype=np.float64),
            np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64),
        )


def test_author_and_audio_group_disjoint_and_mutations() -> None:
    labels = ["sp0", "sp1", "sp0", "sp1", "sp0", "sp1", "sp0", "sp1"]
    authors = ["alice", "alice", "bob", "charlie", "dave", "eve", "frank", "grace"]
    # row 2 (bob) と row 3 (charlie) が同一音声ハッシュを持つケース
    hashes = ["h0", "h1", "h_dup", "h_dup", "h4", "h5", "h6", "h7"]

    splits, groups = build_author_group_splits(labels, authors, hashes, n_splits=3, seed=42)
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]
    info = verify_author_and_audio_disjoint(splits, authors, hashes)
    assert info["n_rows"] == 8
    assert info["n_splits"] == 3

    # 異常対照 1: 同一 author が train/val にリーク
    bad_author_splits = [
        (np.array([0, 2, 3, 4, 5, 6, 7], dtype=np.int64), np.array([1], dtype=np.int64)),
        (np.array([1], dtype=np.int64), np.array([0, 2, 3, 4, 5, 6, 7], dtype=np.int64)),
    ]
    with pytest.raises(ValueError, match="leaks authors"):
        verify_author_and_audio_disjoint(bad_author_splits, authors, hashes)

    # 異常対照 2: 別 author だが同一音声ハッシュが train/val にリーク
    bad_hash_splits = [
        (np.array([0, 1, 2, 4, 5, 6, 7], dtype=np.int64), np.array([3], dtype=np.int64)),
        (np.array([3], dtype=np.int64), np.array([0, 1, 2, 4, 5, 6, 7], dtype=np.int64)),
    ]
    with pytest.raises(ValueError, match="leaks audio hashes"):
        verify_author_and_audio_disjoint(bad_hash_splits, authors, hashes)

    # 異常対照 3: 検証行の欠落
    missing_val_splits = [
        (np.array([0, 1, 4, 5, 6, 7], dtype=np.int64), np.array([2, 3], dtype=np.int64)),
        (np.array([2, 3, 4, 5, 6, 7], dtype=np.int64), np.array([0, 1], dtype=np.int64)),
    ]
    with pytest.raises(ValueError, match="cover every row"):
        verify_author_and_audio_disjoint(missing_val_splits, authors, hashes)


def test_postprocess_label_independence_and_leak_mutation() -> None:
    rng = np.random.default_rng(7)
    n_rows, n_classes = 40, 4
    logits = rng.normal(0.0, 2.0, size=(n_rows, n_classes)).astype(np.float32)
    targets = np.zeros((n_rows, n_classes), dtype=np.uint8)
    for i in range(n_rows):
        targets[i, i % n_classes] = 1
    tr = np.arange(0, 25, dtype=np.int64)
    va = np.arange(25, 40, dtype=np.int64)

    y_perturbed = targets.copy()
    y_perturbed[va] = 1 - y_perturbed[va]

    # 正常対照: 外側学習 fold のみで温度を決める
    def _clean(y_all: np.ndarray) -> tuple[np.ndarray]:
        t = fit_temperature_on_train(logits[tr], y_all[tr])
        return (logits_to_probs(logits[va], temperature=t),)

    check_label_independence(_clean, targets, y_perturbed)

    # 異常対照: 検証ラベルをリークさせる実装は必ず検出される
    def _leaky(y_all: np.ndarray) -> tuple[np.ndarray]:
        # 意図的に検証ラベル平均に依存する温度を使う
        leak_temp = 0.5 + float(y_all[va].mean())
        return (logits_to_probs(logits[va], temperature=leak_temp),)

    with pytest.raises(AssertionError):
        check_label_independence(_leaky, targets, y_perturbed)


def _create_synthetic_competition(root: Path) -> None:
    """合成ミニ BirdCLEF コンペを構築する（本番 src と quality-gates.toml をコピー）。"""
    shutil.copy2(COMP_DIR / "quality-gates.toml", root / "quality-gates.toml")
    src_dst = root / "src"
    src_dst.mkdir(parents=True, exist_ok=True)
    for name in (
        "data.py",
        "experiment.py",
        "export.py",
        "metric.py",
        "model.py",
        "split.py",
    ):
        shutil.copy2(COMP_DIR / "src" / name, src_dst / name)

    # 合成用 selection.toml（2-fold, 2秒キャッシュ/1秒窓, 1エポック, pretrained=false で高速化）
    (root / "selection.toml").write_text(
        """
split_version = "author-audio-group-2fold-synth"
metric = "padded_cmap5"
higher_is_better = true
score_basis = "pooled"
tolerance = 0.002
candidates = ["E00", "E01"]

[common]
seed = 42
n_folds = 2
sample_rate = 8000
n_mels = 32
n_fft = 256
hop_length = 160
fmin = 50.0
fmax = 3800.0
cache_seconds = 2
window_seconds = 1
backbone = "resnet10t"
pretrained = false
head_type = "avg"
epochs = 1
batch_size = 4
lr = 0.001
weight_decay = 0.0001
steps_per_epoch = 2

[recipes.E00]
description = "Synth baseline"
secondary_weight = 0.0
use_mixup = false
mixup_alpha = 0.4
mixup_prob = 0.5
use_specaugment = false
sampler_mode = "uniform"
use_domain_weight = false
calibrate_temperature = false

[recipes.E01]
description = "Synth secondary + temp"
secondary_weight = 0.5
use_mixup = true
mixup_alpha = 0.4
mixup_prob = 0.5
use_specaugment = true
sampler_mode = "inv_sqrt"
use_domain_weight = true
calibrate_temperature = true
""".strip()
        + "\n",
        encoding="utf-8",
    )

    data_dir = root / "data"
    audio_dir = data_dir / "train_audio"
    sc_dir = data_dir / "test_soundscapes"
    audio_dir.mkdir(parents=True, exist_ok=True)
    sc_dir.mkdir(parents=True, exist_ok=True)

    species = ["sp0", "sp1", "sp2", "sp3"]
    sr = 8000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(42)

    for idx in range(12):
        sp = species[idx % len(species)]
        sec = [species[(idx + 1) % len(species)]] if idx % 3 == 0 else []
        sp_dir = audio_dir / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        rel_fn = f"{sp}/clip_{idx:03d}.ogg"
        freq = 400.0 + 250.0 * (idx % len(species))
        wav = (0.3 * np.sin(2.0 * np.pi * freq * t) + 0.05 * rng.normal(size=t.shape)).astype(
            np.float32
        )
        sf.write(str(audio_dir / rel_fn), wav, sr, format="OGG", subtype="VORBIS")
        rows.append(
            {
                "primary_label": sp,
                "secondary_labels": repr(sec),
                "type": "['song']",
                "latitude": -1.2 if idx % 2 == 0 else 48.0,
                "longitude": 36.8 if idx % 2 == 0 else 2.3,
                "scientific_name": sp,
                "common_name": sp,
                "author": f"author_{idx % 6}",
                "license": "cc-by",
                "rating": 4.0 if idx % 2 == 0 else 2.0,
                "url": f"https://example.org/{idx}",
                "filename": rel_fn,
            }
        )

    with (data_dir / "train_metadata.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 2秒のテスト環境録音（1秒窓 × 2窓）
    sc_wav = (0.2 * np.sin(2.0 * np.pi * 650.0 * t)).astype(np.float32)
    sf.write(str(sc_dir / "soundscape_synth.ogg"), sc_wav, sr, format="OGG", subtype="VORBIS")

    with (data_dir / "sample_submission.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_id", *species])
        w.writerow(["soundscape_synth_1", 0, 0, 0, 0])
        w.writerow(["soundscape_synth_2", 0, 0, 0, 0])


def test_v3_end_to_end_synthetic_and_tamper_rejection(tmp_path: Path) -> None:
    _create_synthetic_competition(tmp_path)

    rec0 = run_cv_recipe(tmp_path, "E00")
    rec1 = run_cv_recipe(tmp_path, "E01")
    assert 0.0 <= rec0.oof_score <= 1.0
    assert 0.0 <= rec1.oof_score <= 1.0

    cv_rep = run_verify_cv(tmp_path, "E00")
    assert cv_rep["level"] == "semantic_reverified"

    receipt = tmp_path / "outputs" / "selection-synth.json"
    sel = run_select(tmp_path, receipt_path=receipt)
    assert sel.winner in ("E00", "E01")

    export_dir = run_export(tmp_path, "F00", receipt_path=receipt)
    assert (export_dir / "submission.csv").is_file()
    assert (export_dir / "submit.ipynb").is_file()

    exp_rep = run_verify_export(tmp_path, "F00", receipt_path=receipt)
    assert exp_rep["level"] == "semantic_reverified"

    # 異常対照（targeted mutation）: 公開済み submission.csv の値域 [0, 1] 内の予測値だけを改変しても拒否される
    sub_path = export_dir / "submission.csv"
    orig_lines = sub_path.read_text(encoding="utf-8").splitlines()
    tampered_row = orig_lines[1].split(",")
    tampered_row[1] = "0.500000" if tampered_row[1] != "0.500000" else "0.250000"
    orig_lines[1] = ",".join(tampered_row)
    sub_path.write_text("\n".join(orig_lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        run_verify_export(tmp_path, "F00", receipt_path=receipt)


def test_notebook_fail_closed_on_invalid_logits_and_temperatures(tmp_path: Path) -> None:
    """P1-1: Notebook 推論経路が +Inf/-Inf/NaN ロジットおよび 0/負/NaN 温度を fail-closed 拒否する。"""
    species = ("sp0", "sp1", "sp2", "sp3")
    sr = 8000
    cache_cfg = {
        "sample_rate": sr,
        "n_mels": 32,
        "n_fft": 256,
        "hop_length": 160,
        "fmin": 50.0,
        "fmax": 3800.0,
        "cache_seconds": 2,
        "window_seconds": 1,
    }
    mock_root = tmp_path / "kaggle_input"
    comp_dir = mock_root / "birdclef-2023"
    sc_dir = comp_dir / "test_soundscapes"
    sc_dir.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    sf.write(
        str(sc_dir / "sc_01.ogg"),
        (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32),
        sr,
        format="OGG",
        subtype="VORBIS",
    )
    with (comp_dir / "sample_submission.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_id", *species])
        w.writerow(["sc_01_1", 0, 0, 0, 0])

    model_dir = mock_root / "model_pkg"
    model_dir.mkdir(parents=True, exist_ok=True)
    net = BirdClefNet("resnet10t", len(species), pretrained=False, head_type="avg")
    base_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    def _run_case(state: dict[str, torch.Tensor], temp: float, tag: str) -> None:
        b_path = model_dir / BUNDLE_FILENAME
        save_fold_bundle(
            b_path,
            backbone_name="resnet10t",
            head_type="avg",
            species=species,
            fold_states=[state],
            fold_temperatures=[temp],
            cache_config=cache_cfg,
        )
        nb_dir = tmp_path / f"nb_{tag}"
        write_and_validate_submission_notebook(
            nb_dir,
            species=species,
            bundle_sha256=file_sha256(b_path),
            cache_config=cache_cfg,
            backbone_name="resnet10t",
            head_type="avg",
            kernel_id="shion5/test-nb",
            title="test-nb",
        )
        execute_submission_notebook_locally(
            nb_dir / "submit.ipynb",
            mock_input_root=mock_root,
            out_csv=tmp_path / f"out_{tag}.csv",
        )

    for bad_temp, tag in ((0.0, "temp_zero"), (-1.0, "temp_neg"), (float("nan"), "temp_nan")):
        with pytest.raises(ValueError, match="Invalid temperature"):
            _run_case(base_state, bad_temp, tag)

    for bad_val, tag in (
        (float("inf"), "logit_pos_inf"),
        (float("-inf"), "logit_neg_inf"),
        (float("nan"), "logit_nan"),
    ):
        bad_state = {k: v.clone() for k, v in base_state.items()}
        bad_state["classifier.bias"] = torch.full_like(bad_state["classifier.bias"], bad_val)
        with pytest.raises(ValueError, match="Non-finite logits"):
            _run_case(bad_state, 1.0, tag)


def test_p7_v2_analysis_overwrite_and_input_mismatch_rejected(tmp_path: Path) -> None:
    """P2-5: P7 v2 分析の上書き拒否・選定 receipt 不一致拒否・入力改ざん拒否を検証する。"""
    _create_synthetic_competition(tmp_path)
    run_cv_recipe(tmp_path, "E00")
    run_cv_recipe(tmp_path, "E01")
    receipt = tmp_path / "outputs" / "selection-synth.json"
    sel = run_select(tmp_path, receipt_path=receipt)

    out_json = tmp_path / "analysis_p7_v2.json"
    write_p7_analysis(
        tmp_path,
        output_path=out_json,
        run_ids=("E00", "E01"),
        plan_file="selection.toml",
        receipt_rel="outputs/selection-synth.json",
        expected_winner=sel.winner,
        bootstrap_resamples=10,
        include_preproc_diag=True,
    )
    rep = verify_p7_analysis(tmp_path, output_path=out_json)
    assert rep["level"] == "analysis_reproduced"

    with pytest.raises(FileExistsError):
        write_p7_analysis(
            tmp_path,
            output_path=out_json,
            run_ids=("E00", "E01"),
            plan_file="selection.toml",
            receipt_rel="outputs/selection-synth.json",
            bootstrap_resamples=10,
        )

    wrong_winner = "E01" if sel.winner == "E00" else "E00"
    with pytest.raises(ValueError, match="選定 receipt の勝者"):
        write_p7_analysis(
            tmp_path,
            output_path=tmp_path / "analysis_wrong_winner.json",
            run_ids=("E00", "E01"),
            plan_file="selection.toml",
            receipt_rel="outputs/selection-synth.json",
            expected_winner=wrong_winner,
            bootstrap_resamples=10,
        )

    import json

    doc = json.loads(out_json.read_text(encoding="utf-8"))
    doc["parameters"]["cache_manifest_sha256"] = "0" * 64
    out_json.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="派生キャッシュマニフェスト不一致"):
        verify_p7_analysis(tmp_path, output_path=out_json)
