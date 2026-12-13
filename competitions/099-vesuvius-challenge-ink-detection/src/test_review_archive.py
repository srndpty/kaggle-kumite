"""事後監査の境界と独立対照。"""

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import review_chain
import torch
from ink_model import Recipe, network
from PIL import Image
from review_archive import sealed_bytes
from review_diagnostics import describe
from review_parity import compare_submission
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from submission import predict_submission

from kumite.runs import RunStore


@pytest.fixture
def chain(tmp_path, monkeypatch):
    p4, receipt, p6 = (tmp_path / name for name in ("p4", "receipt", "p6"))
    receipt.write_bytes(b"sealed")
    digest = sha256(b"sealed").hexdigest()
    config = {"p4_selection_sha256": digest, "control_recipe": "E01"}

    def load(path):
        return SimpleNamespace(
            configuration=config if path == p6 else {},
            candidates=("E01-p6", "E04-p6") if path == p6 else ("E01",),
        )

    monkeypatch.setattr(review_chain, "load_plan", load)
    monkeypatch.setattr(review_chain, "verify_selection", lambda *_: SimpleNamespace(winner="E01"))
    return SimpleNamespace(assess=None), p4, receipt, p6, config


def test_chain_requires_matching_hash_and_verified_winner(chain):
    data, p4, receipt, p6, config = chain
    assert review_chain.verify_chain(data, p4, receipt, p6)[0].winner == "E01"
    config["control_recipe"] = "E02"
    with pytest.raises(ValueError, match="対照レシピ"):
        review_chain.verify_chain(data, p4, receipt, p6)
    receipt.write_bytes(b"substitution")
    with pytest.raises(ValueError, match="SHA-256"):
        review_chain.verify_chain(data, p4, receipt, p6)
    receipt.unlink()
    with pytest.raises(FileNotFoundError):
        review_chain.verify_chain(data, p4, receipt, p6)


def test_chain_rejects_other_recipe_change(chain, monkeypatch):
    data, p4, receipt, p6, _ = chain
    original = review_chain.recipe_for

    def changed(run_id, plan):
        current = original(run_id, plan)
        return replace(current, depth=17) if run_id.startswith("E04") else current

    monkeypatch.setattr(review_chain, "recipe_for", changed)
    with pytest.raises(ValueError, match="TTA"):
        review_chain.verify_chain(data, p4, receipt, p6)


def test_heldout_rejects_cache_and_label_tampering(tmp_path, monkeypatch):
    label, cache, evidence = (tmp_path / name for name in ("label", "cache", "sealed"))
    label.write_bytes(b"official")
    digest = sha256(b"official").hexdigest()
    cache.write_text(digest)
    evidence.write_text(f'{{"labels_sha256": "{digest}"}}')
    monkeypatch.setattr(RunStore, "artifact_path", lambda *_: evidence)
    store = RunStore(tmp_path)
    assert review_chain.holdout_digest(label, cache, store=store) == digest
    cache.write_text("0" * 64)
    with pytest.raises(ValueError, match="キャッシュ"):
        review_chain.holdout_digest(label, cache, store=store)
    cache.write_text(digest)
    label.write_bytes(b"local replacement")
    with pytest.raises(ValueError, match="教師画像"):
        review_chain.holdout_digest(label, cache, store=store)


def test_clean_lf_only_reconstructs_a_matching_seal():
    historical = b"first\r\nsecond\r\n"
    digest = sha256(historical).hexdigest()
    assert sealed_bytes(b"first\nsecond\n", digest) == historical
    with pytest.raises(ValueError, match="SHA-256"):
        sealed_bytes(b"first\nchanged\n", digest)


def test_real_submission_rejects_depth_order_mutation(tmp_path):
    torch.set_num_threads(2)
    recipe = Recipe(3)
    model = network(recipe).eval()
    pixels = compare_submission(tmp_path / "ok", recipe, model)["pixels"]
    assert isinstance(pixels, int) and pixels > 0
    open_image = Image.open

    def changed(model, data, output, recipe, device):
        def substitute(path, *args, **kwargs):
            if getattr(path, "name", None) in ("31.tif", "33.tif"):
                path = path.with_name("33.tif" if path.name == "31.tif" else "31.tif")
            return open_image(path, *args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(Image, "open", substitute)
            predict_submission(model, data, output, recipe, device)

    with pytest.raises(ValueError, match="深さ順序"):
        compare_submission(tmp_path / "bad", recipe, model, submit=changed)


def test_diagnostics_ties_and_thresholds_match_independent_scorers():
    probability = np.array([0.3, 0.5, 0.3, 1.0, 0.0], dtype=np.float32)
    labels = np.array([True, True, False, False, False])
    result = describe(probability, labels, 0.2)
    assert result["ap"] == pytest.approx(average_precision_score(labels, probability))
    assert result["roc_auc"] == pytest.approx(roc_auc_score(labels, probability))
    assert result["log_loss"] == pytest.approx(log_loss(labels, probability))
    threshold_scores = result["f05"]
    assert isinstance(threshold_scores, dict)
    for threshold, score in threshold_scores.items():
        positive = probability >= float(threshold)
        assert score == 5 * int((positive & labels).sum()) / (
            int(labels.sum()) + 4 * int(positive.sum())
        )
    histogram = result["histogram"]
    assert isinstance(histogram, dict)
    assert sum(histogram["all"]) == len(labels)


def test_published_chain_uses_sealed_execution_settings(chain, monkeypatch):
    data, p4, receipt, p6, _ = chain
    control = {"steps": 384, "recipe": {"depth": 9, "conv3d": False, "flip": False}}
    trial = {"steps": 384, "recipe": {"depth": 9, "conv3d": False, "flip": True}}
    settings = {"E01": control, "E01-p6": control, "E04-p6": trial}
    monkeypatch.setattr(review_chain, "sealed_settings", lambda _, key: settings[key])
    review_chain.verify_chain(data, p4, receipt, p6, p6.with_suffix(".receipt"))
    trial["steps"] = 385
    with pytest.raises(ValueError, match="封印済み E04"):
        review_chain.verify_chain(data, p4, receipt, p6, p6.with_suffix(".receipt"))


def test_dense_float32_grouping_preserves_exact_ties():
    low = np.float32(0.25)
    high = np.nextafter(low, np.float32(1))
    probability = np.array([low, high, high, low, high], dtype=np.float32)
    labels = np.array([False, True, False, True, True])
    result = describe(probability, labels, 0.2)
    assert result["ap"] == pytest.approx(average_precision_score(labels, probability))
    assert result["roc_auc"] == pytest.approx(roc_auc_score(labels, probability))
    assert result["log_loss"] == pytest.approx(log_loss(labels, probability))
