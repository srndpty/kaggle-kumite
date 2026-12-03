from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from embeddings import read_prepared
from experiment import adaptation_labels, score
from prepare import fingerprint, normalized_keys, split_development, text_groups

from kumite.checks import check_label_independence


def test_normalized_and_near_duplicates_share_groups() -> None:
    text = "A genuinely long sentence that will have near-identical versions."
    groups = text_groups(normalized_keys([text, text.upper(), text + "!", "Other content"]))
    assert groups.tolist() == [0, 0, 0, 3]


def test_language_and_class_appear_in_every_fold() -> None:
    rows = pd.DataFrame(
        [
            (lang, label, f"{lang}-{label}-{i // 2}")
            for lang in ("es", "it", "tr")
            for label in (0, 1)
            for i in range(12)
        ],
        columns=["lang", "toxic", "group"],
    )
    rows["fold"] = split_development(rows)
    assert rows.groupby("group")["fold"].nunique().eq(1).all()
    assert rows.groupby(["fold", "lang"])["toxic"].nunique().eq(2).all()
    with pytest.raises(ValueError, match="both classes"):
        split_development(rows.loc[~(rows["lang"].eq("es") & rows["toxic"].eq(1))])


def test_adaptation_never_reads_validation_labels() -> None:
    y = np.array([0, 1, 1, 0])
    perturbed = np.array([0, 1, 0, 1])
    check_label_independence(
        lambda labels: (adaptation_labels(labels, np.array([0, 1])),), y, perturbed
    )
    with pytest.raises(ValueError, match="probability"):
        score(y, np.array([0.1, 0.2, 0.3, np.nan]))


def test_prepared_bytes_are_verified_before_parsing(tmp_path: Path) -> None:
    import json

    payload = b"id,text\n001,hello\n"
    for name in ("train", "dev", "test"):
        (tmp_path / f"{name}.csv").write_bytes(payload)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"artifacts": {name: fingerprint(payload) for name in ("train", "dev", "test")}})
    )
    assert read_prepared(tmp_path)[1]["dev"]["id"].tolist() == ["001"]
    (tmp_path / "dev.csv").write_bytes(b"id,text\n001,changed\n")
    with pytest.raises(ValueError, match="fingerprint"):
        read_prepared(tmp_path)


def test_wrong_embedding_snapshot_is_rejected_before_loading(tmp_path: Path) -> None:
    import json

    from experiment import load_dataset

    prepared = tmp_path / "outputs" / "prepared"
    prepared.mkdir(parents=True)
    payload = b"id,text\n001,hello\n"
    for name in ("train", "dev", "test"):
        (prepared / f"{name}.csv").write_bytes(payload)
    (prepared / "manifest.json").write_text(
        json.dumps(
            {
                "artifacts": {name: fingerprint(payload) for name in ("train", "dev", "test")},
                "inputs": {},
            }
        )
    )
    cache = tmp_path / "outputs" / "embedding-cache"
    cache.mkdir()
    (cache / "manifest.json").write_text('{"prepared":"unrelated"}')
    with pytest.raises(ValueError, match="Embeddings do not match"):
        load_dataset(tmp_path)


def test_adapted_classifier_round_trips_for_inference(tmp_path: Path) -> None:
    import joblib
    from experiment import Dataset, fit_classifier, predict

    train = pd.DataFrame({"base": [True] * 4, "toxic": [0, 1, 0, 1]})
    dev = pd.DataFrame({"toxic": [0, 1, 0, 1]})
    data = Dataset(
        {"train": train, "dev": dev},
        {
            "train": np.array([[-1.0], [1.0], [-2.0], [2.0]]),
            "dev": np.array([[0.1], [0.5], [-1.0], [1.0]]),
        },
        "synthetic",
        {},
        "synthetic",
    )
    seen, held_out = np.array([0, 1]), np.array([2, 3])
    labels = dev["toxic"].to_numpy()
    model = fit_classifier(data, "E03", seen, labels)
    changed = labels.copy()
    changed[held_out] = 1 - changed[held_out]
    second = fit_classifier(data, "E03", seen, changed)
    path = tmp_path / "head.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(
        predict(data, joblib.load(path), "E03", "dev", held_out),
        predict(data, second, "E03", "dev", held_out),
    )
