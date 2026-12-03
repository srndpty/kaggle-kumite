from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from embeddings import REVISION, generation_contract, read_prepared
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
    manifest = {
        "prepared": fingerprint((prepared / "manifest.json").read_bytes()),
        "revision": REVISION,
        "generation": {**generation_contract(), "source_sha256": "a" * 64},
    }
    (cache / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="generation contract mismatch"):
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
        "a" * 64,
        {},
        "a" * 64,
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


def test_quality_gate_through_kaggle_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import runpy
    import sys
    from dataclasses import replace

    import analyze
    import experiment
    import stage_kaggle

    from kumite.provenance import file_sha256
    from kumite.quality_gates import ExecutionContract, SourceSpec

    comp = tmp_path / "competition"
    out = comp / "outputs"
    out.mkdir(parents=True)
    (comp / "quality-gates.toml").write_text("version = 2")
    notebooks = comp / "notebooks"
    notebooks.mkdir()
    notebook = notebooks / "kaggle_predict.py"
    notebook.write_bytes((Path(__file__).parents[1] / "notebooks" / notebook.name).read_bytes())
    marker = comp / "source.py"
    marker.write_text("# synthetic fixture", encoding="utf-8")
    encoder = comp / "data" / "encoder" / "config.json"
    encoder.parent.mkdir(parents=True)
    encoder.write_text("{}", encoding="utf-8")
    labels = np.array([0, 1] * 6)
    data = experiment.Dataset(
        {
            "train": pd.DataFrame({"base": [True] * 4, "mixed": [True] * 4, "toxic": [0, 1, 0, 1]}),
            "dev": pd.DataFrame({"toxic": labels, "fold": np.repeat([0, 1, 2], 4)}),
            "test": pd.DataFrame({"id": ["002", "001"]}),
        },
        {
            "train": np.array([[-1.0], [1.0], [-2.0], [2.0]]),
            "dev": (2.0 * labels - 1).reshape(-1, 1),
            "test": np.array([[1.0], [-1.0]]),
        },
        "a" * 64,
        {"config.json": file_sha256(encoder)},
        "a" * 64,
    )

    def source(data, components, parent):
        return SourceSpec(
            tmp_path,
            ("competition/source.py",),
            {"components": components, "parent": parent},
            execution=experiment.recipe_contract(data, components[0]),
        )

    monkeypatch.setattr(experiment, "COMP", comp)
    monkeypatch.setattr(experiment, "OUTPUT", out)
    monkeypatch.setattr(experiment, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(experiment, "load_dataset", lambda _: data)
    monkeypatch.setattr(experiment, "source", source)
    monkeypatch.setattr(stage_kaggle, "COMP", comp)
    p4 = comp / "selection.toml"
    p4.write_text(
        'candidates=["E03","E02"]\ntolerance=0.001\n[variants]\nE03="E03"\nE02="E02"\n',
        encoding="utf-8",
    )
    p6 = comp / "selection-p6.toml"
    p6_plan = (
        'candidates=["S00","S01"]\ntolerance=0.001\nparent_run="E03"\n'
        '[variants]\nS00="E03"\nS01="E03+E02"\n'
    )
    p6.write_text(p6_plan, encoding="utf-8")

    def run(action, plan, receipt, run_id=None):
        args = ["experiment", action, "--plan", str(plan), "--receipt", str(out / receipt)]
        if run_id:
            args += ["--run", run_id]
        monkeypatch.setattr(sys, "argv", args)
        experiment.main()

    for trial in ("E03", "E02"):
        run("cv", p4, "selection.json", trial)
    run("select", p4, "selection.json")
    p6.write_text(p6_plan.replace('parent_run="E03"', 'parent_run="E02"'), encoding="utf-8")
    with pytest.raises(ValueError, match="P6 parent"):
        run("cv", p6, "selection-p6.json", "S00")
    p6.write_text(p6_plan.replace("E03+E02", "E02+E03"), encoding="utf-8")
    with pytest.raises(ValueError, match="verified winner"):
        run("cv", p6, "selection-p6.json", "S01")
    p6.write_text(p6_plan, encoding="utf-8")
    for trial in ("S00", "S01"):
        run("cv", p6, "selection-p6.json", trial)
    run("select", p6, "selection-p6.json")
    p6.write_text(p6_plan.replace('S00="E03"', 'S00="E03+E02"'), encoding="utf-8")
    with pytest.raises(ValueError):
        run("export", p6, "selection-p6.json", "F00")
    p6.write_text(p6_plan, encoding="utf-8")
    recipe = experiment.recipe_contract

    def changed_recipe(data, variant):
        expected = recipe(data, variant)
        return ExecutionContract(expected.data_hash, {**expected.training, "max_iter": 301})

    with monkeypatch.context() as mocked:
        mocked.setattr(experiment, "recipe_contract", changed_recipe)
        with pytest.raises(ValueError):
            run("export", p6, "selection-p6.json", "F00")
    with monkeypatch.context() as mocked:
        mocked.setattr(experiment, "load_dataset", lambda _: replace(data, manifest_hash="b" * 64))
        with pytest.raises(ValueError):
            run("export", p6, "selection-p6.json", "F00")
    run("export", p6, "selection-p6.json", "F00")
    package = tmp_path / "package"
    stage_kaggle.stage("F00", "fixture", package)
    notebook_main = runpy.run_path(str(package / "notebook/kaggle_predict.py"))["main"]
    inputs = package / "dataset"
    (inputs / "sample_submission.csv").write_text("id,toxic\n001,0\n002,0\n")
    (inputs / "test.csv").write_text("id,content\n002,positive\n001,negative\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(notebook_main.__globals__, "unique_file", lambda name: inputs / name)
    monkeypatch.setitem(
        notebook_main.__globals__,
        "embed",
        lambda texts, _: np.array([[1.0 if text == "positive" else -1.0] for text in texts]),
    )
    notebook_main()
    kaggle = pd.read_csv("submission.csv", dtype={"id": str}).set_index("id")
    original = pd.read_csv(
        out / "exports/outputs/runs/F00/submission.csv", dtype={"id": str}
    ).set_index("id")
    assert kaggle.index.tolist() == ["001", "002"]
    assert original.index.tolist() == ["002", "001"]
    np.testing.assert_array_equal(kaggle.loc[original.index, "toxic"], original["toxic"])
    raw_test = comp / "data/test.csv"
    raw_test.write_text("id,lang\n001,es\n002,tr\n")
    public_labels = tmp_path / "test_labels.csv"
    public_labels.write_text("id,toxic\n001,0\n002,1\n")
    monkeypatch.setattr(analyze, "COMP", comp)
    monkeypatch.setattr(analyze, "OUTPUT", out)
    monkeypatch.setattr(analyze, "OFFICIAL_TEST", file_sha256(raw_test))
    monkeypatch.setattr(analyze, "OFFICIAL_LABELS", file_sha256(public_labels))
    assert analyze.external("F00", public_labels)["pooled_auc"] == 1.0
    public_labels.write_text("id,toxic\n001,1\n002,0\n")
    with pytest.raises(ValueError, match="Input fingerprint mismatch"):
        analyze.external("F00", public_labels)
    manifest = json.loads((inputs / "jigsaw043-package.json").read_bytes())
    for member in manifest["files"]:
        path = inputs / member
        contents = path.read_bytes()
        path.write_bytes(contents + b"!")
        with pytest.raises(ValueError, match="Published model file changed"):
            notebook_main()
        path.write_bytes(contents)
