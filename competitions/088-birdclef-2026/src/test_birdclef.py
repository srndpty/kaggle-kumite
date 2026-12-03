import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from dataset import RATE, Dataset, grouped
from diagnose import pairs
from evaluation import auc_columns, macro_auc
from model import mask_band, require_training_sources, training_sources, weak_loss
from submission import code
from train import COMP, TRIALS, assess, run_cv

from kumite.provenance import file_sha256
from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore


def test_auc_skips_constant_classes() -> None:
    y = np.array([[True, True, False], [False, True, False]])
    p = np.array([[0.8, 0.4, 0.4], [0.2, 0.5, 0.5]])
    assert macro_auc(y, p) == 1
    assert np.isnan(auc_columns(y, p)[1:]).all()
    p[0, 0] = np.nan
    with pytest.raises(ValueError, match="probability"):
        macro_auc(y, p)


def test_group_transitivity() -> None:
    a = Path("BC2026_Train_0001_S01_20250102_000000.ogg")
    b = Path("BC2026_Train_0002_S01_20250102_000100.ogg")
    c = Path("BC2026_Train_0003_S02_20250103_000000.ogg")
    groups = grouped([a, b, c], {a: "one", b: "two", c: "two"})
    assert len(set(groups.values())) == 1


def table(path: Path, contents: str) -> None:
    path.write_text(contents, encoding="utf-8")


def test_official_fixture_cv_and_input_changes(tmp_path: Path) -> None:
    (tmp_path / "train_audio").mkdir()
    (tmp_path / "train_soundscapes").mkdir()
    table(tmp_path / "sample_submission.csv", "row_id,a,b\npreview,0,0\n")
    table(tmp_path / "taxonomy.csv", "primary_label,class_name\na,Aves\nb,Insecta\n")
    table(tmp_path / "train.csv", "filename,primary_label\na.ogg,a\nb.ogg,b\n")
    times = np.arange(11 * RATE, dtype=np.float32)
    for i, stem in enumerate(("a", "b"), 1):
        sf.write(tmp_path / "train_audio" / f"{stem}.ogg", np.sin(times * i / 35), RATE)
    annotations = ["filename,start,end,primary_label"]
    for i in range(1, 4):
        filename = f"BC2026_Train_{i:04d}_S02_2025010{i}_000000.ogg"
        sf.write(tmp_path / "train_soundscapes" / filename, np.sin(times * i / 17), RATE)
        line = f"{filename},00:00:00,00:00:05,a"
        annotations.extend([line, line, f"{filename},00:00:05,00:00:10,b"])
    table(tmp_path / "train_soundscapes_labels.csv", "\n".join(annotations))
    table(tmp_path / "quality-gates.toml", "")
    data = Dataset(tmp_path, class_count=2)
    assert len(data.ids) == 6
    assert len(set(data.folds)) == 3
    store = RunStore(tmp_path)
    torch.set_num_threads(2)
    run_cv(
        data,
        "E03",
        TRIALS["E03"],
        COMP / "selection-plan.json",
        device=torch.device("cpu"),
        store=store,
        steps=1,
    )
    result = verify_cv_run(store, "E03", lambda artifact, record: assess(data, artifact, record))
    assert 0 <= result.oof_score <= 1
    exposures = json.loads(store.artifact_path("E03", "exposure.json").read_text())
    for fold, exposure in enumerate(exposures):
        assert sum(exposure["focal_draws_by_recording"].values()) == 3
        assert sum(exposure["strong_draws_by_window"].values()) == 4
        assert set(exposure["strong_draws_by_window"]).isdisjoint(
            key for key, group in zip(data.ids, data.folds, strict=True) if group == fold
        )

    variant = replace(TRIALS["E03"], frequency_mask=True)
    run_cv(
        data,
        "E04-final",
        variant,
        COMP / "selection-plan-final.json",
        device=torch.device("cpu"),
        store=store,
        steps=1,
    )
    masked = json.loads(store.artifact_path("E04-final", "exposure.json").read_text())
    assert masked == exposures
    annotations_path = tmp_path / "train_soundscapes_labels.csv"
    original = annotations_path.read_text(encoding="utf-8")
    table(annotations_path, original + "\n" + annotations[1][:-1] + "b")
    with pytest.raises(ValueError, match="duplicated"):
        Dataset(tmp_path, class_count=2)
    table(annotations_path, original)
    for source in (data.focal[0], data.windows[0].path):
        source.write_bytes(b"changed")
        with pytest.raises(ValueError, match="fingerprint"):
            data.read(source)
    table(tmp_path / "train.csv", "different")
    with pytest.raises(ValueError, match="fingerprint"):
        verify_cv_run(store, "E03", lambda artifact, record: assess(data, artifact, record))


@pytest.mark.parametrize("actual", [False, True, "missing", "bad", "tampered", "incomplete"])
def test_notebook_submission_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, actual: bool | str
) -> None:
    from model import build

    mount = tmp_path / "competitions" / "birdclef-2026"
    target = mount / "test_soundscapes"
    target.mkdir(parents=True)
    table(mount / "sample_submission.csv", "row_id,a,b\npreview_5,0,0\n")
    weights = tmp_path / "birdclef088-weights.pt"
    model = build(2)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        layer = next(m for m in model.modules() if isinstance(m, torch.nn.Linear))
        assert layer.bias is not None
        layer.bias.copy_(torch.tensor([2.0, -2.0]))
    torch.save(model.state_dict(), weights)
    name = "BC2026_Test_0001_S02_20250102_000000"
    if actual and actual != "missing":
        filename = "wrong.ogg" if actual == "bad" else f"{name}.ogg"
        sf.write(target / filename, np.zeros(60 * RATE, dtype=np.float32), RATE, format="WAV")
    if actual in {"missing", "incomplete"}:
        table(mount / "sample_submission.csv", "row_id,a,b\nother,0,0\n")
    monkeypatch.chdir(tmp_path)
    script = code(["a", "b"], file_sha256(weights), preview=("preview_5",)).replace(
        'Path("/kaggle/input")', "Path('.')"
    )
    if actual == "tampered":
        weights.write_bytes(b"modified")
    if isinstance(actual, str):
        with pytest.raises(
            ValueError,
            match={
                "missing": "Missing audio",
                "bad": "filename",
                "tampered": "fingerprint",
                "incomplete": "full sample IDs",
            }[actual],
        ):
            exec(script, {})
        return
    exec(script, {})
    with (tmp_path / "submission.csv").open(encoding="utf-8", newline="") as stream:
        output = list(csv.DictReader(stream))
    if actual:
        assert [row["row_id"] for row in output] == [f"{name}_{i}" for i in range(5, 61, 5)]
        assert all(float(row["a"]) > 0.8 and float(row["b"]) < 0.2 for row in output)
    else:
        assert output == [{"row_id": "preview_5", "a": "0.5", "b": "0.5"}]


def test_pairwise_ties() -> None:
    assert pairs(np.array([0.5, 0.6], dtype=np.float32), np.array([0.5], dtype=np.float32)) == (
        1.5,
        2,
    )


def test_mil_and_frequency_mask() -> None:
    logits = torch.tensor([[[-1.0, 3.0], [2.0, -1.0], [-1.0, -1.0], [-1.0, -1.0]]])
    y = torch.tensor([[1.0, 0.0]])
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    assert weak_loss(logits, y, mil=True) == bce(torch.tensor([[2.0, 3.0]]), y)
    assert weak_loss(logits, y, mil=False) == bce(logits, y[:, None, :].expand_as(logits))
    features = torch.ones((16, 1, 40, 4))
    mask_band(features, np.random.default_rng(45))
    hidden = torch.where(features[0, 0, :, 0] == 0)[0]
    assert len(hidden) == 4 and torch.diff(hidden).eq(1).all()
    assert features.eq(features[:1]).all()


@pytest.mark.parametrize(
    "name", ["src/kumite/audio.py", "competitions/088-birdclef-2026/src/model.py"]
)
def test_changed_training_source_blocks_reuse(tmp_path: Path, name: str) -> None:
    for rel in (
        "src/kumite/audio.py",
        "uv.lock",
        "competitions/088-birdclef-2026/src/model.py",
        "competitions/088-birdclef-2026/src/dataset.py",
        "competitions/088-birdclef-2026/src/train.py",
        "src/kumite/provenance.py",
    ):
        path = tmp_path / rel
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"original")
    saved = training_sources(tmp_path)
    require_training_sources(tmp_path, saved)
    (tmp_path / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        require_training_sources(tmp_path, saved)
