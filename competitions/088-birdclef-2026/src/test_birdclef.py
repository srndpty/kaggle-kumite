import csv
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from dataset import RATE, Dataset, grouped
from evaluation import auc_columns, macro_auc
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
    for source in (data.focal[0], data.windows[0].path):
        source.write_bytes(b"changed")
        with pytest.raises(ValueError, match="fingerprint"):
            data.read(source)
    table(tmp_path / "train.csv", "different")
    with pytest.raises(ValueError, match="fingerprint"):
        verify_cv_run(store, "E03", lambda artifact, record: assess(data, artifact, record))


@pytest.mark.parametrize("actual", [False, True])
def test_notebook_submission_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, actual: bool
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
    if actual:
        sf.write(target / f"{name}.ogg", np.zeros(60 * RATE, dtype=np.float32), RATE, format="WAV")
    monkeypatch.chdir(tmp_path)
    script = code(["a", "b"], file_sha256(weights)).replace('Path("/kaggle/input")', "Path('.')")
    exec(script, {})
    with (tmp_path / "submission.csv").open(encoding="utf-8", newline="") as stream:
        output = list(csv.DictReader(stream))
    if actual:
        assert [row["row_id"] for row in output] == [f"{name}_{i}" for i in range(5, 61, 5)]
        assert all(float(row["a"]) > 0.8 and float(row["b"]) < 0.2 for row in output)
    else:
        assert output == [{"row_id": "preview_5", "a": "0.5", "b": "0.5"}]
