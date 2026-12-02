import csv
import json
from pathlib import Path

import export
import numpy as np
import pytest
import soundfile as sf
import torch
import train
from export import NOTEBOOK, notebook_code, write_notebook
from model import RATE, SAMPLES, fit, predict
from train import load_windows

from kumite.quality_gates import SelectionPlan, select_runs, verify_cv_run, write_selection
from kumite.runs import RunStore


def test_cpu_training_and_inference(tmp_path: Path) -> None:
    path = tmp_path / "recording.ogg"
    wave = np.sin(np.arange(SAMPLES, dtype=np.float32) * 0.1)
    sf.write(path, wave, RATE)
    targets = np.array([[1, 0]], dtype=np.float32)
    device = torch.device("cpu")
    net = fit([path], targets, noise=True, device=device, epochs=1, batch_size=1)
    result = predict(net, wave[None, :], device)
    assert result.shape == (1, 2)
    assert np.all((result >= 0) & (result <= 1))


def test_load_windows_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "annotations.csv"
    path.write_text(
        "row_id,site,audio_id,seconds,birds\n1_COR_5,COR,1,5,nocall\n1_COR_5,COR,1,5,a\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_windows(path, labeled=True)


def test_gated_cv_reloads_oof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_path = tmp_path / "data"
    short = data_path / "train_short_audio" / "a"
    soundscapes = data_path / "train_soundscapes"
    short.mkdir(parents=True)
    soundscapes.mkdir()
    (data_path / "train_metadata.csv").write_text(
        "primary_label,filename,secondary_labels\na,XC001.ogg,[]\n", encoding="utf-8"
    )
    (data_path / "train_soundscape_labels.csv").write_text(
        "row_id,site,audio_id,seconds,birds\n2_COR_5,COR,2,5,nocall\n3_SSW_5,SSW,3,5,a\n",
        encoding="utf-8",
    )
    wave = np.arange(SAMPLES, dtype=np.float32)
    sf.write(short / "XC001.ogg", np.sin(wave * 0.1), RATE)
    sf.write(soundscapes / "2_COR_date.ogg", np.sin(wave * 0.2), RATE)
    sf.write(soundscapes / "3_SSW_date.ogg", np.sin(wave * 0.3), RATE)
    (tmp_path / "quality-gates.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(train, "DATA", data_path)
    data = train.Dataset()
    store = RunStore(tmp_path)
    plan = SelectionPlan(("E00", "E03"), 0.002)
    train.run_cv(store, data, plan, "E00", "cpu")
    train.run_cv(store, data, plan, "E03", "cpu")
    assert verify_cv_run(store, "E03", data.assess).inputs.keys() == {"E00/weights.pt"}
    selected = select_runs(store, plan, data.assess)
    assert selected.winner == "E00"

    receipt = tmp_path / "selection.json"
    write_selection(receipt, selected)
    (data_path / "sample_submission.csv").write_text(
        "row_id,birds\n2_COR_5,nocall\n3_SSW_5,nocall\n", encoding="utf-8"
    )
    monkeypatch.setattr(export, "COMP", tmp_path)
    monkeypatch.setattr(export, "load_plan", lambda: plan)
    result = export.export_selection("final", receipt)
    test_mount = tmp_path / "competitions" / "birdclef-2021"
    test_mount.mkdir(parents=True)
    (test_mount / "test.csv").write_text(
        "row_id,site,audio_id,seconds\n2_COR_5,COR,2,5\n3_SSW_5,SSW,3,5\n",
        encoding="utf-8",
    )
    (test_mount / "test_soundscapes").mkdir()
    for path in soundscapes.glob("*.ogg"):
        (test_mount / "test_soundscapes" / path.name).write_bytes(path.read_bytes())
    monkeypatch.chdir(tmp_path)
    notebook = json.loads((result / NOTEBOOK).read_text(encoding="utf-8"))
    namespace: dict[str, object] = {"__name__": "__main__"}
    for cell in notebook["cells"]:
        block = "".join(cell["source"]).replace('Path("/kaggle/input")', "Path('.')")
        exec(block, namespace)
    with (tmp_path / "submission.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["row_id"] for row in rows] == ["2_COR_5", "3_SSW_5"]
    assert all(row["birds"] in {"a", "nocall"} for row in rows)


def test_dummy_notebook_writes_sample_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount = tmp_path / "competitions" / "birdclef-2021"
    mount.mkdir(parents=True)
    (mount / "test.csv").write_text("row_id\n1_COR_5\n2_SSW_5\n", encoding="utf-8")
    blocks = [block.replace('Path("/kaggle/input")', "Path('.')") for block in notebook_code()]
    monkeypatch.chdir(tmp_path)
    write_notebook(tmp_path / NOTEBOOK, blocks)
    for block in blocks:
        exec(block, {})
    assert (tmp_path / "submission.csv").read_text(encoding="utf-8") == (
        "row_id,birds\n1_COR_5,nocall\n2_SSW_5,nocall\n"
    )
