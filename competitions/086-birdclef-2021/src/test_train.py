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
from model import RATE, SAMPLES, build_model, fit, predict
from train import load_windows

from kumite.provenance import file_sha256
from kumite.quality_gates import SelectionPlan, select_runs, verify_cv_run, write_selection
from kumite.runs import RunStore


def test_cpu_training_and_inference(tmp_path: Path) -> None:
    path = tmp_path / "recording.ogg"
    wave = np.sin(np.arange(SAMPLES, dtype=np.float32) * 0.1)
    sf.write(path, wave, RATE)
    targets = np.array([[1, 0]], dtype=np.float32)
    device = torch.device("cpu")
    losses: list[float] = []
    net = fit(
        [path], targets, noise=True, device=device, epochs=1, batch_size=1, loss_history=losses
    )
    assert len(losses) == 1 and np.isfinite(losses[0])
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
    record = store.record("E00")
    manifest = json.loads(store.artifact_path("E00", "inputs.json").read_text(encoding="utf-8"))
    assert len(manifest) == 5
    for csv_path in data.csv_fingerprints:
        original = csv_path.read_bytes()
        csv_path.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="fingerprint"):
            verify_cv_run(store, record.run_id, data.assess)
        csv_path.write_bytes(original)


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


@pytest.mark.parametrize("item", ["teacher", "annotations", "training", "validation"])
def test_mutated_snapshot_bytes_are_rejected(tmp_path: Path, item: str) -> None:
    path = tmp_path / item
    if item in {"training", "validation"}:
        sf.write(path, np.ones(SAMPLES, dtype=np.float32), RATE, format="OGG")
        digest = file_sha256(path)
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="fingerprint"):
            if item == "training":
                fit(
                    [path],
                    np.ones((1, 1), dtype=np.float32),
                    noise=False,
                    device=torch.device("cpu"),
                    fingerprints={path: digest},
                )
            else:
                window = train.Window("1_COR_5", "COR", "1", 5, frozenset({"a"}))
                train.predict_windows(
                    build_model(1),
                    [window],
                    {("1", "COR"): path},
                    torch.device("cpu"),
                    smooth=False,
                    fingerprints={path: digest},
                )
    else:
        path.write_bytes(b"original")
        digest = file_sha256(path)
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="fingerprint"):
            train.verify_csv_inputs({path: digest})


class InfiniteModel(torch.nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.full((len(inputs), 1), float("inf"))


def test_infinite_logits_are_rejected_before_sigmoid() -> None:
    with pytest.raises(ValueError, match="inference logits"):
        predict(InfiniteModel(), np.zeros((1, SAMPLES), dtype=np.float32), torch.device("cpu"))


@pytest.mark.parametrize(
    "case", ["high", "low", "shuffled", "weight", "species", "missing", "preview", "wrong-preview"]
)
def test_notebook_decision_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    mount = tmp_path / "birdclef-2021"
    audio = mount / "test_soundscapes"
    audio.mkdir(parents=True)
    rows = ["1_COR_5,COR,1,5", "2_SSW_5,SSW,2,5"]
    if case == "shuffled":
        rows.reverse()
    (mount / "test.csv").write_text(
        "row_id,site,audio_id,seconds\n" + "\n".join(rows) + "\n", encoding="utf-8"
    )
    if case not in {"preview", "wrong-preview"}:
        sf.write(audio / "1_COR_date.ogg", np.zeros(SAMPLES, dtype=np.float32), RATE)
        if case != "missing":
            sf.write(audio / "2_SSW_date.ogg", np.full(SAMPLES, 0.5, dtype=np.float32), RATE)
    net = build_model(2)
    with torch.no_grad():
        for value in net.parameters():
            value.zero_()
        linear = next(module for module in net.modules() if isinstance(module, torch.nn.Linear))
        assert linear.bias is not None
        linear.bias.copy_(torch.tensor([-8.0, -8.0] if case == "low" else [-8.0, 8.0]))
    weights = tmp_path / "birdclef086-weights.pt"
    torch.save(net.state_dict(), weights)
    species = tmp_path / "species.json"
    species.write_text('["a", "b"]', encoding="utf-8")
    hashes = (file_sha256(weights), file_sha256(species))
    if case in {"weight", "species"}:
        (weights if case == "weight" else species).write_bytes(b"changed")
    preview = ("1_COR_5", "2_SSW_5") if case != "wrong-preview" else ("other",)
    blocks = notebook_code(threshold=0.5, hashes=hashes, preview_ids=preview)
    monkeypatch.chdir(tmp_path)
    ns: dict[str, object] = {"__name__": "__main__"}
    exec(blocks[0], ns)
    if case == "shuffled":

        def audio_dependent(
            _model: torch.nn.Module, windows: np.ndarray, _device: torch.device
        ) -> np.ndarray:
            signal = windows.mean(axis=1) > 0.1
            return np.stack((np.where(signal, 0.9, 0.1), np.where(signal, 0.1, 0.9)), axis=1)

        ns["predict"] = audio_dependent
    inference = blocks[1].replace('Path("/kaggle/input")', "Path('.')")
    if case in {"weight", "species"}:
        with pytest.raises(ValueError, match="fingerprint mismatch"):
            exec(inference, ns)
    elif case in {"missing", "wrong-preview"}:
        with pytest.raises(KeyError):
            exec(inference, ns)
    else:
        exec(inference, ns)
        with Path("submission.csv").open(encoding="utf-8", newline="") as stream:
            actual = list(csv.DictReader(stream))
        expected = "nocall" if case in {"low", "preview"} else "b"
        if case == "shuffled":
            assert actual == [
                {"row_id": "2_SSW_5", "birds": "a"},
                {"row_id": "1_COR_5", "birds": "b"},
            ]
        else:
            assert actual == [{"row_id": row.split(",")[0], "birds": expected} for row in rows]
