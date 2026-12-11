"""公開済み証跡と独立して再実行できることを検査する。"""

import json
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import analyze_reef
import experiment
import pytest
from audit import Annotation
from evaluation import Detection, Frame

from kumite.quality_gates import ExecutionContract, SourceSpec
from kumite.runs import RunStore


def test_bundled_sources_match_both_published_manifests() -> None:
    with ZipFile(analyze_reef.SOURCE_BUNDLE) as bundle:
        for version, filename in (
            ("original", "analysis-final.json"),
            ("review", "analysis-review.json"),
        ):
            code_files = json.loads((experiment.COMP / filename).read_bytes())["code_files"]
            for name, expected in code_files.items():
                assert sha256(bundle.read(f"{version}/{name}")).hexdigest() == expected


def test_reproduction_runs_and_receipts_preserve_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = experiment.COMP
    comp = tmp_path / "competition"
    out = comp / "outputs"
    out.mkdir(parents=True)
    log = comp / "experiments.jsonl"
    historical_log = (original / log.name).read_bytes()
    log.write_bytes(historical_log)
    for phase in ("p4", "p6"):
        name = f"selection-{phase}.toml"
        (comp / name).write_bytes((original / name).read_bytes())
        (out / f"selection-{phase}.json").write_bytes(b"published receipt")
    marker = comp / "quality-gates.toml"
    marker.write_bytes((original / marker.name).read_bytes())
    archive = comp / "data.zip"
    with ZipFile(archive, "w"):
        pass
    labels = comp / "train.csv"
    labels.write_bytes(b"fixed labels")
    split = out / "splits.json"
    split.write_bytes(b"fixed split")
    box = (1.0, 1.0, 2.0, 2.0)
    rows = [Annotation(f"{video}-0", Frame(video, 0, 1), (box,)) for video in range(3)]
    folds = [(["2-0"], ["1-0"]), (["1-0"], ["2-0"])]
    for name, value in {
        "COMP": comp,
        "OUT": out,
        "ARCHIVE": archive,
        "ANNOTATIONS": labels,
        "SPLITS": split,
        "load_design": lambda _digest: (rows, 0, folds),
        "fit": lambda _archive, _rows, recipe, _weights: recipe,
        "infer": lambda model, _archive, valid, _recipe: [
            (row.image_id, (Detection(box, 0.8),) if model.short == 896 else ()) for row in valid
        ],
        "model_state_sha256": lambda _model: "a" * 64,
        "runtime_environment": dict,
    }.items():
        monkeypatch.setattr(experiment, name, value)

    def source(
        recipe: experiment.Recipe, phase: str, data: str, split_hash: str, reproduction: str | None
    ) -> SourceSpec:
        settings = {"short": recipe.short, "split_sha256": split_hash}
        plan = experiment.plan_path(phase, reproduction)
        return SourceSpec(
            comp,
            (marker.name, plan.relative_to(comp).as_posix()),
            settings,
            execution=ExecutionContract(data, settings),
        )

    monkeypatch.setattr(experiment, "source_spec", source)

    def invoke(action: str, phase: str, *other: str) -> None:
        monkeypatch.setattr(
            sys,
            "argv",
            ["experiment.py", action, "--phase", phase, "--reproduction", "trial", *other],
        )
        experiment.main()

    invoke("register", "p4")
    for recipe in ("E00", "E01", "E02", "E03"):
        invoke("cv", "p4", "--recipe", recipe)
    invoke("select", "p4")
    p4 = experiment.receipt_path("p4", "trial")
    assert json.loads(p4.read_bytes())["winner"] == "E01-trial-p4"
    invoke("register", "p6")
    assert experiment.load_plan("p6", "trial").candidates == (
        "E00-trial-p6",
        "E01-trial-p6",
        "E04-trial-p6",
    )
    for recipe in ("E00", "E01", "E04"):
        invoke("cv", "p6", "--recipe", recipe)
    invoke("verify", "p6")
    invoke("select", "p6")
    assert (
        json.loads(experiment.receipt_path("p6", "trial").read_bytes())["winner"] == "E01-trial-p6"
    )
    assert (
        log.read_bytes().replace(b"\r\n", b"\n").startswith(historical_log.replace(b"\r\n", b"\n"))
    )
    assert len(RunStore(comp).records()) == 14
    for phase in ("p4", "p6"):
        assert (out / f"selection-{phase}.json").read_bytes() == b"published receipt"
        assert (
            experiment.plan_path(phase, None).read_bytes()
            == (original / f"selection-{phase}.toml").read_bytes()
        )
    with pytest.raises(FileExistsError):
        invoke("register", "p4")
    p4.write_bytes(p4.read_bytes() + b" ")
    with pytest.raises(ValueError, match="P4 selection receipt"):
        experiment.load_plan("p6", "trial")
