"""場所別 CV の学習・再採点・選定。"""

import argparse
import ast
import csv
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from logging import INFO, basicConfig
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from evaluation import SITES, assess_sites, read_window
from model import RATE, SEED, build_model, fit, predict, read_mono
from numpy.typing import NDArray

from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version, file_sha256, files_sha256
from kumite.quality_gates import (
    Artifact,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_cv_run,
    write_selection,
)
from kumite.runs import RunStore

COMP = Path(__file__).resolve().parents[1]
DATA = COMP / "data"
TRIALS = {
    "E00": "主ラベルで学習する基本モデル",
    "E01": "副ラベルの追加で複数種窓の再現率が上がる",
    "E02": "ピンクノイズで背景音への頑健性が上がる",
    "E03": "隣接窓の平均で連続する鳴き声の見逃しが減る",
}


@dataclass(frozen=True)
class Window:
    row_id: str
    site: str
    audio_id: str
    seconds: int
    labels: frozenset[str]


def rows(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def load_windows(path: Path, *, labeled: bool) -> list[Window]:
    windows = [
        Window(
            row["row_id"],
            row["site"],
            row["audio_id"],
            int(row["seconds"]),
            frozenset(row["birds"].split()) if labeled else frozenset(),
        )
        for row in rows(path)
    ]
    if not windows or len({window.row_id for window in windows}) != len(windows):
        raise ValueError("Missing or duplicate window IDs")
    for window in windows:
        expected = f"{window.audio_id}_{window.site}_{window.seconds}"
        if window.row_id != expected or window.seconds <= 0 or window.seconds % 5:
            raise ValueError(f"Invalid window: {window.row_id}")
    return windows


def recording_paths(directory: Path) -> dict[tuple[str, str], Path]:
    result: dict[tuple[str, str], Path] = {}
    for path in sorted(directory.glob("*.ogg")):
        audio, site, _ = path.stem.split("_", maxsplit=2)
        key = (audio, site)
        if key in result:
            raise ValueError(f"Duplicate soundscape: {key}")
        result[key] = path
    return result


def predict_windows(
    net: torch.nn.Module,
    windows: list[Window],
    recordings: dict[tuple[str, str], Path],
    device: torch.device,
    *,
    smooth: bool,
) -> NDArray[np.float32]:
    indices: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(windows):
        indices.setdefault((row.audio_id, row.site), []).append(index)
    result: NDArray[np.float32] | None = None
    for key, group in indices.items():
        group.sort(key=lambda i: windows[i].seconds)
        wave = read_mono(recordings[key])
        features = np.stack([read_window(wave, windows[i].seconds, RATE) for i in group])
        probabilities = predict(net, features, device)
        if smooth:
            by_time = dict(zip((windows[i].seconds for i in group), probabilities, strict=True))
            probabilities = np.stack(
                [
                    np.mean([by_time[t] for t in (s - 5, s, s + 5) if t in by_time], axis=0)
                    for s in (windows[i].seconds for i in group)
                ]
            )
        if result is None:
            result = np.empty((len(windows), probabilities.shape[1]), dtype=np.float32)
        result[group] = probabilities
    if result is None:
        raise ValueError("No soundscape windows")
    return result


class Dataset:
    def __init__(self) -> None:
        metadata = DATA / "train_metadata.csv"
        annotations = DATA / "train_soundscape_labels.csv"
        self.training = list(rows(metadata))
        self.species = sorted({row["primary_label"] for row in self.training})
        self.paths = [
            DATA / "train_short_audio" / row["primary_label"] / row["filename"]
            for row in self.training
        ]
        if len(set(self.paths)) != len(self.paths):
            raise ValueError("Duplicate training filenames")
        self.windows = load_windows(annotations, labeled=True)
        self.recordings = recording_paths(DATA / "train_soundscapes")
        keys = {(row.audio_id, row.site) for row in self.windows}
        if keys != self.recordings.keys() or {site for _, site in keys} != set(SITES):
            raise ValueError("Annotations and COR/SSW soundscapes do not match")
        # Xeno-Canto の XC 番号と Kaggle の環境録音 ID は別の名前空間。
        evaluation_hashes = {file_sha256(path) for path in self.recordings.values()}
        if any(file_sha256(path) in evaluation_hashes for path in self.paths):
            raise ValueError("Training and evaluation audio content overlaps")
        self.data_hash = files_sha256(
            [metadata, annotations, *self.paths, *self.recordings.values()]
        )
        self.sites = [window.site for window in self.windows]
        self.truth = [window.labels for window in self.windows]
        self.ids = np.array([window.row_id for window in self.windows])
        self.split_hash = array_sha256(np.array(self.sites))

    def targets(self, *, secondary: bool) -> NDArray[np.float32]:
        columns = {code: index for index, code in enumerate(self.species)}
        target = np.zeros((len(self.training), len(columns)), dtype=np.float32)
        for index, row in enumerate(self.training):
            codes = {row["primary_label"]}
            if secondary:
                codes.update(ast.literal_eval(row["secondary_labels"]))
            for code in codes & columns.keys():
                target[index, columns[code]] = 1
        return target

    def assess(self, artifact: Artifact, record: ExperimentRecord) -> tuple[list[float], float]:
        if (record.data_hash, record.split_hash) != (self.data_hash, self.split_hash):
            raise ValueError("CV data or split fingerprint differs")
        if not np.array_equal(np.load(artifact("row_ids.npy"), allow_pickle=False), self.ids):
            raise ValueError("OOF row IDs differ from annotations")
        if not np.array_equal(np.load(artifact("sites.npy"), allow_pickle=False), self.sites):
            raise ValueError("OOF site assignments differ from annotations")
        scores = np.load(artifact("oof.npy"), allow_pickle=False)
        fold, overall, thresholds = assess_sites(scores, self.species, self.truth, self.sites)
        if json.loads(artifact("thresholds.json").read_text(encoding="utf-8")) != list(thresholds):
            raise ValueError("Saved thresholds differ from recalibration")
        return list(fold), overall


def source(run_id: str, device: str) -> SourceSpec:
    comp = COMP.relative_to(REPO_ROOT).as_posix()
    files = tuple(f"{comp}/src/{name}.py" for name in ("train", "model", "evaluation"))
    shared = tuple(
        path.relative_to(REPO_ROOT).as_posix()
        for path in sorted((REPO_ROOT / "src" / "kumite").glob("*.py"))
    )
    return SourceSpec(
        REPO_ROOT,
        (*files, *shared, "uv.lock", f"{comp}/selection-plan.json"),
        {"trial": run_id, "device": device, "seed": SEED},
        ("src", f"{comp}/src"),
    )


def run_cv(store: RunStore, data: Dataset, plan: SelectionPlan, run_id: str, device: str) -> Path:
    spec = source(run_id, device)
    torch_device = torch.device(device)
    parent = verify_cv_run(store, "E00", data.assess) if run_id == "E03" else None
    if parent is not None and parent.params["device"] != device:
        raise ValueError("E03 must use the same device as E00")
    inputs = {"E00/weights.pt": parent.artifacts["weights.pt"]} if parent else {}
    with reserve_cv(store, run_id, spec, inputs, plan) as (reservation, start):
        started = perf_counter()
        if parent is None:
            net = fit(
                data.paths,
                data.targets(secondary=run_id == "E01"),
                noise=run_id == "E02",
                device=torch_device,
            )
        else:
            net = build_model(len(data.species)).to(torch_device)
            weights = store.artifact_path(parent.run_id, "weights.pt")
            net.load_state_dict(torch.load(weights, map_location=torch_device, weights_only=True))
            net.eval()
        oof = predict_windows(
            net, data.windows, data.recordings, torch_device, smooth=run_id == "E03"
        )
        fold, overall, thresholds = assess_sites(oof, data.species, data.truth, data.sites)
        record = ExperimentRecord(
            competition_id=COMP.name,
            run_id=run_id,
            metric="row_mean_f1",
            greater_is_better=True,
            data_version="official-ogg-v1",
            data_hash=data.data_hash,
            split_version="cor-ssw-v1",
            split_hash=data.split_hash,
            seed=SEED,
            hypothesis=TRIALS[run_id],
            changed_one_thing=TRIALS[run_id],
            model="log-mel small CNN",
            params=dict(spec.settings),
            fold_scores=list(fold),
            oof_score=overall,
            code_version=code_version(REPO_ROOT),
            inputs=inputs,
            runtime_sec=perf_counter() - started,
        )

        def write(path: Path) -> None:
            np.save(path / "oof.npy", oof)
            np.save(path / "row_ids.npy", data.ids)
            np.save(path / "sites.npy", np.array(data.sites))
            (path / "thresholds.json").write_text(json.dumps(thresholds), encoding="utf-8")
            torch.save(net.state_dict(), path / "weights.pt")

        return publish_gated_cv(
            store,
            reservation,
            record,
            write,
            source=spec,
            before_training=start,
            assess=data.assess,
        )


def load_plan() -> SelectionPlan:
    raw = json.loads((COMP / "selection-plan.json").read_text(encoding="utf-8"))
    return SelectionPlan(tuple(raw["candidates"]), raw["tolerance"])


def main() -> None:
    basicConfig(level=INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select"))
    parser.add_argument("--run", choices=TRIALS)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    if args.action == "cv" and args.run is None:
        parser.error("cv requires --run")
    plan = load_plan()
    store = RunStore(COMP)
    data = Dataset()
    if args.action == "cv":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        print(run_cv(store, data, plan, args.run, args.device))
    else:
        destination = COMP / "outputs" / "selection-p4.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_selection(destination, select_runs(store, plan, data.assess))
        print(destination)


if __name__ == "__main__":
    main()
