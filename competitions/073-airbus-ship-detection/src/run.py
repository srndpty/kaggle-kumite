"""原寸 RLE を保存し、再採点・選定・提出を行う。"""

import argparse
import csv
import json
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from masks import f2, instances, ious
from model import EPOCHS, GATE_BATCH, LR, SEG_BATCH, fit, load, predict, save, training_contract
from PIL import Image
from prepare import COMP, FIELDS, RAW, SAMPLE, SEED, SIZE, SPLIT, current, read_csv, rgb, sample_ids

from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version, file_sha256
from kumite.quality_gates import (
    AssessOOF,
    SelectionPlan,
    SourceSpec,
    publish_export,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_cv_run,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

OPTIONS = {
    "E00": (False, 1, False),
    "E01": (True, 1, False),
    "E02": (False, 16, False),
    "E03": (False, 1, True),
    "E04": (False, 1, False),
}
HYPOTHESES = {
    "E00": "小型 U-Net と連結成分で船を検出する",
    "E01": "船有無分類で空画像の誤検出が減る",
    "E02": "小面積成分を除去すると微小な偽陽性が減る",
    "E03": "反転平均で方向による誤差が減る",
    "E04": "収縮マーカーで接触する船の結合が減る",
}
SEG = tuple(f"seg-{i}.pt" for i in range(3))
GATE = tuple(f"gate-{i}.pt" for i in range(3))
BATCH = 16


def trial_of(run_id: str) -> str:
    trial = run_id.partition("-")[0]
    if trial not in OPTIONS:
        raise ValueError(f"未知の構成: {run_id}")
    return trial


def plan_at(path: Path) -> SelectionPlan:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    return SelectionPlan(tuple(raw["candidates"]), raw["tolerance"])


def source(path: Path, trial: str) -> SourceSpec:
    local = (*sorted((COMP / "src").glob("*.py")), COMP / "quality-gates.toml", path)
    shared = (
        "__init__",
        "crossfit",
        "cv_run",
        "experiments",
        "paths",
        "provenance",
        "quality_gates",
        "runs",
        "source_audit",
        "unet",
        "rle",
    )
    return SourceSpec(
        REPO_ROOT,
        (
            *(p.relative_to(REPO_ROOT).as_posix() for p in local if not p.name.startswith("test_")),
            *(f"src/kumite/{name}.py" for name in shared),
            "pyproject.toml",
            "uv.lock",
        ),
        {
            "trial": trial,
            "size": SIZE,
            "seed": SEED,
            "batch": SEG_BATCH,
            "gate_batch": GATE_BATCH,
            "epochs": EPOCHS,
            "lr": LR,
            "postprocess": list(OPTIONS[trial]),
            "split_touching": trial == "E04",
        },
        import_roots=("src", (COMP / "src").relative_to(REPO_ROOT).as_posix()),
    )


def folds_for(rows: list[dict]) -> np.ndarray:
    return np.asarray([row["fold"] for row in rows], dtype=np.int8)


def read_predictions(path: Path, keys: list[str]) -> list[list[str]]:
    result: dict[str, list[str]] = {}
    for key, rle in read_csv(path.read_bytes()):
        if key in result and (not rle or not result[key]):
            raise ValueError(f"空予測が重複または混在しています: {key}")
        result.setdefault(key, [])
        if rle:
            result[key].append(rle)
    if list(result) != keys:
        raise ValueError("予測 ID または順序が一致しません")
    # 同じ画像の複数船も連続する必要がある。
    if flatten(keys, [result[k] for k in keys]) != read_csv(path.read_bytes()):
        raise ValueError("船の予測行が画像順に並んでいません")
    for predictions in result.values():
        instances(predictions)
    return list(result.values())


def flatten(keys: list[str], predictions: list[list[str]]) -> list[tuple[str, str]]:
    return [
        (key, rle) for key, masks in zip(keys, predictions, strict=True) for rle in (masks or [""])
    ]


def write_predictions(path: Path, keys: list[str], predictions: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(flatten(keys, predictions))


def score_rows(rows: list[dict], predictions: list[list[str]]) -> np.ndarray:
    return np.array(
        [
            f2(ious(instances(row["truth"]), instances(pred)))
            for row, pred in zip(rows, predictions, strict=True)
        ]
    )


def assessor(rows: list[dict], data_hash: str):
    keys = [row["id"] for row in rows]
    folds = folds_for(rows)
    split_hash = array_sha256(folds)

    def assess(
        artifact: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        if (record.data_hash, record.split_version, record.split_hash, record.params["trial"]) != (
            data_hash,
            SPLIT,
            split_hash,
            trial_of(record.run_id),
        ):
            raise ValueError("評価入力、分割または構成が異なります")
        values = score_rows(rows, read_predictions(artifact("oof.csv"), keys))
        return [float(values[folds == i].mean()) for i in range(3)], float(values.mean())

    return assess


def parent_for(run_id: str, trial: str, reuse: str | None) -> str | None:
    if trial == "E00":
        return reuse
    if trial in {"E01", "E02", "E03", "E04"}:
        return "E00" + run_id[3:]
    return None


def infer_batch(
    models: list[torch.nn.Module],
    gates: list[torch.nn.Module],
    images: np.ndarray,
    trial: str,
    device: torch.device,
) -> list[list[str]]:
    _, minimum, flip = OPTIONS[trial]
    return predict(models, gates, images, device, flip=flip, minimum=minimum, split=trial == "E04")


def parent_inputs(
    store: RunStore,
    dependency: str,
    assess: AssessOOF,
    files: tuple[str, ...],
    expected: dict[str, object],
) -> dict[str, str]:
    record = verify_cv_run(store, dependency, assess)
    kind = "gate" if files == GATE else "segmentation"
    if record.params["trial"] != ("E01" if files == GATE else "E00"):
        raise ValueError("親モデル構成が異なります")
    if record.params.get("training_contracts", {}).get(kind) != expected:
        raise ValueError("親モデルの学習契約が異なります")
    return store.input_hashes(dependency, *files)


def copy_checkpoint(store: RunStore, parent: str, path: Path, inputs: dict[str, str]) -> None:
    payload = store.artifact_path(parent, path.name).read_bytes()
    if sha256(payload).hexdigest() != inputs[f"{parent}/{path.name}"]:
        raise ValueError(f"チェックポイントが変更されました: {parent}/{path.name}")
    path.write_bytes(payload)


def cv(
    store: RunStore,
    cache: Path,
    identity: str,
    rows: list[dict],
    path: Path,
    plan: SelectionPlan,
    ids: list[str],
    baseline_path: Path | None,
    reuse: str | None,
    reuse_gate: str | None,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = np.load(cache / "images.npy", mmap_mode="r", allow_pickle=False)
    masks = np.load(cache / "masks.npy", mmap_mode="r", allow_pickle=False)
    folds = folds_for(rows)
    split_hash = array_sha256(folds)
    presence = np.asarray([bool(row["truth"]) for row in rows])
    keys = [row["id"] for row in rows]
    assess = assessor(rows, identity)
    for run_id in ids:
        if run_id not in plan.candidates:
            raise ValueError(f"候補計画にありません: {run_id}")
        trial = trial_of(run_id)
        parent = parent_for(run_id, trial, reuse)
        gate_parent = reuse_gate if trial == "E01" else None
        inputs = {}
        spec = source(path, trial)
        contracts = {"segmentation": training_contract(identity, split_hash, device, gate=False)}
        if OPTIONS[trial][0]:
            contracts["gate"] = training_contract(identity, split_hash, device, gate=True)
        for dependency, files, kind in ((parent, SEG, "segmentation"), (gate_parent, GATE, "gate")):
            if dependency is not None:
                inputs.update(parent_inputs(store, dependency, assess, files, contracts[kind]))
        with ExitStack() as stack:
            reservation, evidence = stack.enter_context(
                reserve_cv(store, run_id, spec, inputs, plan)
            )
            companion = None
            if trial == "E00" and baseline_path is not None:
                baseline = plan_at(baseline_path)
                (other,) = baseline.candidates
                if trial_of(other) != "E00":
                    raise ValueError("比較提出用 plan は E00 単独にしてください")
                other_spec = source(baseline_path, trial)
                other_reservation, other_evidence = stack.enter_context(
                    reserve_cv(store, other, other_spec, inputs, baseline)
                )
                companion = (other, other_spec, other_reservation, other_evidence)
            temporary = Path(stack.enter_context(TemporaryDirectory(dir=COMP / "outputs")))
            predictions: list[list[str]] = [[] for _ in rows]
            start = perf_counter()
            for fold in range(3):
                train = np.flatnonzero(folds != fold)
                valid = np.flatnonzero(folds == fold)
                seg_path = temporary / SEG[fold]
                if parent:
                    copy_checkpoint(store, parent, seg_path, inputs)
                    net = load(seg_path, device)
                else:
                    net = fit(images, masks, presence, train, device)
                    save(net, seg_path)
                gates = []
                if OPTIONS[trial][0]:
                    gate_path = temporary / GATE[fold]
                    if gate_parent:
                        copy_checkpoint(store, gate_parent, gate_path, inputs)
                        gates = [load(gate_path, device, gate=True)]
                    else:
                        gate = fit(images, masks, presence, train, device, gate=True)
                        save(gate, gate_path)
                        gates = [gate]
                for offset in range(0, len(valid), BATCH):
                    index = valid[offset : offset + BATCH]
                    batch = infer_batch([net], gates, images[index], trial, device)
                    for i, rles in zip(index, batch, strict=True):
                        predictions[int(i)] = rles
                print(run_id, "fold", fold, flush=True)
            write_predictions(temporary / "oof.csv", keys, predictions)
            values = score_rows(rows, predictions)
            files_to_save = tuple(temporary.iterdir())

            def write(out: Path, files: tuple[Path, ...] = files_to_save) -> None:
                for item in files:
                    (out / item.name).write_bytes(item.read_bytes())

            if current()[1] != identity:
                raise ValueError("学習中に入力が変わりました")
            record = ExperimentRecord(
                competition_id="073",
                run_id=run_id,
                metric="image mean F2",
                greater_is_better=True,
                data_version="airbus-v2",
                data_hash=identity,
                split_version=SPLIT,
                split_hash=split_hash,
                seed=SEED,
                hypothesis=HYPOTHESES[trial],
                changed_one_thing=trial,
                model="small U-Net",
                params={**spec.settings, "training_contracts": contracts},
                fold_scores=[float(values[folds == i].mean()) for i in range(3)],
                oof_score=float(values.mean()),
                runtime_sec=perf_counter() - start,
                code_version=code_version(REPO_ROOT),
                inputs=inputs,
            )
            publish_gated_cv(
                store,
                reservation,
                record,
                write,
                source=spec,
                before_training=evidence,
                assess=assess,
            )
            if companion is not None:
                other, other_spec, other_reservation, other_evidence = companion
                publish_gated_cv(
                    store,
                    other_reservation,
                    replace(record, run_id=other),
                    write,
                    source=other_spec,
                    before_training=other_evidence,
                    assess=assess,
                )
            print(run_id, record.oof_score, flush=True)


def read_test_frame(path: Path, digest: str) -> np.ndarray:
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"提出入力が変更されました: {path.name}")
    return np.asarray(rgb(payload).resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def export(
    store: RunStore,
    path: Path,
    plan: SelectionPlan,
    receipt: Path,
    export_id: str,
    rows: list[dict],
    identity: str,
) -> None:
    assess = assessor(rows, identity)
    chosen = verify_selection(store, plan, receipt, assess)
    trial = trial_of(chosen.winner)
    keys = sample_ids()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    expected = {key: file_sha256(RAW / "test_v2" / key) for key in keys}
    sample_hash = file_sha256(RAW / SAMPLE)

    def write(output: Path, winner: ExperimentRecord) -> None:
        models = [load(store.artifact_path(winner.run_id, item), device) for item in SEG]
        gates = (
            [load(store.artifact_path(winner.run_id, item), device, gate=True) for item in GATE]
            if OPTIONS[trial][0]
            else []
        )
        predictions = []
        for offset in range(0, len(keys), BATCH):
            frames = [
                read_test_frame(RAW / "test_v2" / key, expected[key])
                for key in keys[offset : offset + BATCH]
            ]
            predictions.extend(infer_batch(models, gates, np.stack(frames), trial, device))
        write_predictions(output / "submission.csv", keys, predictions)
        (output / "input-fingerprints.json").write_text(
            json.dumps({"sample": sample_hash, "test": expected}, sort_keys=True), encoding="utf-8"
        )

    def validate(output: Path) -> None:
        read_predictions(output / "submission.csv", keys)
        if (
            file_sha256(RAW / SAMPLE) != sample_hash
            or current()[1] != identity
            or any(file_sha256(RAW / "test_v2" / key) != digest for key, digest in expected.items())
        ):
            raise ValueError("export 中に入力が変更されました")

    print(
        publish_export(
            store,
            export_id,
            plan=plan,
            receipt=receipt,
            assess=assess,
            source=source(path, trial),
            write=write,
            validate_outputs=validate,
            required_outputs=("submission.csv", "input-fingerprints.json"),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "export"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--export-id")
    parser.add_argument("--baseline-plan", type=Path)
    parser.add_argument("--reuse-baseline")
    parser.add_argument("--reuse-gate")
    parser.add_argument("--run-ids", nargs="+")
    args = parser.parse_args()
    path = args.plan.resolve()
    plan = plan_at(path)
    cache, identity, rows = current()
    store = RunStore(COMP)
    if args.action == "cv":
        cv(
            store,
            cache,
            identity,
            rows,
            path,
            plan,
            args.run_ids or list(plan.candidates),
            args.baseline_plan.resolve() if args.baseline_plan else None,
            args.reuse_baseline,
            args.reuse_gate,
        )
    elif not args.receipt:
        parser.error("--receipt が必要です")
    elif args.action == "select":
        result = select_runs(store, plan, assessor(rows, identity))
        write_selection(args.receipt, result)
        print(result)
    elif args.export_id:
        export(store, path, plan, args.receipt, args.export_id, rows, identity)
    else:
        parser.error("--export-id が必要です")


if __name__ == "__main__":
    main()
