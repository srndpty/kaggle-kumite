"""学習・OOF 採点・選定・Kaggle export。"""

import argparse
import hashlib
import inspect
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
from data import (
    CACHE,
    COMP,
    DATA,
    NATIVE,
    SEED,
    SIZES,
    cache_files,
    cache_path,
    dice,
    encode,
    group_folds,
    intervals,
    labels,
    members,
    preprocessing,
    rows,
    train_hash,
    write_masks,
)
from model import (
    BATCH,
    EPOCHS,
    LR,
    UNet,
    block,
    fit,
    fit_fold,
    fold_indices,
    predict,
    require_finite,
)
from PIL import Image
from scipy.ndimage import label

from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version, file_sha256, files_sha256
from kumite.quality_gates import (
    Artifact,
    SelectionPlan,
    SourceSpec,
    publish_export,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_dependencies,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

SPLIT = "vehicle-group-v1"
HYPOTHESES = {
    "E00": "低解像度の小型 U-Net で車両領域を予測する",
    "E01": "左右反転 TTA で方向による局所誤りを減らす",
    "E02": "入力解像度を上げて輪郭の誤りを減らす",
    "E03": "BCE に soft Dice を追加して重なりを改善する",
    "E04": "二値予測内の小さな穴を補って局所的な欠落を減らす",
}
CHECKPOINTS = tuple(f"fold-{i}.pt" for i in range(3))


@dataclass(frozen=True)
class Training:
    truth: dict[str, str]
    folds: np.ndarray
    groups: np.ndarray
    data_hash: str
    split_hash: str
    directory: Path
    raw_hash: str
    cache_hash: str

    def check(self) -> None:
        if train_hash() != self.raw_hash:
            raise ValueError("公式学習データが変更されました")
        if files_sha256(cache_files(self.directory)) != self.cache_hash:
            raise ValueError("学習中にキャッシュが変更されました")

    def mask_scores(self, values: dict[str, str]) -> np.ndarray:
        if list(values) != list(self.truth):
            raise ValueError("OOF 画像の ID・順番が一致しません")
        return np.array([dice(target, values[name]) for name, target in self.truth.items()])

    def aggregate(self, values: np.ndarray) -> tuple[list[float], float]:
        return [float(values[self.folds == i].mean()) for i in range(3)], float(values.mean())

    def assess(self, artifact: Artifact, record: ExperimentRecord) -> tuple[list[float], float]:
        if (record.data_hash, record.split_hash, record.split_version) != (
            self.data_hash,
            self.split_hash,
            SPLIT,
        ):
            raise ValueError("OOF の入力または分割の来歴が一致しません")
        with artifact("oof.csv").open(encoding="utf-8", newline="") as stream:
            return self.aggregate(self.mask_scores(rows(stream)))


def load_training(*, historical: bool = False) -> Training:
    manifest = json.loads((CACHE / "manifest.json").read_text(encoding="utf-8"))
    truth = labels()
    ids = sorted(truth)
    folds = np.array(manifest["folds"])
    groups = np.array(manifest["groups"])
    generation = manifest.get("generation", "")
    config = preprocessing()
    if len(generation) != 32 or any(c not in "0123456789abcdef" for c in generation):
        raise ValueError("キャッシュの世代が不正です。data.py を再実行してください")
    directory = CACHE / generation
    digests = manifest.get("image_hashes")
    if (
        ids != manifest["ids"]
        or folds.shape != (len(ids),)
        or groups.shape != folds.shape
        or folds.dtype.kind not in "iu"
        or groups.dtype.kind not in "iu"
        or not isinstance(digests, list)
        or len(digests) != len(ids)
        or set(folds) != {0, 1, 2}
        or (not historical and manifest.get("preprocessing") != config)
    ):
        raise ValueError("キャッシュの画像、分割または前処理が不正です")
    expected_folds, expected_groups = group_folds(ids, digests)
    if not (np.array_equal(folds, expected_folds) and np.array_equal(groups, expected_groups)):
        raise ValueError("保存分割が車両・重複画像による分割と一致しません")
    for i, shape in enumerate(SIZES):
        for kind, dimensions in (("rgb", (len(ids), *shape, 3)), ("mask", (len(ids), *shape))):
            array = np.load(cache_path(directory, i, kind), mmap_mode="r", allow_pickle=False)
            if array.shape != dimensions or array.dtype != np.uint8:
                raise ValueError("キャッシュ配列の形状または dtype が不正です")
    raw, cached = manifest["inputs"], manifest["cache"]
    identity = hashlib.sha256(
        json.dumps([raw, cached, config], sort_keys=True).encode()
    ).hexdigest()
    training = Training(
        {name: truth[name] for name in ids},
        folds,
        groups,
        identity,
        array_sha256(np.stack([folds, groups])),
        directory,
        raw,
        cached,
    )
    training.check()
    return training


def training_fingerprint(training: Training, trial: str) -> dict[str, object]:
    objective = "E00" if trial in {"E01", "E04"} else trial
    return {
        "data": training.data_hash,
        "split": training.split_hash,
        "source": hashlib.sha256(
            "\n".join(
                inspect.getsource(fn)
                for fn in (block, UNet, fit, fit_fold, fold_indices, require_finite)
            ).encode()
        ).hexdigest(),
        "lock": file_sha256(REPO_ROOT / "uv.lock"),
        "objective": objective,
        "shape": list(SIZES[objective == "E02"]),
        "epochs": EPOCHS,
        "batch": BATCH,
        "seed": SEED,
        "lr": LR,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        },
    }


def trial_for(run_id: str) -> str:
    trial, _, suffix = run_id.partition("-")
    if trial not in HYPOTHESES or suffix not in {"", "final", "repro", "baseline"}:
        raise ValueError(f"未知の run ID: {run_id}")
    return trial


def spec(plan: Path, trial: str) -> SourceSpec:
    code = ("src/run.py", "src/model.py", "src/data.py", "quality-gates.toml")
    shared = (
        "__init__",
        "experiments",
        "paths",
        "provenance",
        "quality_gates",
        "runs",
        "source_audit",
        "crossfit",
        "unet",
        "rle",
    )
    return SourceSpec(
        REPO_ROOT,
        (
            *((COMP / item).relative_to(REPO_ROOT).as_posix() for item in code),
            *(f"src/kumite/{name}.py" for name in shared),
            plan.relative_to(REPO_ROOT).as_posix(),
            "pyproject.toml",
            "uv.lock",
        ),
        {
            "trial": trial,
            "shape": SIZES[trial == "E02"],
            "seed": SEED,
            "batch": BATCH,
            "epochs": EPOCHS,
            "lr": LR,
            "threshold": 0.5,
        },
        import_roots=("src", (COMP / "src").relative_to(REPO_ROOT).as_posix()),
    )


def load_model(path: Path, device: torch.device) -> UNet:
    net = UNet().to(device).to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return net.eval()


def checkpoint_parent(run_id: str, trial: str) -> str | None:
    if trial in {"E01", "E04"}:
        return "E00" + run_id[len(trial) :]
    if run_id == "E00-baseline":
        return "E00-final"
    return trial if run_id.endswith("-final") else None


def model_dependencies(
    store: RunStore, training: Training, parent: str | None, trial: str
) -> dict[str, str]:
    if parent is None:
        return {}
    record = store.record(parent)
    if (record.params.get("trial"), record.data_hash, record.split_hash) != (
        "E00" if trial in {"E01", "E04"} else trial,
        training.data_hash,
        training.split_hash,
    ):
        raise ValueError("基準重みの設定、入力または分割が一致しません")
    if record.params.get("training_fingerprint") != training_fingerprint(training, trial):
        raise ValueError("基準重みと学習条件の指紋が一致しません")
    dependencies = store.input_hashes(parent, *CHECKPOINTS)
    verify_dependencies(store, dependencies)
    return dependencies


def fill_small_holes(mask: np.ndarray) -> np.ndarray:
    groups = np.empty(mask.shape, dtype=np.int32)
    label(~mask, output=groups)
    size = np.bincount(groups.ravel())
    fill = size <= 500
    fill[np.unique(np.r_[0, groups[0], groups[-1], groups[:, 0], groups[:, -1]])] = False
    return mask | fill[groups]


def predict_rle(models: list[UNet], images: np.ndarray, trial: str, device: torch.device):
    for mask in predict(models, images, trial == "E01", device):
        yield encode(fill_small_holes(mask) if trial == "E04" else mask)


def run_cv(
    store: RunStore, training: Training, path: Path, plan: SelectionPlan, ids: list[str]
) -> None:
    if not set(ids) <= set(plan.candidates) or len(ids) != len(set(ids)):
        raise ValueError("候補計画の run ID を重複なく指定してください")
    device = torch.device("cuda")
    names = list(training.truth)
    for run_id in ids:
        trial = trial_for(run_id)
        parent = checkpoint_parent(run_id, trial)
        inputs = model_dependencies(store, training, parent, trial)
        source = spec(path, trial)
        with reserve_cv(store, run_id, source, inputs, plan) as (reservation, evidence):
            start = perf_counter()
            predictions: dict[str, str] = {}
            checkpoints = []
            images = np.load(
                cache_path(training.directory, int(trial == "E02"), "rgb"),
                mmap_mode="r",
                allow_pickle=False,
            )
            masks = np.load(
                cache_path(training.directory, int(trial == "E02"), "mask"),
                mmap_mode="r",
                allow_pickle=False,
            )
            for i, checkpoint in enumerate(CHECKPOINTS):
                _, valid = fold_indices(training.folds, i)
                print(f"{run_id} fold {i}", flush=True)
                model = (
                    load_model(store.artifact_path(parent, checkpoint), device)
                    if parent
                    else fit_fold(images, masks, training.folds, i, trial, device)
                )
                for batch in np.array_split(valid, (len(valid) + BATCH - 1) // BATCH):
                    encoded = predict_rle([model], images[batch], trial, device)
                    predictions.update(
                        (names[j], rle) for j, rle in zip(batch, encoded, strict=True)
                    )
                checkpoints.append({key: value.cpu() for key, value in model.state_dict().items()})
            predictions = {name: predictions[name] for name in names}
            fold_scores, mean = training.aggregate(training.mask_scores(predictions))
            record = ExperimentRecord(
                competition_id="071",
                run_id=run_id,
                metric="Dice",
                greater_is_better=True,
                data_version="official-regular-cache-v1",
                data_hash=training.data_hash,
                split_version=SPLIT,
                split_hash=training.split_hash,
                seed=SEED,
                hypothesis=HYPOTHESES[trial],
                changed_one_thing=trial,
                model="UNet",
                params={
                    "trial": trial,
                    "training_fingerprint": training_fingerprint(training, trial),
                },
                fold_scores=fold_scores,
                oof_score=mean,
                runtime_sec=perf_counter() - start,
                code_version=code_version(REPO_ROOT),
                inputs=inputs,
            )

            def write(
                output: Path, result: dict[str, str] = predictions, weights=checkpoints
            ) -> None:
                write_masks(output / "oof.csv", result)
                for name, weight in zip(CHECKPOINTS, weights, strict=True):
                    torch.save(weight, output / name)
                training.check()

            publish_gated_cv(
                store,
                reservation,
                record,
                write,
                source=source,
                before_training=evidence,
                assess=training.assess,
            )
            print(f"{run_id} Dice {mean:.8f}", flush=True)


def test_inputs() -> tuple[Path, Path]:
    return DATA / "test.zip", DATA / "sample_submission.csv.zip"


def sample_ids() -> list[str]:
    with (
        ZipFile(test_inputs()[1]) as archive,
        io.TextIOWrapper(archive.open("sample_submission.csv"), encoding="utf-8-sig") as stream,
    ):
        return list(rows(stream))


def validate_submission(path: Path, ids: list[str]) -> None:
    with path.open(encoding="utf-8", newline="") as stream:
        values = rows(stream)
    if list(values) != ids:
        raise ValueError("提出の画像 ID または行順が不正です")
    for value in values.values():
        intervals(value, NATIVE[0] * NATIVE[1])


def make_submission(
    path: Path, ids: list[str], models: list[UNet], trial: str, device: torch.device
) -> None:
    import csv

    shape = SIZES[trial == "E02"]
    with (
        ZipFile(test_inputs()[0]) as archive,
        path.open("w", encoding="utf-8", newline="") as stream,
    ):
        names = members(archive, ".jpg")
        if set(names) != set(ids):
            raise ValueError("公式サンプルと test ZIP の画像集合が異なります")

        def read(name: str) -> np.ndarray:
            image = Image.open(io.BytesIO(archive.read(names[name]))).convert("RGB")
            if image.size != NATIVE[::-1]:
                raise ValueError(f"test 画像の解像度が不正です: {name}")
            return np.asarray(image.resize((shape[1], shape[0]), Image.Resampling.BILINEAR))

        writer = csv.writer(stream)
        writer.writerow(["img", "rle_mask"])
        with ThreadPoolExecutor(max_workers=8) as pool:
            for offset in range(0, len(ids), BATCH):
                batch = ids[offset : offset + BATCH]
                images = np.stack(list(pool.map(read, batch)))
                writer.writerows(
                    zip(batch, predict_rle(models, images, trial, device), strict=True)
                )
                if offset % 8192 == 0:
                    print(f"export {offset}/{len(ids)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "export"))
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--run-ids", nargs="+")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--export-id")
    args = parser.parse_args()
    path = args.plan.resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    plan = SelectionPlan(tuple(config["candidates"]), float(config["tolerance"]))
    training = load_training()
    store = RunStore(COMP)
    if args.action == "cv":
        run_cv(store, training, path, plan, args.run_ids or list(plan.candidates))
        return
    if args.receipt is None:
        parser.error("--receipt が必要です")
    for candidate in plan.candidates:
        if store.record(candidate).params.get("trial") != trial_for(candidate):
            raise ValueError(f"候補と保存済み trial が一致しません: {candidate}")
    if args.action == "select":
        write_selection(args.receipt, select_runs(store, plan, training.assess))
        return
    if not args.export_id:
        parser.error("--export-id が必要です")
    selection = verify_selection(store, plan, args.receipt, training.assess)
    trial = trial_for(selection.winner)
    digest = files_sha256(test_inputs())
    ids = sample_ids()

    def write(output: Path, record: ExperimentRecord) -> None:
        device = torch.device("cuda")
        models = [load_model(store.artifact_path(record.run_id, f), device) for f in CHECKPOINTS]
        make_submission(output / "submission.csv", ids, models, trial, device)
        (output / "input-provenance.json").write_text(
            json.dumps({"train": training.data_hash, "test": digest}), encoding="utf-8"
        )

    def validate(output: Path) -> None:
        validate_submission(output / "submission.csv", ids)
        training.check()
        if files_sha256(test_inputs()) != digest:
            raise ValueError("公式テスト入力が変更されました")

    print(
        publish_export(
            store,
            args.export_id,
            plan=plan,
            receipt=args.receipt,
            assess=training.assess,
            source=spec(path, trial),
            write=write,
            validate_outputs=validate,
            required_outputs=("submission.csv", "input-provenance.json"),
        )
    )


if __name__ == "__main__":
    main()
