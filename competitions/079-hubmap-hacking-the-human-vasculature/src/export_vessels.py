"""確定した選定記録から全量学習し、非公開 Kaggle 提出の成果物を作る。"""

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import submit_tiles
import torch
import vessel_model
from experiment import (
    DATA,
    REPO,
    ROOT,
    WEIGHTS,
    WEIGHTS_SHA,
    assessor,
    audit_input,
    p6_source,
    receipt_file,
    recipe_config,
    selection_plan,
    source_spec,
    verified_p4_parent,
)
from submit_tiles import (
    COLUMNS,
    load_checkpoint,
    test_images,
    validate_submission,
    write_submission,
)
from tiles import VALID_SLIDES, split_tiles
from vessel_model import BATCH_SIZE, SEED, InferenceCounts, make_model, train

from kumite.contracts import (
    ArtifactContract,
    CheckRecorder,
    JsonSchema,
    TableSchema,
    ValidatorContract,
)
from kumite.experiments import ExperimentRecord
from kumite.provenance import file_sha256
from kumite.quality_gates import SourceSpec, publish_export, verify_export
from kumite.runs import RunStore

SLUG = "hubmap-hacking-the-human-vasculature"
MODEL = "vessels.pt"
SCRIPT = "submission.py"
SUBMISSION = "submission.csv"
MODULES = ("metric", "tiles", "vessel_model", "submit_tiles")


def script_text(recipe: dict[str, object], digest: str, *, cpu: bool) -> str:
    modules = {
        name: Path(__file__).with_name(f"{name}.py").read_text(encoding="utf-8") for name in MODULES
    }
    device_setup = ""
    if cpu:
        device_setup = """
import torch
import submit_tiles
import vessel_model

vessel_model.DEVICE = submit_tiles.DEVICE = torch.device('cpu')
"""
    return f"""from pathlib import Path
import hashlib
import sys
from types import ModuleType

for name, source in {modules!r}.items():
    module = ModuleType(name)
    sys.modules[name] = module
    exec(compile(source, name + '.py', 'exec'), module.__dict__)

from submit_tiles import load_checkpoint, test_images, validate_submission, write_submission
from vessel_model import Recipe
{device_setup}
def run(data, checkpoint, output):
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != {digest!r}:
        raise ValueError('Checkpoint fingerprint differs')
    images = test_images(data)
    model = load_checkpoint(checkpoint, Recipe(**{recipe!r}))
    write_submission(model, images, output)
    validate_submission(output, images)

if __name__ == '__main__':
    if len(sys.argv) == 4:
        run(*map(Path, sys.argv[1:]))
        sys.exit(0)
    if len(sys.argv) != 1:
        raise ValueError('Expected either zero arguments or data, checkpoint and output')
    sample, = (
        path for path in Path('/kaggle/input').rglob('sample_submission.csv')
        if (path.parent / 'test').is_dir()
    )
    checkpoint, = Path('/kaggle/input').rglob({MODEL!r})
    run(sample.parent, checkpoint, Path('/kaggle/working/submission.csv'))
"""


def validate_state(path: Path) -> dict[str, str]:
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (
        not isinstance(state, dict)
        or not state
        or not all(
            isinstance(key, str)
            and isinstance(value, torch.Tensor)
            and bool(torch.isfinite(value).all())
            for key, value in state.items()
        )
    ):
        raise ValueError("保存したモデルの状態が不正です")
    return {"sha256": file_sha256(path)}


def validate_script(path: Path) -> dict[str, str]:
    compile(path.read_text(encoding="utf-8"), str(path), "exec")
    return {"sha256": file_sha256(path)}


def validate_training(
    document: dict[str, object], *, winner: str, tiles: int, steps: int, checkpoint_sha: str
) -> None:
    expected = {
        "selected_cv_run": winner,
        "cv_optimizer_steps": vessel_model.STEPS,
        "final_optimizer_steps": steps,
        "batch_size": BATCH_SIZE,
        "eligible_tiles": tiles,
        "unique_seen_tiles": tiles,
        "sample_draws": steps * BATCH_SIZE,
        "checkpoint_sha256": checkpoint_sha,
    }
    if document != expected:
        raise ValueError("最終学習契約と学習ループの証跡が一致しません")


def export(
    run_id: str, owner: str, *, cpu_from: str | None = None, kaggle_cpu: bool = False
) -> Path:
    tiles, data_hash, split_hash = audit_input()
    store = RunStore(ROOT)
    assess = assessor(tiles, data_hash, split_hash)
    plan = selection_plan("p6")
    receipt = receipt_file("p6")
    expected_winner = json.loads(receipt.read_text(encoding="utf-8"))["winner"]
    if expected_winner not in plan.candidates:
        raise ValueError("選定候補にない run ID です")
    recipe = recipe_config(expected_winner.split("-")[0], "p6")
    parent, parent_sha = verified_p4_parent(store, tiles, data_hash, split_hash)
    base_source = p6_source(
        source_spec(recipe, data_hash, split_hash, phase="p6"), parent, parent_sha, data_hash
    )
    export_store = RunStore(ROOT / "outputs" / "exports")
    export_files = tuple(
        (ROOT / "src" / f"{name}.py").relative_to(REPO).as_posix()
        for name in ("submit_tiles", "export_vessels")
    )
    validation_source = SourceSpec(
        REPO,
        (*base_source.files, *export_files),
        {"schema": "vasculature-export-v1"},
        import_roots=base_source.import_roots,
    )
    images = test_images(DATA)
    weight_dataset = f"{owner}/kumite-079-weights-{run_id.lower()}"
    kernel_id = f"{owner}/kumite-079-final-{run_id.lower()}"
    training = [tile for tile in tiles if tile.dataset == 1 or recipe.include_dataset2]
    cpu = kaggle_cpu or cpu_from is not None
    full_steps = max(vessel_model.STEPS, (len(training) + BATCH_SIZE - 1) // BATCH_SIZE)
    original: Path | None = None
    original_sha = ""
    inherited_training: dict[str, object] = {}
    if cpu_from is not None:
        prior = verify_export(export_store, cpu_from)
        original = export_store.artifact_path(cpu_from, MODEL)
        original_sha = prior.artifacts[MODEL]
        original_selection = json.loads(
            original.with_name("selection.json").read_text(encoding="utf-8")
        )
        if (
            prior.data_hash != data_hash
            or prior.split_hash != split_hash
            or prior.params != dict(base_source.settings)
            or original_selection["winner"] != expected_winner
        ):
            raise ValueError("CPU 用に再利用する export と現在の選定・学習契約が一致しません")
        dataset = json.loads(
            original.with_name("dataset-metadata.json").read_text(encoding="utf-8")
        )
        weight_dataset = dataset["id"]
        training_path = export_store.artifact_path(cpu_from, "training.json")
        inherited_training = json.loads(training_path.read_text(encoding="utf-8"))
        validate_training(
            inherited_training,
            winner=expected_winner,
            tiles=len(training),
            steps=full_steps,
            checkpoint_sha=original_sha,
        )

    def write(directory: Path, winner: ExperimentRecord) -> None:
        if winner.run_id != expected_winner:
            raise ValueError("選定記録に不一致があります")
        checkpoint = directory / MODEL
        counts = None
        if original is None:
            if file_sha256(WEIGHTS) != WEIGHTS_SHA:
                raise ValueError("COCO 初期重みに不一致があります")
            torch.manual_seed(SEED)
            model = make_model(recipe, pretrained=WEIGHTS)
            counts = train(model, DATA, training, recipe, steps=full_steps)
            torch.save(
                {key: value.detach().cpu() for key, value in model.state_dict().items()}, checkpoint
            )
        else:
            shutil.copyfile(original, checkpoint)
            if file_sha256(checkpoint) != original_sha:
                raise ValueError("CPU 用に再利用したチェックポイントのハッシュが一致しません")
        if cpu:
            vessel_model.DEVICE = submit_tiles.DEVICE = torch.device("cpu")
        model = load_checkpoint(checkpoint, recipe)
        if counts is not None:
            print(f"全量学習: {len(training)} タイル、{full_steps} 更新", flush=True)
            training_document = {
                "selected_cv_run": expected_winner,
                "cv_optimizer_steps": vessel_model.STEPS,
                "final_optimizer_steps": counts.optimizer_steps,
                "batch_size": BATCH_SIZE,
                "eligible_tiles": len(training),
                "unique_seen_tiles": counts.unique_seen_tiles,
                "sample_draws": counts.sample_draws,
                "checkpoint_sha256": file_sha256(checkpoint),
            }
        else:
            training_document = inherited_training
        (directory / "training.json").write_text(
            json.dumps(training_document),
            encoding="utf-8",
        )
        write_submission(model, images, directory / SUBMISSION)
        (directory / SCRIPT).write_text(
            script_text(asdict(recipe), file_sha256(checkpoint), cpu=cpu),
            encoding="utf-8",
        )
        metadata = {
            "id": kernel_id,
            "title": f"Kumite 079 final {run_id}",
            "code_file": SCRIPT,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": not cpu,
            "enable_internet": False,
            "competition_sources": [SLUG],
            "dataset_sources": [weight_dataset],
            "kernel_sources": [],
        }
        (directory / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        (directory / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "id": weight_dataset,
                    "title": f"Kumite 079 weights {run_id}",
                    "licenses": [{"name": "other"}],
                }
            ),
            encoding="utf-8",
        )

    def validate(directory: Path) -> None:
        validate_submission(directory / SUBMISSION, images)
        validate_training(
            json.loads((directory / "training.json").read_text(encoding="utf-8")),
            winner=expected_winner,
            tiles=len(training),
            steps=full_steps,
            checkpoint_sha=file_sha256(directory / MODEL),
        )
        kernel = json.loads((directory / "kernel-metadata.json").read_text(encoding="utf-8"))
        if (
            kernel["id"],
            kernel["dataset_sources"],
            kernel["is_private"],
            kernel["enable_internet"],
        ) != (kernel_id, [weight_dataset], True, False):
            raise ValueError("Kaggle の提出メタデータが不正です")

    def check_outputs(directory: Path, recorder: CheckRecorder) -> None:
        checkpoint = directory / MODEL
        checkpoint_sha = file_sha256(checkpoint)
        recorder.register_asset_hashes({"checkpoint": checkpoint_sha})
        recorder.run(
            "final_training_execution",
            kind="invariant",
            boundary="export_reload",
            subject_paths={"training": directory / "training.json", "checkpoint": checkpoint},
            check=lambda: {
                "selected_cv_run": expected_winner,
                "final_optimizer_steps": full_steps,
                "eligible_tiles": len(training),
                "reused_export": cpu_from,
                "parent_checkpoint_sha256": original_sha if cpu_from is not None else None,
            },
        )
        for slide in VALID_SLIDES:
            split_tiles(tiles, slide, include_dataset2=recipe.include_dataset2)
        recorder.run(
            "split_wsi_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": data_hash, "split_sha256": split_hash},
            check=lambda: {"validation_slides": list(VALID_SLIDES)},
        )
        model = load_checkpoint(checkpoint, recipe)
        recorder.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_hashes={"checkpoint_sha256": checkpoint_sha},
            check=lambda: {"model_parameters": len(model.state_dict())},
        )
        with TemporaryDirectory() as temp:
            local_reload = Path(temp) / "local.csv"
            notebook_replay = Path(temp) / "kaggle.csv"
            counts = InferenceCounts()
            write_submission(model, images, local_reload, counts)
            recorder.run(
                "pre_postprocess",
                kind="invariant",
                boundary="pre_postprocess",
                subject_hashes={"checkpoint_sha256": checkpoint_sha},
                check=lambda: asdict(counts),
            )
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(directory / SCRIPT),
                    str(DATA),
                    str(checkpoint),
                    str(notebook_replay),
                ],
                check=True,
            )
            reference = np.frombuffer((directory / SUBMISSION).read_bytes(), dtype=np.uint8)
            if local_reload.read_bytes() != notebook_replay.read_bytes():
                raise ValueError("ローカル推論と Kaggle スクリプトの出力が一致しません")
            recorder.verify_parity(
                "export_reload",
                boundary="export_reload",
                left=reference,
                right=np.frombuffer(notebook_replay.read_bytes(), dtype=np.uint8),
                left_label="training_model_csv",
                right_label="reloaded_kaggle_script_csv",
                atol=0.0,
                rtol=0.0,
                subject_paths={
                    "checkpoint": checkpoint,
                    "sample_output": directory / SUBMISSION,
                    "submission_script": directory / SCRIPT,
                },
            )

    contract = ArtifactContract(
        rules={
            MODEL: ValidatorContract("vessels_checkpoint_v1", validation_source, validate_state),
            SCRIPT: ValidatorContract("vessels_script_v1", validation_source, validate_script),
            SUBMISSION: TableSchema(
                columns=tuple(COLUMNS),
                id_column="id",
                expected_ids=[image.stem for image in images],
                expected_rows=len(images),
            ),
            "kernel-metadata.json": JsonSchema(
                required_keys=("id", "code_file", "dataset_sources")
            ),
            "dataset-metadata.json": JsonSchema(required_keys=("id", "licenses")),
            "training.json": JsonSchema(
                required_keys=(
                    "eligible_tiles",
                    "final_optimizer_steps",
                    "unique_seen_tiles",
                    "sample_draws",
                    "checkpoint_sha256",
                )
            ),
        },
        roles={MODEL: "model"},
    )
    path = publish_export(
        store,
        run_id,
        plan=plan,
        receipt=receipt,
        assess=assess,
        source=base_source,
        write=write,
        required_outputs=(
            MODEL,
            SCRIPT,
            SUBMISSION,
            "kernel-metadata.json",
            "dataset-metadata.json",
            "training.json",
        ),
        validate_outputs=validate,
        export_files=export_files,
        check_outputs=check_outputs,
        artifact_contract=contract,
    )
    verify_export(
        export_store,
        run_id,
        artifact_contract=contract,
        require_level="semantic_reverified",
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    parser.add_argument("--run-id", default="F00")
    parser.add_argument(
        "--cpu-from", help="同じ選定済みチェックポイントを使う CPU 版の元 export ID"
    )
    parser.add_argument("--kaggle-cpu", action="store_true", help="学習後の推論を CPU で実行する")
    args = parser.parse_args()
    print(export(args.run_id, args.owner, cpu_from=args.cpu_from, kaggle_cpu=args.kaggle_cpu))
