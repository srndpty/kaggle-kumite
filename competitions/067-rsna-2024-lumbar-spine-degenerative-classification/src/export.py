"""選定済み run の fold モデルを、Kaggle 提出用の Dataset・Notebook に書き出す（全量の再学習はしない）。

    uv run python export.py <Kaggleユーザー名> --run-id F00 --phase p6

出力ディレクトリはそのまま非公開 Dataset（重みと推論コード）として登録し、同じディレクトリを
Notebook として push する。ローカルのテスト DICOM で、学習側の推論と隔離プロセスで再生した提出スクリプトの
出力がバイト単位で一致することを確かめる。
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from artifacts import MODELS
from cache import load
from experiment import (
    ROOT,
    ablation_for,
    assessor,
    model_names,
    raw_report,
    receipt_file,
    recipe_for,
    selection_plan,
    source_spec,
)
from folds import check_study_disjoint
from infer import COLUMNS, read_test_series
from infer import run as infer_run
from inputs import audit_input
from labels import LOCATIONS
from metric import validate_predictions
from routing import check_series_routing

from kumite.contracts import (
    ArtifactContract,
    ArtifactRule,
    CheckRecorder,
    JsonSchema,
    TableSchema,
    ValidatorContract,
)
from kumite.experiments import ExperimentRecord
from kumite.provenance import file_sha256
from kumite.quality_gates import SourceSpec, publish_export, verify_export
from kumite.runs import RunStore

REPO = ROOT.parents[1]
DATA = ROOT / "data"
SLUG = "rsna-2024-lumbar-spine-degenerative-classification"
SCRIPT = "submit.py"
SUBMISSION = "submission.csv"
RECIPE = "recipe.json"
CODE = ("dicom_io", "infer", "labels", "metric", "nets", "pipeline", "routing")

SCRIPT_TEXT = '''"""#067 提出スクリプト。Kaggle ではコンペデータと重みの Dataset を探し、ローカルでは引数で受け取る。"""
import sys
from pathlib import Path

if len(sys.argv) == 4:
    data, bundle, output = (Path(a) for a in sys.argv[1:])
else:
    inputs = Path("/kaggle/input")
    (data,) = {p.parent for p in inputs.rglob("test_series_descriptions.csv")}
    (bundle,) = {p.parent for p in inputs.rglob("recipe.json")}
    output = Path("submission.csv")
sys.path.insert(0, str(bundle))
import infer  # noqa: E402

infer.run(data, bundle / "models.pt", bundle / "recipe.json", output)
print(output)
'''


def validate_copy(path: Path, settings: Mapping[str, object]) -> Mapping[str, str]:
    """書き出したファイルが、封印した SHA-256 の元ファイルと同一であることを確かめる。"""
    expected = settings["sha256"]
    if file_sha256(path) != expected:
        raise ValueError(f"{path.name} が元ファイルと一致しません")
    return {path.name: str(expected)}


def validate_submission(path: Path, studies: list[int]) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    if lines[0].split(",") != COLUMNS:
        raise ValueError("提出ファイルの列が不正です")
    rows = [line.split(",") for line in lines[1:]]
    expected = sorted(f"{s}_{loc}" for s in studies for loc in LOCATIONS)
    if [r[0] for r in rows] != expected:
        raise ValueError("提出ファイルの row_id の集合または順序が不正です")
    probs = np.array([[float(v) for v in r[1:]] for r in rows]).reshape(
        len(studies), len(LOCATIONS), 3
    )
    validate_predictions(probs, len(studies))


def export(run_id: str, owner: str, phase: str) -> Path:
    inputs = audit_input()
    store = RunStore(ROOT)
    plan, receipt = selection_plan(phase), receipt_file(phase)
    winner_id = json.loads(receipt.read_text(encoding="utf-8"))["winner"]
    recipe_name = winner_id.split("-")[0]
    recipe = recipe_for(recipe_name)
    base_source = source_spec(recipe_name, inputs)
    export_files = tuple(
        f"{ROOT.relative_to(REPO).as_posix()}/src/{name}.py" for name in ("export", "infer")
    )
    dataset_id = f"{owner}/kumite-067-models-{run_id.lower()}"
    kernel_id = f"{owner}/kumite-067-final-{run_id.lower()}"
    test_series, _ = read_test_series(DATA / "test_series_descriptions.csv")
    test_studies = sorted(test_series)
    code_sha = {f"{name}.py": file_sha256(ROOT / "src" / f"{name}.py") for name in CODE}
    script_sha = hashlib.sha256(SCRIPT_TEXT.encode()).hexdigest()

    def write(directory: Path, winner: ExperimentRecord) -> None:
        if winner.run_id != winner_id:
            raise ValueError("選定記録の勝者と export 対象が一致しません")
        shutil.copyfile(store.artifact_path(winner_id, MODELS), directory / MODELS)
        (directory / RECIPE).write_text(
            json.dumps({**asdict(recipe), **asdict(ablation_for(recipe_name))}, sort_keys=True),
            encoding="utf-8",
        )
        for name in CODE:
            shutil.copyfile(ROOT / "src" / f"{name}.py", directory / f"{name}.py")
        (directory / SCRIPT).write_bytes(SCRIPT_TEXT.encode("utf-8"))
        infer_run(DATA, directory / MODELS, directory / RECIPE, directory / SUBMISSION)
        (directory / "kernel-metadata.json").write_text(
            json.dumps(
                {
                    "id": kernel_id,
                    "title": f"kumite-067-final-{run_id.lower()}",
                    "code_file": SCRIPT,
                    "language": "python",
                    "kernel_type": "script",
                    "is_private": True,
                    "enable_gpu": True,
                    "enable_internet": False,
                    "competition_sources": [SLUG],
                    "dataset_sources": [dataset_id],
                    "kernel_sources": [],
                }
            ),
            encoding="utf-8",
        )
        (directory / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "id": dataset_id,
                    "title": f"kumite-067-models-{run_id.lower()}",
                    "licenses": [{"name": "other"}],
                }
            ),
            encoding="utf-8",
        )

    def validate(directory: Path) -> None:
        validate_submission(directory / SUBMISSION, test_studies)
        kernel = json.loads((directory / "kernel-metadata.json").read_text(encoding="utf-8"))
        if (
            kernel["id"],
            kernel["dataset_sources"],
            kernel["is_private"],
            kernel["enable_internet"],
        ) != (
            kernel_id,
            [dataset_id],
            True,
            False,
        ):
            raise ValueError("Kaggle の提出メタデータが不正です")

    def check_outputs(directory: Path, recorder: CheckRecorder) -> None:
        models_sha = file_sha256(directory / MODELS)
        recorder.register_asset_hashes({"models": models_sha})
        recorder.run(
            "split_study_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": inputs.data_hash, "split_sha256": inputs.split_hash},
            check=lambda: check_study_disjoint(inputs.labels.study_ids, inputs.folds),
        )
        volumes = load(inputs, recorder)
        recorder.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={"cache_manifest_sha256": str(volumes.receipt["manifest_sha256"])},
            check=lambda: {"series": len(volumes.index), "training_cache_reverified": True},
        )
        states = torch.load(directory / MODELS, map_location="cpu", weights_only=True)

        def loaded() -> dict[str, object]:
            if set(states) != set(model_names(recipe)):
                raise ValueError("重み束の構成が選定 run と一致しません")
            return {"states": len(states), "winner": winner_id}

        recorder.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_hashes={"models": models_sha},
            check=loaded,
        )
        with TemporaryDirectory() as temp:
            local = Path(temp) / "local.csv"
            replay = Path(temp) / "replay.csv"
            inferred = infer_run(DATA, directory / MODELS, directory / RECIPE, local)
            recorder.run(
                "series_routing",
                kind="invariant",
                boundary="feature_build",
                subject_paths={"test_series": DATA / "test_series_descriptions.csv"},
                check=lambda: check_series_routing(
                    recipe.policy,
                    inferred.series,
                    inferred.counts,
                    inferred.studies,
                    inferred.assignment,
                ),
            )
            recorder.run(
                "pre_postprocess",
                kind="invariant",
                boundary="pre_postprocess",
                subject_hashes={"models": models_sha},
                check=lambda: {
                    **raw_report(inferred.raw, len(test_studies)),
                    "coverage": inferred.coverage,
                },
            )
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(directory / SCRIPT),
                    str(DATA),
                    str(directory),
                    str(replay),
                ],
                check=True,
            )
            recorder.verify_parity(
                "export_reload",
                boundary="export_reload",
                left=np.frombuffer((directory / SUBMISSION).read_bytes(), dtype=np.uint8),
                right=np.frombuffer(replay.read_bytes(), dtype=np.uint8),
                left_label="export_write_csv",
                right_label="isolated_script_csv",
                atol=0.0,
                rtol=0.0,
                subject_paths={
                    "models": directory / MODELS,
                    "script": directory / SCRIPT,
                    "sample_output": directory / SUBMISSION,
                },
            )
            if local.read_bytes() != replay.read_bytes():
                raise ValueError("ローカル推論と提出スクリプトの出力が一致しません")

    validator_source = SourceSpec(
        REPO,
        (*base_source.files, *export_files),
        {"schema": "lumbar-export-v1"},
        import_roots=base_source.import_roots,
    )
    rules: dict[str, ArtifactRule] = {
        name: ValidatorContract(
            f"copy_{name.replace('.', '_')}",
            validator_source,
            validate_copy,
            settings={"sha256": sha},
        )
        for name, sha in {**code_sha, SCRIPT: script_sha}.items()
    }
    rules[MODELS] = ValidatorContract(
        "copy_models",
        validator_source,
        validate_copy,
        settings={"sha256": store.record(winner_id).artifacts[MODELS]},
    )
    rules[RECIPE] = JsonSchema(
        required_keys=("mode", "policy", "reweight", "weighted_loss", "share_sides", "spinal_boost")
    )
    rules[SUBMISSION] = TableSchema(
        columns=tuple(COLUMNS),
        id_column="row_id",
        expected_ids=sorted(f"{s}_{loc}" for s in test_studies for loc in LOCATIONS),
        expected_rows=len(test_studies) * len(LOCATIONS),
    )
    rules["kernel-metadata.json"] = JsonSchema(required_keys=("id", "code_file", "dataset_sources"))
    rules["dataset-metadata.json"] = JsonSchema(required_keys=("id", "licenses"))
    contract = ArtifactContract(rules=rules, roles={MODELS: "model", SUBMISSION: "submission"})
    path = publish_export(
        store,
        run_id,
        plan=plan,
        receipt=receipt,
        assess=assessor(inputs),
        source=base_source,
        write=write,
        required_outputs=tuple(rules),
        validate_outputs=validate,
        export_files=export_files,
        check_outputs=check_outputs,
        artifact_contract=contract,
    )
    verify_export(
        RunStore(ROOT / "outputs" / "exports"),
        run_id,
        artifact_contract=contract,
        require_level="semantic_reverified",
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    parser.add_argument("--run-id", default="F00")
    parser.add_argument("--phase", choices=("p4", "p6"), default="p6")
    args = parser.parse_args()
    print(export(args.run_id, args.owner, args.phase))
