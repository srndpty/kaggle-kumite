"""確定済み export を Kaggle のアーカイブ展開仕様に合わせて配置する。"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from kumite.quality_gates import verify_export
from kumite.runs import RunStore

COMP = Path(__file__).resolve().parents[1]
ADAPTER = """
def kaggle_main(inputs=Path("/kaggle/input"), working=Path("/kaggle/working")):
    from hashlib import sha256
    from tempfile import TemporaryDirectory

    roots = [p.parent for p in inputs.rglob("sample_submission.csv")
             if (p.parent / "test_spectrograms").is_dir()]
    folders = [p.parent for p in inputs.rglob("fold-0.pt")]
    if len(roots) != 1 or len(folders) != 1:
        raise ValueError("Expected one competition input and one verified weight dataset")
    with TemporaryDirectory(dir=working) as temporary:
        bundle = Path(temporary) / "folds.zip"
        with ZipFile(bundle, "w") as archive:
            for name, expected in WEIGHTS.items():
                payload = (folders[0] / name).read_bytes()
                if sha256(payload).hexdigest() != expected:
                    raise ValueError(f"Checkpoint fingerprint differs: {name}")
                archive.writestr(name, payload)
        prediction = predict_submission(roots[0], bundle)
    prediction.write_csv(working / "submission.csv")


if __name__ == "__main__":
    kaggle_main()
"""


def deploy(export_id: str, dataset: str, kernel: str, output: Path) -> None:
    store = RunStore(COMP / "outputs" / "exports")
    record = verify_export(store, export_id)
    script = store.artifact_path(export_id, "infer.py").read_text(encoding="utf-8")
    names = tuple(f"fold-{i}.pt" for i in range(3))
    with ZipFile(store.artifact_path(export_id, "folds.zip")) as archive:
        payloads = {name: archive.read(name) for name in names}
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "deployment"
        write_deployment(staging, script, payloads, export_id, dataset, kernel, record.artifacts)
        staging.rename(output)


def write_deployment(
    output: Path,
    script: str,
    payloads: dict[str, bytes],
    export_id: str,
    dataset: str,
    kernel: str,
    artifacts: dict[str, str],
) -> None:
    engine, marker, _ = script.rpartition('if __name__ == "__main__":')
    if not marker:
        raise ValueError("確定済み推論コードの入口が見つかりません")
    weight_dir = output / "dataset"
    notebook_dir = output / "notebook"
    output.mkdir()
    weight_dir.mkdir()
    notebook_dir.mkdir()
    weights = {name: sha256(data).hexdigest() for name, data in payloads.items()}
    for name, payload in payloads.items():
        (weight_dir / name).write_bytes(payload)
    validated = engine + f"WEIGHTS = {weights!r}\n" + ADAPTER
    compile(validated, "infer.py", "exec")
    notebook_bytes = validated.encode("utf-8")
    (notebook_dir / "infer.py").write_bytes(notebook_bytes)
    for filename, metadata in (
        (
            weight_dir / "dataset-metadata.json",
            {
                "id": dataset,
                "title": f"Kumite {export_id} weights",
                "licenses": [{"name": "CC-BY-NC-4.0"}],
            },
        ),
        (
            notebook_dir / "kernel-metadata.json",
            {
                "id": kernel,
                "title": kernel.rsplit("/", 1)[-1],
                "code_file": "infer.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": False,
                "enable_internet": False,
                "competition_sources": ["hms-harmful-brain-activity-classification"],
                "dataset_sources": [dataset],
                "kernel_sources": [],
            },
        ),
        (
            output / "deployment-evidence.json",
            {
                "export": export_id,
                "export_artifacts": artifacts,
                "weights": weights,
                "notebook_sha256": sha256(notebook_bytes).hexdigest(),
                "dataset": dataset,
                "kernel": kernel,
            },
        ),
    ):
        filename.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_id")
    parser.add_argument("dataset")
    parser.add_argument("kernel")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    deploy(args.export_id, args.dataset, args.kernel, args.output)
