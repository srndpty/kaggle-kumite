"""検証済み export からオフライン Kaggle 提出に使う資産を作る。"""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from prepare import COMP
from science import MODEL_FILES

from kumite.quality_gates import verify_export
from kumite.runs import RunStore

ATTRIBUTION = """OpenStax, Biology 2e, Chemistry 2e, and College Physics 2e.
Source URLs, revisions, and license URLs are recorded in asset-provenance.json.
The selected OpenStax editions are licensed CC BY-NC-SA 4.0.
The index adapts the text by filtering exercises and segmenting paragraphs.
https://creativecommons.org/licenses/by-nc-sa/4.0/

Google FLAN-T5 base model and tokenizer, Apache License 2.0.
https://huggingface.co/google/flan-t5-base
https://www.apache.org/licenses/LICENSE-2.0
"""
ASSETS = (*MODEL_FILES, "science.py", "science-assets.json", "index.json", "asset-provenance.json")


def launcher(source: bytes, fingerprints: dict[str, str]) -> str:
    # Kaggle expands uploaded ZIP files. Bind the mounted files to the sealed export.
    return f"""import hashlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

source = {source!r}
fingerprints = {fingerprints!r}
matches = list(Path("/kaggle/input").rglob("science-assets.json"))
if len(matches) != 1:
    raise ValueError("Expected one Kaggle science asset manifest")
assets = matches[0].parent
for name, expected in fingerprints.items():
    with (assets / name).open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError(f"Asset fingerprint differs: {{name}}")
with TemporaryDirectory() as folder:
    entry = Path(folder) / "predict.py"
    entry.write_bytes(source)
    subprocess.run([sys.executable, str(entry), "--assets", str(assets)], check=True)
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--kernel-only", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    run_id = f"F00-{args.attempt}"
    store = RunStore(COMP / "outputs" / "exports")
    record = verify_export(store, run_id)
    dataset = args.output / "dataset"
    kernel = args.output / "kernel"
    kernel.mkdir(parents=True)
    dataset_slug = f"{args.owner}/kumite-057-assets"
    suffix = "-cpu" if args.cpu else ""
    kernel_slug = f"{args.owner}/kumite-057-final{suffix}"
    if not args.kernel_only:
        dataset.mkdir()
        with ZipFile(dataset / "science-assets.zip", "x", compression=ZIP_DEFLATED) as archive:
            for name in ASSETS:
                archive.write(
                    store.artifact_path(run_id, name),
                    name,
                    compress_type=ZIP_STORED if name.endswith(".safetensors") else ZIP_DEFLATED,
                )
            archive.writestr("ATTRIBUTION.txt", ATTRIBUTION)
            archive.write(COMP / "notebooks" / "LICENSE-APACHE-2.0", "LICENSE-APACHE-2.0")
        metadata = {
            "title": "Kumite 057 frozen science exam assets",
            "id": dataset_slug,
            "licenses": [{"name": "other"}],
        }
        (dataset / "dataset-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (kernel / "predict.py").write_text(
        launcher(
            store.artifact_path(run_id, "predict.py").read_bytes(),
            {name: record.artifacts[name] for name in ASSETS},
        ),
        encoding="utf-8",
    )
    kernel_meta = {
        "id": kernel_slug,
        "title": "Kumite 057 final CPU" if args.cpu else "Kumite 057 final",
        "code_file": "predict.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": not args.cpu,
        "enable_internet": False,
        "dataset_sources": [dataset_slug],
        "competition_sources": ["kaggle-llm-science-exam"],
        "kernel_sources": [],
    }
    (kernel / "kernel-metadata.json").write_text(json.dumps(kernel_meta), encoding="utf-8")


if __name__ == "__main__":
    main()
