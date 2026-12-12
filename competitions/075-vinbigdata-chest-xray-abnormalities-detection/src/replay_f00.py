"""Re-audit the published F00-r3 with its exact source bytes in an isolated checkout."""

import argparse
import base64
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from kumite.provenance import file_sha256

COMP = Path(__file__).resolve().parents[1]
REPO = COMP.parents[1]
SNAPSHOTS = {
    "src/export075.py": (
        "F00-r3-export075.py.b64",
        "0f03c7723a0548ad836d9908321d54430eba771205a399742780d7f09278169d",
    ),
    "registration.json": (
        "F00-r3-registration.json.b64",
        "a628a0b9e5b03eccf913b6e538c41e0464781b36e79e0cf9c1a530f1f6d1b1b7",
    ),
    "review-eda.json": (
        "F00-r3-review-eda.json.b64",
        "0f1003b60c7951308eac1d94beb242911974339491d2abdc256e12e9863ea1ee",
    ),
}


def protected(root: Path) -> dict[str, str]:
    paths = [
        *sorted((root / "outputs/exports/outputs/runs/F00-r3").iterdir()),
        *sorted((root / "outputs/selection").glob("*.json")),
        root / "outputs/exports/experiments.jsonl",
        root / "experiments.jsonl",
    ]
    return {p.relative_to(root).as_posix(): file_sha256(p) for p in paths}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--verify-analysis", action="store_true")
    parser.add_argument("--assets", type=Path, default=COMP)
    for name in ("annotations", "split", "archive", "weights", "sample", "test-inventory"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    assets = args.assets.resolve()
    before = protected(assets)
    relative = COMP.relative_to(REPO)
    # A same-volume temporary directory enables hard links for multi-GB read-only evidence.
    with tempfile.TemporaryDirectory(prefix="kumite-075-audit-", dir=assets.parent) as temp:
        repo = Path(temp)
        archive = repo / "source.zip"
        subprocess.run(
            ["git", "archive", "--format=zip", "--output", str(archive), args.ref],
            cwd=REPO,
            check=True,
        )
        shutil.unpack_archive(archive, repo)
        comp = repo / relative
        shutil.copytree(assets / "outputs", comp / "outputs", copy_function=os.link)
        command = [
            sys.executable,
            "-B",
            str(comp / "src/export075.py"),
            "audit",
            "--run-id",
            "F00-r3",
        ]
        for name in ("annotations", "split", "archive", "weights", "sample", "test_inventory"):
            command.extend(("--" + name.replace("_", "-"), str(getattr(args, name).resolve())))
        env = dict(os.environ, PYTHONPATH=str(repo / "src"), PYTHONIOENCODING="utf-8")
        # zip extraction preserves Git bytes. The negative control must fail for the sealed contract.
        failed = subprocess.run(command, cwd=repo, env=env, capture_output=True, encoding="utf-8")
        if failed.returncode == 0 or "ArtifactContract" not in failed.stderr:
            raise RuntimeError(f"LF control did not fail at the sealed contract\n{failed.stderr}")
        if protected(assets) != before or protected(comp) != before:
            raise RuntimeError("LF rejection modified protected evidence")
        for name, (blob, sha256) in SNAPSHOTS.items():
            original = comp / name
            snapshot = base64.b64decode(
                (comp / "evidence" / blob).read_bytes().strip(), validate=True
            )
            if hashlib.sha256(snapshot).hexdigest() != sha256:
                raise ValueError(f"published source snapshot SHA-256 mismatch: {name}")
            if snapshot.replace(b"\r\n", b"\n") != original.read_bytes():
                raise ValueError(
                    f"published source and Git source differ beyond line endings: {name}"
                )
            original.write_bytes(snapshot)
        negative = [*command]
        negative[2] = str(comp / "src/audit_entry075.py")
        subprocess.run(negative, cwd=repo, env=env, check=True)
        if protected(assets) != before or protected(comp) != before:
            raise RuntimeError("alternate receipt rejection modified protected evidence")
        subprocess.run(command, cwd=repo, env=env, check=True)
        if args.verify_analysis:
            analysis = [
                sys.executable,
                "-B",
                str(comp / "src/review075.py"),
                "verify",
                "--manifest",
                str(comp / "p7-review-supplement.json"),
            ]
            for name in ("annotations", "split", "archive", "weights"):
                analysis.extend(("--" + name, str(getattr(args, name).resolve())))
            subprocess.run(analysis, cwd=repo, env=env, check=True)
        if protected(assets) != before or protected(comp) != before:
            raise RuntimeError("official re-audit modified protected evidence")
        print("semantic_reverified; LF control rejected; protected hashes unchanged")


if __name__ == "__main__":
    main()
