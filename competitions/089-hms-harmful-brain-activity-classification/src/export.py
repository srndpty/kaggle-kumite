"""選定済み３ fold をオフライン推論 Notebook として公開する。"""

import argparse
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from prepare import COMP, RAW, current
from train import assessor, read_plan, source, trial_of

from kumite.experiments import ExperimentRecord
from kumite.quality_gates import publish_export, verify_selection
from kumite.runs import RunStore

ENTRY = Path(__file__).with_name("infer.py")


def bundle_script() -> str:
    runtime = ENTRY.read_text(encoding="utf-8")
    runtime = "\n".join(
        line
        for line in runtime.splitlines()
        if not line.startswith(("from model import ", "from spectrogram import "))
    )
    files = [COMP / "src" / name for name in ("spectrogram.py", "model.py")]
    return "\n\n".join([*(path.read_text(encoding="utf-8") for path in files), runtime, ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--export-id", required=True)
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    plan = read_plan(plan_path)
    _, identity, rows = current()
    store = RunStore(COMP)
    assess = assessor(rows, identity)
    selection = verify_selection(store, plan, args.receipt, assess)
    names = tuple(f"fold-{i}.pt" for i in range(3))

    def write(path: Path, winner: ExperimentRecord) -> None:
        (path / "infer.py").write_text(bundle_script(), encoding="utf-8")
        with ZipFile(path / "folds.zip", "w", compression=ZIP_DEFLATED) as archive:
            for name in names:
                archive.write(store.artifact_path(winner.run_id, name), name)

    def validate(path: Path) -> None:
        with ZipFile(path / "folds.zip") as archive:
            if tuple(archive.namelist()) != names or any(
                archive.read(name) != store.artifact_path(selection.winner, name).read_bytes()
                for name in names
            ):
                raise ValueError("重みバンドルが CV 証跡と一致しません")
        script = (path / "infer.py").read_text(encoding="utf-8")
        if script != bundle_script():
            raise ValueError("Notebook がソースと一致しません")
        namespace: dict[str, Any] = {"__name__": "kumite_notebook_check"}
        exec(compile(script, str(path / "infer.py"), "exec"), namespace)
        namespace["predict_submission"](RAW, path / "folds.zip")
        if current()[1] != identity:
            raise ValueError("export 中に評価入力が変わりました")

    print(
        publish_export(
            store,
            args.export_id,
            plan=plan,
            receipt=args.receipt,
            assess=assess,
            source=source(plan_path, trial_of(selection.winner)),
            write=write,
            validate_outputs=validate,
            required_outputs=("infer.py", "folds.zip"),
        )
    )


if __name__ == "__main__":
    main()
