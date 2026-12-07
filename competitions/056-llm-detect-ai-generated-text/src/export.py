"""選定を確定し、別操作で Kaggle Notebook とダミーテストの提出 CSV を書く。"""

import argparse
import json
from pathlib import Path

from model import CORPUS_NAME, SLUG, write_submission
from train import COMP, MODEL_DIR, TRIALS, load_cv, read_plan, source_spec

from kumite.kaggle_notebook import write_cpu_notebook
from kumite.quality_gates import (
    dense_oof,
    publish_export,
    select_runs,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

LOCAL_MODULES = ("data.py", "features.py", "model.py")


def _without_local_imports(text: str) -> str:
    kept: list[str] = []
    depth = 0
    for line in text.splitlines():
        if depth:
            depth += line.count("(") - line.count(")")
            continue
        if line.startswith(("from data ", "from features ")):
            depth = line.count("(") - line.count(")")
            continue
        kept.append(line)
    return "\n".join(kept)


def asset_dataset(owner: str) -> str:
    """distilgpt2 の重みと公式2課題の CSV を入れた非公開 Dataset。中身は assets.py が作る。"""
    return f"{owner}/kumite-056-assets"


def notebook_code(block: str, table_hash: str) -> str:
    chunks = [
        _without_local_imports((COMP / "src" / name).read_text(encoding="utf-8"))
        for name in LOCAL_MODULES
    ]
    chunks.append(
        "inputs = Path('/kaggle/input')\n"
        "write_submission("
        "find_one(inputs, 'test_essays.csv').parent, "
        f"find_one(inputs, {CORPUS_NAME!r}), {block!r}, "
        "Path('/kaggle/working/submission.csv'), Path('/kaggle/working/nll-cache'), "
        f"find_one(inputs, 'model.safetensors').parent, {table_hash!r})"
    )
    return "\n\n".join(chunks) + "\n"


def write_kernel(output: Path, block: str, table_hash: str, kernel: str, dataset: str) -> str:
    code = notebook_code(block, table_hash)
    write_cpu_notebook(output, code, kernel_id=kernel, title=kernel.split("/")[1], competition=SLUG)
    meta_path = output / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["dataset_sources"] = [dataset]
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return code


def validate_kernel(output: Path, code: str, kernel: str, dataset: str) -> None:
    notebook = json.loads((output / "submit.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((output / "kernel-metadata.json").read_text(encoding="utf-8"))
    cell = notebook["cells"][0]["source"]
    actual = "".join(cell) if isinstance(cell, list) else cell
    if actual != code:
        raise ValueError("Notebook のコードが生成時と一致しません")
    compile(code, "submit.ipynb", "exec")
    if meta["id"] != kernel or meta["title"] != kernel.split("/")[1]:
        raise ValueError("Notebook の識別子が一致しません")
    if meta["enable_internet"] is not False or meta["enable_gpu"] is not False:
        raise ValueError("提出 Notebook は CPU かつインターネット無効です")
    if meta["is_private"] is not True or meta["competition_sources"] != [SLUG]:
        raise ValueError("提出先のコンペ設定が一致しません")
    if meta["dataset_sources"] != [dataset]:
        raise ValueError("重みとコーパスの Dataset が設定されていません")
    frame_path = output / "submission.csv"
    import pandas as pd

    frame = pd.read_csv(frame_path)
    if list(frame.columns) != ["id", "generated"]:
        raise ValueError("提出列は id, generated です")
    scores = frame["generated"].to_numpy()
    if not len(frame) or frame["id"].duplicated().any():
        raise ValueError("提出の id が空か重複しています")
    if scores.dtype.kind not in "fc" or not (scores >= 0).all() or not (scores <= 1).all():
        raise ValueError("提出確率は 0 以上 1 以下が必要です")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "export"))
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--owner")
    parser.add_argument("--export-id")
    args = parser.parse_args()
    store = RunStore(COMP)
    plan_file = args.plan.resolve()
    plan = read_plan(plan_file)
    _, labels, splits, evaluation = load_cv("prompt-v1")
    assess = dense_oof(
        labels,
        splits,
        evaluation.score,
        expected_shape=(len(labels),),
        data_hash=evaluation.data_hash,
    )
    if args.action == "select":
        write_selection(args.receipt, select_runs(store, plan, assess))
        print(args.receipt)
        return
    if not args.owner or not args.export_id:
        parser.error("export には --owner と --export-id が必要です")
    selection = verify_selection(store, plan, args.receipt, assess)
    block, split_version, _, _ = TRIALS[selection.winner]
    if split_version != "prompt-v1":
        raise ValueError("最終提出は課題分割の候補だけを対象にします")
    kernel = f"{args.owner}/kumite-daigt-{args.export_id.lower()}"
    dataset = asset_dataset(args.owner)
    code = ""

    def write(output: Path, _winner: object) -> None:
        nonlocal code
        code = write_kernel(output, block, evaluation.data_hash, kernel, dataset)
        write_submission(
            COMP / "data",
            COMP / "data" / "external" / CORPUS_NAME,
            block,
            output / "submission.csv",
            COMP / "data" / "nll-cache",
            MODEL_DIR,
            evaluation.data_hash,
        )

    def validate(output: Path) -> None:
        validate_kernel(output, code, kernel, dataset)

    print(
        publish_export(
            store,
            args.export_id,
            plan=plan,
            receipt=args.receipt,
            assess=assess,
            source=source_spec(block, split_version, plan_file, evaluation.data_hash),
            write=write,
            required_outputs=("submit.ipynb", "kernel-metadata.json", "submission.csv"),
            validate_outputs=validate,
            export_files=(
                "competitions/056-llm-detect-ai-generated-text/src/export.py",
                "src/kumite/kaggle_notebook.py",
            ),
        )
    )


if __name__ == "__main__":
    main()
