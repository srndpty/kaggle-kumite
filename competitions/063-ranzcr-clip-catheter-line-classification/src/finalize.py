"""選定確定と、封印済みモデルによる非公開 Notebook の生成・再検証。"""

import argparse
import hashlib
import inspect
import json
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from typing import Any

import core
import numpy as np
import pandas as pd
import torch
from audit import decode
from design import LABELS, ROOT, UID, checked_predictions, positive_weights
from experiment import (
    DATA,
    FILES,
    META,
    PLAN,
    STORE,
    assess,
    asset,
    contract,
    data,
    expected_inputs,
    invariant,
    source,
)

from kumite.contracts import ArtifactContract, JsonSchema, TableSchema, canonical_sha256
from kumite.experiments import ExperimentRecord
from kumite.kaggle_notebook import NotebookSpec, validate_notebook, write_notebook
from kumite.provenance import file_sha256
from kumite.quality_gates import (
    audit_export,
    create_export_recorder,
    publish_export,
    select_runs,
    verify_cv_run,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

RECEIPT = ROOT / "selection.json"
EXPORTS = RunStore(ROOT / "outputs/exports")
CSV = "submission.csv"
SLUG = ROOT.name[4:]
DATASET = "shion5/kumite-ranzcr-063-models"
SPEC = NotebookSpec(
    kernel_id="shion5/kumite-ranzcr-063-final",
    title="Kumite RANZCR 063 Final",
    competition_sources=(SLUG,),
    dataset_sources=(DATASET,),
    enable_gpu=True,
)


def notebook(run: str, size: int, hashes: dict[str, str], device: str = "cuda") -> str:
    # 既に封印した GPU 版と CPU 版のソースをそれぞれバイト単位で再生成する。
    transfer = {"cuda": ".cuda()", "cpu": ".to('cpu')"}[device]
    body = inspect.getsource(core).replace("from audit import decode", "")
    return (
        body
        + "\nfrom io import BytesIO\n"
        + inspect.getsource(decode)
        + f"""
import pandas as pd
import hashlib
from concurrent.futures import ThreadPoolExecutor

def predict(base, checkpoint_dir):
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    frame=pd.read_csv(base/'sample_submission.csv',dtype=str)
    labels={list(LABELS)!r}
    if list(frame.columns)!=['StudyInstanceUID',*labels] or frame.empty or not frame.iloc[:,0].is_unique or frame.iloc[:,0].isna().any():
        raise ValueError('sample')
    models=[]
    for k,(name,h) in enumerate({hashes!r}.items()):
        path=checkpoint_dir/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=h:
            raise ValueError(name)
        models.append(restore(path,k,{run!r},{size}){transfer}.to(memory_format=torch.channels_last))
    ids=frame.iloc[:,0].tolist()
    def read(uid):
        return pixels((base/'test'/(uid+'.jpg')).read_bytes(),uid,{size})
    preds=[]
    with torch.no_grad(),ThreadPoolExecutor(4) as pool:
        for i in range(0,len(frame),16):
            x=normalize(torch.from_numpy(np.stack(list(pool.map(read,ids[i:i+16])))){transfer})
            preds.append(aggregate([m(x) for m in models]).cpu().numpy())
    p=np.concatenate(preds)
    if p.shape!=(len(frame),11) or not np.isfinite(p).all() or p.min()<0 or p.max()>1:
        raise ValueError('predictions')
    return pd.concat([frame.iloc[:,:1],pd.DataFrame(p,columns=labels)],axis=1)

if __name__=='__main__':
    root=Path('/kaggle/input')
    base,=[p.parent for p in root.rglob('sample_submission.csv') if p.parent.name=={SLUG!r}]
    folder,=[p.parent for p in root.rglob('fold0.pt')]
    predict(base,folder).to_csv('submission.csv',index=False)
"""
    )


def local_test(
    folder: Path, run: str, size: int, ids: list[str], device: str
) -> tuple[np.ndarray, np.ndarray]:
    models = [
        core.restore(folder / name, k, run, size).to(device).to(memory_format=torch.channels_last)
        for k, name in enumerate(FILES)
    ]
    raw = []
    hashes = []
    with torch.no_grad():
        for start in range(0, len(ids), 16):
            images = []
            for uid in ids[start : start + 16]:
                content = (ROOT / "data/test" / f"{uid}.jpg").read_bytes()
                hashes.append((uid, hashlib.sha256(content).hexdigest()))
                images.append(core.pixels(content, uid, size))
            x = core.normalize(torch.from_numpy(np.stack(images)).to(device))
            raw.append(torch.stack([m(x).cpu() for m in models], 1))
    if canonical_sha256(hashes) != META["test"]["hash"]:
        raise ValueError("公開画像が変化")
    logits = torch.cat(raw)
    return logits.numpy(), core.aggregate(list(logits.unbind(1))).numpy()


def finalize(action: str, export_id: str) -> None:
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    _, y, f, g = data()
    scorer = assess(y, f)
    for r in PLAN.candidates:
        verify_cv_run(
            STORE,
            r,
            scorer,
            artifact_contract=contract(len(y), r, STORE.record(r).params["size"]),
            require_level="semantic_reverified",
        )
    if action == "select":
        result = select_runs(STORE, PLAN, scorer)
        print(result.scores, result.winner)
        write_selection(RECEIPT, result)
        return
    chosen = verify_selection(STORE, PLAN, RECEIPT, scorer)
    run = chosen.winner
    record = STORE.record(run)
    cfg = record.params
    size = cfg["size"]
    hashes = {name: record.artifacts[name] for name in FILES}
    cpu = export_id == "cpu"
    device = "cpu" if cpu else "cuda"
    nb_spec = (
        replace(
            SPEC,
            kernel_id="shion5/kumite-ranzcr-063-cpu",
            title="Kumite RANZCR 063 CPU",
            enable_gpu=False,
        )
        if cpu
        else SPEC
    )
    script = notebook(run, size, hashes, device)
    ids = pd.read_csv(ROOT / "data/sample_submission.csv", dtype=str)[UID].to_numpy()
    schemas = ArtifactContract(
        rules={
            **{n: contract(len(y), run, size).rules[n] for n in FILES},
            CSV: TableSchema(
                columns=(UID, *LABELS),
                id_column=UID,
                expected_ids=ids.tolist(),
                expected_rows=len(ids),
                finite_numeric_columns=LABELS,
                numeric_bounds={label: (0.0, 1.0) for label in LABELS},
            ),
            "kernel-metadata.json": JsonSchema(required_keys=("id", "is_private")),
            "submit.ipynb": JsonSchema(required_keys=("cells",)),
        },
        roles={**{name: "model" for name in FILES}, CSV: "submission"},
    )
    if action == "export":
        spec = source(cfg)
        files = (f"competitions/{ROOT.name}/src/finalize.py", "src/kumite/kaggle_notebook.py")
        rec = create_export_recorder(STORE, export_id, spec, export_files=files)
        original = []

        def write(path: Path, winner: ExperimentRecord) -> None:
            if winner.run_id != run:
                raise ValueError("選定不一致")
            asset(rec)
            for name in FILES:
                copyfile(STORE.artifact_path(run, name), path / name)
                if file_sha256(path / name) != hashes[name]:
                    raise ValueError(name)

            def loaded() -> None:
                for k, name in enumerate(FILES):
                    core.restore(path / name, k, run, size)

            rec.run(
                "model_load",
                kind="invariant",
                boundary="model_load",
                check=loaded,
                subject_hashes=hashes,
            )
            invariant(
                rec,
                "patient_group_disjoint",
                all(not set(g[f == k]) & set(g[f != k]) for k in range(3)),
            )
            invariant(
                rec,
                "identical_jpeg_group_disjoint",
                len(np.unique(g)) == META["independent_groups"]
                and all(len(set(f[g == unit])) == 1 for unit in set(g)),
            )
            invariant(
                rec,
                "each_fold_binary_support",
                all(np.all(np.ptp(y[f == k], axis=0) > 0) for k in range(3)),
            )
            invariant(
                rec,
                "positive_weights_train_only",
                all(
                    np.array_equal(positive_weights(y, f, k), META["folds"][k]["positive_weights"])
                    for k in range(3)
                ),
            )
            steps = json.loads(STORE.artifact_path(run, "steps.json").read_text())["folds"]
            invariant(
                rec,
                "outer_validation_label_independence",
                [step["inputs"] for step in steps] == expected_inputs(y, f, cfg["weighted"]),
            )
            invariant(
                rec,
                "checkpoint_export_policy",
                all(hashes[n] == file_sha256(path / n) for n in FILES)
                and cfg["export"] == dict(PLAN.configuration or {})["export"]
                and cfg["epochs"] == 5,
            )
            z, p = local_test(path, run, size, ids.tolist(), device)
            invariant(rec, "raw_logits_finite", bool(np.isfinite(z).all()))

            def post() -> None:
                np.testing.assert_allclose(p, torch.tensor(z).sigmoid().mean(1).numpy(), atol=1e-7)

            rec.run(
                "pre_postprocess",
                kind="invariant",
                boundary="pre_postprocess",
                check=post,
                subject_hashes={"data_hash": DATA},
            )
            # checked_predictions は CSV と同じ float64 で比較する。推論は FP32。
            original.append(p.astype(np.float64))
            write_notebook(path, script, nb_spec)
            scope: dict[str, Any] = {"__name__": "local"}
            exec(validate_notebook(path, script, nb_spec), scope)
            frame = scope["predict"](ROOT / "data", path)
            values = checked_predictions(frame, ids)
            invariant(
                rec,
                "image_identity_and_label_order",
                values.shape == p.shape and len(ids) == META["test"]["n"],
            )
            rec.verify_parity(
                "execution_path_parity",
                boundary="pre_postprocess",
                left_label="ローカル",
                left=original[0],
                right_label="Notebook",
                right=values,
                subject_hashes=hashes,
                atol=1e-6,
            )
            frame.to_csv(path / CSV, index=False)

        def validate(path: Path) -> None:
            validate_notebook(path, script, nb_spec)
            values = checked_predictions(pd.read_csv(path / CSV), ids)
            rec.verify_parity(
                "export_reload",
                boundary="export_reload",
                left_label="元モデル",
                left=original[0],
                right_label="Notebook 出力再読込",
                right=values,
                subject_paths={name: path / name for name in (*FILES, CSV)},
                atol=1e-6,
            )

        publish_export(
            STORE,
            export_id,
            plan=PLAN,
            receipt=RECEIPT,
            assess=scorer,
            source=spec,
            write=write,
            required_outputs=tuple(schemas.rules),
            validate_outputs=validate,
            export_files=files,
            recorder=rec,
            artifact_contract=schemas,
        )
    report = audit_export(
        EXPORTS,
        export_id,
        expected_selection=chosen,
        artifact_contract=schemas,
        require_level="semantic_reverified",
    )
    folder = EXPORTS.artifact_path(export_id, CSV).parent
    validate_notebook(folder, script, nb_spec)
    checked_predictions(pd.read_csv(folder / CSV), ids)
    print(report.level, report.unverified_aspects, folder)
    if action == "stage":
        dst = ROOT / "outputs" / ("deploy-" + export_id)
        models = dst / "models"
        nb = dst / "notebook"
        models.mkdir(parents=True)
        nb.mkdir()
        for name in FILES:
            copyfile(folder / name, models / name)
            if file_sha256(models / name) != hashes[name]:
                raise ValueError(name)
        for name in ("submit.ipynb", "kernel-metadata.json"):
            copyfile(folder / name, nb / name)
        validate_notebook(nb, script, nb_spec)
        (models / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "id": DATASET,
                    "title": "Kumite RANZCR 063 Models",
                    "licenses": [{"name": "other"}],
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("select", "export", "verify", "stage"))
    parser.add_argument("--export-id", choices=("final", "cpu"), default="final")
    args = parser.parse_args()
    finalize(args.action, args.export_id)
