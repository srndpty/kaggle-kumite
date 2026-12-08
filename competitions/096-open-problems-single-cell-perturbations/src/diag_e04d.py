"""#096 診断対照実験 E04D: E04 と同一 MLP・ハイパラ・seed で損失関数だけを MSE に変更する。

K076 の因果的検証のため、E00（MSE Ridge）→ E04D（MSE MLP）→ E04（MRRMSE MLP）を切り分ける。
事前選定計画（P4: selection.toml / P6: selection-p6.toml）の historical verdict には影響しない診断 run。
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import experiment
import numpy as np
import torch
from features import FeatureSpec, fit_feature_transform
from metric import mrrmse
from models import MrrmseMlp, numpy_forward_mlp, runtime_environment_info
from prepare import load_dataset
from split import MAIN_SPLIT, build_splits, verify_no_target_pair_overlap

from kumite.crossfit import split_roles
from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
    verify_cv_run,
)
from kumite.runs import RunStore

COMPETITION_DIR = Path(__file__).resolve().parents[1]
DIAG_SOURCE_FILES = (
    "quality-gates.toml",
    "selection.toml",
    "src/diag_e04d.py",
    "src/experiment.py",
    "src/features.py",
    "src/metric.py",
    "src/models.py",
    "src/p6_experiment.py",
    "src/prepare.py",
    "src/split.py",
)


def _train_mlp_mse(
    x: np.ndarray,
    y: np.ndarray,
    *,
    hidden_dim: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """E04 と完全同一の MLP・初期化・最適化設定で、損失関数だけを MSE にして学習する。"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_info = runtime_environment_info(device)

    n_samples, in_dim = x.shape
    out_dim = y.shape[1]
    model = MrrmseMlp(in_dim, hidden_dim, out_dim, dropout).to(device)
    with torch.no_grad():
        mean_y = torch.as_tensor(np.mean(y, axis=0), dtype=torch.float32, device=device)
        model.fc2.bias.copy_(mean_y)

    x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    gen = torch.Generator(device="cpu").manual_seed(seed)

    model.train()
    eff_batch = max(1, min(batch_size, n_samples))
    for _ in range(epochs):
        perm = torch.randperm(n_samples, generator=gen)
        for start in range(0, n_samples, eff_batch):
            idx = perm[start : start + eff_batch].to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_t[idx])
            diff = pred - y_t[idx]
            loss = torch.mean(diff * diff)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    arrays = {
        "fc1_w": model.fc1.weight.detach().cpu().numpy().astype(np.float64),
        "fc1_b": model.fc1.bias.detach().cpu().numpy().astype(np.float64),
        "ln_w": model.ln.weight.detach().cpu().numpy().astype(np.float64),
        "ln_b": model.ln.bias.detach().cpu().numpy().astype(np.float64),
        "fc2_w": model.fc2.weight.detach().cpu().numpy().astype(np.float64),
        "fc2_b": model.fc2.bias.detach().cpu().numpy().astype(np.float64),
    }
    return arrays, env_info


def run_e04d_diagnostic(
    *,
    comp_dir: Path = COMPETITION_DIR,
    attempt: str | None = None,
) -> ExperimentRecord:
    """E04D（E04 同型 MLP + MSE 損失）を診断 run として Quality Gate v3 で公開・検証する。"""
    bundle = experiment.load_plan_bundle(comp_dir)
    common = bundle.common
    run_id = experiment.format_run_id("E04D", attempt, split_name=MAIN_SPLIT)

    dataset = load_dataset(comp_dir / "data")
    splits = build_splits(dataset, MAIN_SPLIT, seed=common.seed)
    roles = split_roles(dataset.n_train, splits)
    split_hash = array_sha256(roles)
    valid_mask = (roles == 2).any(axis=0)
    assess = experiment.make_assess_oof(dataset, splits)
    cv_contract = experiment.build_cv_contract(dataset)

    env_info = runtime_environment_info()
    diag_config: dict[str, object] = {
        "diagnostic": True,
        "name": "E04D",
        "description": "診断対照: E04 と同一 MLP・seed・ハイパラで損失関数だけを MSE に変更",
        "model_family": "mlp_mse",
        "loss": "mse",
        "split_version": MAIN_SPLIT,
        "common": common.to_dict(),
        "runtime_env": env_info,
    }
    source = SourceSpec(
        root=comp_dir,
        files=DIAG_SOURCE_FILES,
        settings=diag_config,
        import_roots=("src",),
        execution=ExecutionContract(
            data_hash=dataset.data_hash,
            training={
                "recipe": "E04D",
                "config": diag_config,
                "file_hashes": dataset.file_hashes,
            },
        ),
    )
    plan_for_gate = SelectionPlan(
        candidates=(run_id,),
        tolerance=0.0,
        score_basis="pooled",
        configuration=diag_config,
    )
    store = RunStore(comp_dir)
    feature_spec = FeatureSpec()

    t0 = time.perf_counter()
    with reserve_cv(store, run_id, source, {}, plan_for_gate) as (reservation, start):
        assert start.recorder is not None
        start.recorder.run(
            "split_no_target_celltype_compound_overlap",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": dataset.data_hash, "split_hash": split_hash},
            check=lambda: verify_no_target_pair_overlap(dataset, splits),
        )
        start.recorder.run(
            "feature_label_independence",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": dataset.data_hash, "split_hash": split_hash},
            check=lambda: experiment.check_features_label_independent(
                dataset, splits, feature_spec
            ),
        )

        oof = np.full((dataset.n_train, dataset.n_genes), np.nan, dtype=np.float64)
        test_preds = np.zeros((dataset.n_test, dataset.n_genes), dtype=np.float64)
        raw_blocks: list[np.ndarray] = []
        fold_scores: list[float] = []
        observed_env = env_info

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            tr_ct = [dataset.cell_type[int(i)] for i in tr_idx]
            tr_sm = [dataset.sm_name[int(i)] for i in tr_idx]
            tr_smi = [dataset.smiles[int(i)] for i in tr_idx]
            va_ct = [dataset.cell_type[int(i)] for i in va_idx]
            va_sm = [dataset.sm_name[int(i)] for i in va_idx]
            va_smi = [dataset.smiles[int(i)] for i in va_idx]

            ft = fit_feature_transform(tr_ct, tr_sm, tr_smi, feature_spec)
            x_tr = ft.transform(tr_ct, tr_sm, tr_smi)
            x_va = ft.transform(va_ct, va_sm, va_smi)
            x_te = ft.transform(dataset.test_cell_type, dataset.test_sm_name, dataset.test_smiles)

            arrays, observed_env = _train_mlp_mse(
                x_tr,
                dataset.y[tr_idx],
                hidden_dim=common.mlp_hidden_dim,
                dropout=common.mlp_dropout,
                epochs=common.mlp_epochs,
                batch_size=common.mlp_batch_size,
                lr=common.mlp_lr,
                weight_decay=common.mlp_weight_decay,
                seed=common.seed + fold_idx,
            )
            raw_va = numpy_forward_mlp(x_va, arrays)
            raw_te = numpy_forward_mlp(x_te, arrays)
            raw_blocks.append(raw_va)
            raw_blocks.append(raw_te)
            oof[va_idx] = raw_va
            test_preds += raw_te / float(len(splits))
            fold_scores.append(mrrmse(dataset.y[va_idx], raw_va))

        raw_concat = np.concatenate(raw_blocks, axis=0)
        start.recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": dataset.data_hash, "raw_preds": array_sha256(raw_concat)},
            check=lambda: experiment.check_finite_before_postprocess(
                raw_blocks, expected_cols=dataset.n_genes
            ),
        )

        oof_score = mrrmse(dataset.y[valid_mask], oof[valid_mask])
        elapsed = round(time.perf_counter() - t0, 3)

        record = ExperimentRecord(
            competition_id="096",
            run_id=run_id,
            split_version=MAIN_SPLIT,
            metric=bundle.metric,
            greater_is_better=bundle.higher_is_better,
            data_version="de_train-v1",
            fold_scores=fold_scores,
            oof_score=oof_score,
            model="mlp_mse:E04D",
            seed=common.seed,
            data_hash=dataset.data_hash,
            split_hash=split_hash,
            code_version=code_version(REPO_ROOT),
            hypothesis="診断対照: E04 と同一 MLP で損失関数だけを MSE に変更し、損失関数とモデル表現の寄与を切り分ける",
            changed_one_thing="E04 の損失関数のみを MRRMSE から MSE へ変更",
            params={"common": common.to_dict(), "loss": "mse", "runtime_env": observed_env},
            runtime_sec=elapsed,
        )

        def write_outputs(out_dir: Path) -> None:
            np.save(out_dir / "oof.npy", oof)
            np.save(out_dir / "test_pred.npy", test_preds)

        publish_gated_cv(
            store,
            reservation,
            record,
            write_outputs,
            source=source,
            before_training=start,
            assess=assess,
            artifact_contract=cv_contract,
            valid_masks={"oof.npy": valid_mask},
        )

    verify_cv_run(
        store,
        run_id,
        assess=assess,
        artifact_contract=cv_contract,
        valid_masks={"oof.npy": valid_mask},
        require_level="semantic_reverified",
    )
    return store.record(run_id)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#096 診断対照実験 E04D (MLP + MSE)")
    parser.add_argument("--attempt", default=None)
    args = parser.parse_args(argv)
    rec = run_e04d_diagnostic(attempt=args.attempt)
    print(
        f"PUBLISHED DIAG CV {rec.run_id}: {rec.metric}={rec.oof_score:.6f} "
        f"folds={[round(s, 6) for s in rec.fold_scores]} runtime={rec.runtime_sec}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
