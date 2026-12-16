"""選定済み勝者の検証済み保存予測から submission.csv.zip を生成・監査する export 入口。"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
from artifacts import CITE_TEST, CITE_TEST_FOLDS_RAW, MULTI_BASIS, MULTI_TEST_Z
from cache import CACHE_DIR, EvalIndexSpec, load_cache
from experiment import (
    PLANS,
    RECIPES,
    REPO,
    ROOT,
    SOURCES,
    finalize_cite_test_from_folds,
    make_assessor,
    receipt_file,
    selection_plan,
    source_spec,
    verify_eval_index_invariant,
    verify_target_basis_hashes,
)
from folds import (
    check_donor_group_disjoint,
    combined_split_hash,
    make_donor_splits,
    make_multi_eval_mask,
)
from inputs import DATA, N_EVAL_ROWS, audit_input, sparse_shape
from metric import check_low_rank_pre_postprocess, row_zscore, validate_finite_matrix

from kumite.contracts import ArtifactContract, CheckRecorder, ValidatorContract
from kumite.experiments import ExperimentRecord
from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import (
    CV_EVIDENCE,
    SourceSpec,
    audit_export,
    publish_export,
    verify_selection,
)
from kumite.runs import RunStore

SUBMISSION_ZIP = "submission.csv.zip"
SUBMISSION_CSV = "submission.csv"


def verify_exported_target_transform(
    *,
    cv_store: RunStore,
    winner_id: str,
    expected_split_hash: str,
    multi_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, object]:
    """勝者 CV run の cv_evidence.json と multi_basis.npz から target_transform_train_only を fail-closed 照合する（P1-3）。"""
    ev_path = cv_store.runs_dir / winner_id / CV_EVIDENCE
    if not ev_path.is_file():
        raise FileNotFoundError(f"勝者 CV 証跡が見つかりません: {ev_path}")
    ev = json.loads(ev_path.read_text(encoding="utf-8"))

    rec = ev.get("record")
    if not isinstance(rec, dict) or rec.get("run_id") != winner_id:
        raise ValueError(f"CV 証跡の run_id が勝者と一致しません: {winner_id}")
    if rec.get("split_hash") != expected_split_hash:
        raise ValueError("CV 証跡の split_hash が現在の active split と一致しません")

    assurance = ev.get("assurance")
    checks = assurance.get("checks") if isinstance(assurance, dict) else None
    if not isinstance(checks, list):
        raise ValueError("CV 証跡に assurance.checks が含まれていません")
    passed = [
        c
        for c in checks
        if isinstance(c, dict)
        and c.get("name") == "target_transform_train_only"
        and c.get("status") == "passed"
    ]
    if not passed:
        raise ValueError("勝者 CV 証跡で target_transform_train_only の通過が確認できません")

    artifacts = ev.get("artifacts")
    if not isinstance(artifacts, dict) or MULTI_BASIS not in artifacts:
        raise ValueError("CV 証跡に multi_basis.npz のハッシュが封印されていません")
    basis_path = cv_store.artifact_path(winner_id, MULTI_BASIS)
    actual_basis_file_sha = file_sha256(basis_path)
    if actual_basis_file_sha != artifacts[MULTI_BASIS]:
        raise ValueError("multi_basis.npz の SHA-256 が CV 証跡と一致しません")

    with np.load(basis_path) as b:
        verify_target_basis_hashes(
            multi_splits,
            b["components"],
            b["means"],
            b["train_indices_hashes"],
            b["basis_hashes"],
        )
    return {
        "winner_id": winner_id,
        "cv_evidence_sha256": file_sha256(ev_path),
        "multi_basis_sha256": actual_basis_file_sha,
    }


def compute_multi_submission_values(
    *,
    multi_test_z: np.ndarray,
    multi_components: np.ndarray,
    multi_means: np.ndarray,
    eval_index: Mapping[str, np.ndarray],
    chunk_cells: int = 1024,
) -> tuple[np.ndarray, int]:
    """Multiome 評価細胞の原空間復元・行標準化・fold 平均・評価座標抽出を共通化し、.6f 提出精度の定数行数も返す（P2-2）。"""
    n_folds = int(multi_test_z.shape[0])
    m_rids = eval_index["multi_row_ids"]
    m_cidx = eval_index["multi_cell_idx"]
    m_gidx = eval_index["multi_gene_idx"]
    order = np.argsort(m_cidx, kind="mergesort")
    sorted_c = m_cidx[order]
    sorted_g = m_gidx[order]
    unique_cells, starts, counts = np.unique(sorted_c, return_index=True, return_counts=True)

    sorted_vals = np.empty(len(m_rids), dtype=np.float32)
    const_rows_6f = 0
    for b_start in range(0, len(unique_cells), chunk_cells):
        b_end = min(b_start + chunk_cells, len(unique_cells))
        batch_cells = unique_cells[b_start:b_end]
        acc = np.zeros((len(batch_cells), multi_means.shape[1]), dtype=np.float64)
        for fold in range(n_folds):
            raw_chunk = multi_test_z[fold, batch_cells].astype(np.float64) @ multi_components[
                fold
            ].astype(np.float64) + multi_means[fold][None, :].astype(np.float64)
            acc += row_zscore(raw_chunk) / n_folds
        acc32 = acc.astype(np.float32)
        for local_i in range(len(batch_cells)):
            pos = int(starts[b_start + local_i])
            cnt = int(counts[b_start + local_i])
            vals = acc32[local_i, sorted_g[pos : pos + cnt]]
            sorted_vals[pos : pos + cnt] = vals
            rounded = np.round(vals.astype(np.float64), 6)
            if float(np.ptp(rounded)) == 0.0:
                const_rows_6f += 1

    out_vals = np.empty(len(m_rids), dtype=np.float32)
    out_vals[order] = sorted_vals
    return out_vals, const_rows_6f


def assemble_submission_vector(
    *,
    cite_test: np.ndarray,
    multi_test_z: np.ndarray,
    multi_components: np.ndarray,
    multi_means: np.ndarray,
    eval_index: Mapping[str, np.ndarray],
    chunk_cells: int = 1024,
) -> np.ndarray:
    """検証済みの CITE/Multiome テスト予測から evaluation_ids 順の 1 次元予測ベクトルを構築する。"""
    cite_test = validate_finite_matrix(cite_test, name="cite_test")
    n_eval = len(eval_index["cite_row_ids"]) + len(eval_index["multi_row_ids"])
    preds = np.full(n_eval, np.nan, dtype=np.float32)

    c_rids = eval_index["cite_row_ids"]
    c_flat = eval_index["cite_flat_idx"]
    preds[c_rids] = cite_test.reshape(-1)[c_flat].astype(np.float32, copy=False)

    multi_vals, const_rows_6f = compute_multi_submission_values(
        multi_test_z=multi_test_z,
        multi_components=multi_components,
        multi_means=multi_means,
        eval_index=eval_index,
        chunk_cells=chunk_cells,
    )
    if const_rows_6f > 0:
        raise ValueError(
            f"提出精度 (.6f) で定数行となる Multiome 評価細胞が {const_rows_6f} 件あります"
        )
    preds[eval_index["multi_row_ids"]] = multi_vals

    if not np.all(np.isfinite(preds)):
        raise ValueError("構築した提出予測ベクトルに未充填または非有限値があります")
    return preds


def write_submission_zip(path: Path, preds: np.ndarray, *, chunk_rows: int = 1_000_000) -> None:
    """row_id,target の CSV を ZIP 圧縮して書き出す。"""
    if preds.ndim != 1 or not np.all(np.isfinite(preds)):
        raise ValueError("提出予測ベクトルが不正です")
    with (
        zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf,
        zf.open(SUBMISSION_CSV, "w") as raw_out,
    ):
        buf = io.TextIOWrapper(raw_out, encoding="utf-8", newline="\n")
        buf.write("row_id,target\n")
        n = len(preds)
        for start in range(0, n, chunk_rows):
            end = min(start + chunk_rows, n)
            lines = [f"{i},{v:.6f}\n" for i, v in enumerate(preds[start:end], start=start)]
            buf.writelines(lines)
        buf.flush()


def validate_submission_zip(path: Path, settings: Mapping[str, object]) -> Mapping[str, str]:
    """submission.csv.zip のヘッダ・行数・row_id 連番・有限性を読み取り専用で検証する。"""
    expected_rows = int(settings["expected_rows"])  # type: ignore[arg-type]
    with zipfile.ZipFile(path, "r") as zf:
        if zf.namelist() != [SUBMISSION_CSV]:
            raise ValueError(f"ZIP 内ファイル構成が不正です: {zf.namelist()}")
        with zf.open(SUBMISSION_CSV, "r") as raw_in:
            text_in = io.TextIOWrapper(raw_in, encoding="utf-8")
            header = text_in.readline().strip()
            if header != "row_id,target":
                raise ValueError(f"ヘッダが不正です: {header}")
            count = 0
            for line in text_in:
                rid_s, val_s = line.strip().split(",")
                if int(rid_s) != count:
                    raise ValueError(f"row_id 連番不一致: expected={count}, got={rid_s}")
                val = float(val_s)
                if not np.isfinite(val):
                    raise ValueError(f"row_id={count} に非有限値があります")
                count += 1
            if count != expected_rows:
                raise ValueError(f"行数不一致: expected={expected_rows}, got={count}")
    return {path.name: file_sha256(path)}


def export_contract(*, expected_rows: int = N_EVAL_ROWS, root: Path = ROOT) -> ArtifactContract:
    rel_prefix = root.relative_to(REPO).as_posix()
    kumite_files = tuple(
        sorted(p.relative_to(REPO).as_posix() for p in (REPO / "src/kumite").glob("*.py"))
    )
    export_files = tuple(
        sorted([*(f"{rel_prefix}/{rel}" for rel in (*SOURCES, "src/export.py")), *kumite_files])
    )
    validator = ValidatorContract(
        validator_id="multimodal_submission_zip_v1",
        validate=validate_submission_zip,
        source=SourceSpec(
            REPO,
            export_files,
            {"kind": "multimodal_submission_zip_v1"},
            import_roots=("src", f"{rel_prefix}/src"),
        ),
        settings={"expected_rows": expected_rows},
    )
    return ArtifactContract(
        rules={SUBMISSION_ZIP: validator},
        allow_extra=False,
        roles={SUBMISSION_ZIP: "submission"},
    )


def build_export_check_outputs(
    *,
    cv_store: RunStore,
    winner_id: str,
    data_hash: str,
    split_hash: str,
    cite_donors: np.ndarray,
    cite_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_donors: np.ndarray,
    multi_splits: list[tuple[np.ndarray, np.ndarray]],
    eval_index: Mapping[str, np.ndarray],
    eval_index_sha256: str,
    eval_csv_sha256: str,
    eval_alignment_evidence: Mapping[str, object],
    eval_spec: EvalIndexSpec,
    verify_cache_fn: Callable[[CheckRecorder], None],
) -> Callable[[Path, CheckRecorder], None]:
    """Export 時の全必須不変条件・生予測境界検査を組み立てる（本番・合成テスト共通）。"""

    def check_outputs(stage: Path, recorder: CheckRecorder) -> None:
        del stage
        verify_cache_fn(recorder)

        def _check_donors() -> None:
            check_donor_group_disjoint(cite_donors, cite_splits)
            check_donor_group_disjoint(multi_donors, multi_splits)

        recorder.run(
            "donor_group_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": data_hash},
            check=_check_donors,
        )

        # 勝者 CV 証跡と multi_basis.npz のハッシュ・train_indices を fail-closed 照合
        basis_sha = file_sha256(cv_store.artifact_path(winner_id, MULTI_BASIS))
        recorder.run(
            "target_transform_train_only",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": data_hash, "multi_basis_sha256": basis_sha},
            check=lambda: verify_exported_target_transform(
                cv_store=cv_store,
                winner_id=winner_id,
                expected_split_hash=split_hash,
                multi_splits=multi_splits,
            ),
        )

        # P1-1: 元 CSV 全件照合証跡 + 構造検査を fail-closed 照合
        recorder.run(
            "evaluation_id_alignment",
            kind="invariant",
            boundary="prepare",
            subject_hashes={
                "data_hash": data_hash,
                "eval_csv_sha256": eval_csv_sha256,
                "eval_index_sha256": eval_index_sha256,
            },
            check=lambda: verify_eval_index_invariant(
                eval_index,
                eval_spec,
                alignment_evidence=eval_alignment_evidence,
                expected_eval_csv_sha256=eval_csv_sha256,
                expected_eval_index_sha256=eval_index_sha256,
            ),
        )

        # P2-1 & P2-2: CITE fold 別生予測の検査＋cite_test 導出一致＋Multiome 復元・.6f 提出精度定数行検査
        cite_test = np.load(cv_store.artifact_path(winner_id, CITE_TEST))
        cite_test_folds_raw = np.load(cv_store.artifact_path(winner_id, CITE_TEST_FOLDS_RAW))
        multi_test_z = np.load(cv_store.artifact_path(winner_id, MULTI_TEST_Z))
        with np.load(cv_store.artifact_path(winner_id, MULTI_BASIS)) as b:
            components = b["components"]
            means = b["means"]
        eval_cells = np.unique(eval_index["multi_cell_idx"])

        def _check_pre_post_export() -> dict[str, object]:
            cite_min_std = float("inf")
            for fold in range(int(cite_test_folds_raw.shape[0])):
                raw_f = validate_finite_matrix(
                    cite_test_folds_raw[fold], name="cite_test_folds_raw"
                )
                stds = np.std(raw_f.astype(np.float64), axis=1)
                cmin = float(np.min(stds))
                if cmin <= 1e-8:
                    raise ValueError(f"cite_test_folds_raw fold={fold} に定数行があります")
                cite_min_std = min(cite_min_std, cmin)

            expected_cite = finalize_cite_test_from_folds(cite_test_folds_raw)
            if not np.allclose(cite_test, expected_cite, rtol=1e-6, atol=1e-6):
                raise ValueError(
                    "cite_test.npy が検証済みの cite_test_folds_raw.npy からの導出結果と一致しません"
                )

            multi_min_std = float("inf")
            n_folds = int(multi_test_z.shape[0])
            for fold in range(n_folds):
                res = check_low_rank_pre_postprocess(
                    multi_test_z[fold, eval_cells], components[fold], means[fold]
                )
                multi_min_std = min(multi_min_std, float(res["min_row_std"]))  # type: ignore[arg-type]

            _, final_const_rows = compute_multi_submission_values(
                multi_test_z=multi_test_z,
                multi_components=components,
                multi_means=means,
                eval_index=eval_index,
            )
            if final_const_rows > 0:
                raise ValueError(
                    f"最終 fold 平均後の Multiome 評価部分集合 (.6f) に定数行が {final_const_rows} 件あります"
                )

            return {
                "cite_raw_min_std": cite_min_std,
                "multi_test_recon_min_std": multi_min_std,
                "multi_final_const_rows_6f": final_const_rows,
                "n_eval_cells": len(eval_cells),
            }

        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": data_hash,
                "cite_test_array": array_sha256(cite_test),
                "cite_test_folds_raw_array": array_sha256(cite_test_folds_raw),
                "multi_test_z_array": array_sha256(multi_test_z),
                "multi_basis_sha256": basis_sha,
            },
            check=_check_pre_post_export,
        )

    return check_outputs


def run_export(export_id: str, *, phase: str = "p4") -> Path:
    manifest = audit_input(DATA)
    cv_store = RunStore(ROOT)
    export_store = RunStore(ROOT / "outputs" / "exports")
    plan = selection_plan(phase)
    rec_path = receipt_file(phase)
    winner_id = str(json.loads(rec_path.read_text(encoding="utf-8"))["winner"])
    recipe_name = winner_id.split("-")[0]
    recipe = RECIPES[recipe_name]
    base_source = source_spec(recipe, manifest)
    rel_prefix = ROOT.relative_to(REPO).as_posix()
    export_files = (f"{rel_prefix}/src/export.py",)

    cached = load_cache(manifest, cache_dir=CACHE_DIR, read_only=True)
    cite_splits = make_donor_splits(cached.cite_donors)
    multi_splits = make_donor_splits(cached.multi_donors)
    cite_y = cached.load_cite_train_y()
    multi_y = cached.load_multi_train_y()
    n_multi_tr, n_multi_t = sparse_shape(multi_y)
    multi_eval_mask = make_multi_eval_mask(n_multi_tr, n_multi_t)
    split_hash = combined_split_hash(
        cached.cite_donors, cite_splits, cached.multi_donors, multi_splits, multi_eval_mask
    )
    assess = make_assessor(
        cite_y=cite_y,
        cite_splits=cite_splits,
        multi_y=multi_y,
        multi_splits=multi_splits,
        multi_eval_mask=multi_eval_mask,
        expected_data_hash=manifest.data_hash,
        expected_split_hash=split_hash,
    )
    contract = export_contract(expected_rows=N_EVAL_ROWS)
    eval_idx = cached.load_eval_index()
    eval_spec = EvalIndexSpec(
        n_cite_test=cached.n_cite_test,
        n_cite_targets=cite_y.shape[1],
        n_multi_test=cached.n_multi_test,
        n_multi_targets=n_multi_t,
    )

    def write(stage: Path, winner: ExperimentRecord) -> None:
        cite_test = np.load(cv_store.artifact_path(winner.run_id, CITE_TEST))
        multi_test_z = np.load(cv_store.artifact_path(winner.run_id, MULTI_TEST_Z))
        with np.load(cv_store.artifact_path(winner.run_id, MULTI_BASIS)) as b:
            components = b["components"]
            means = b["means"]
        preds = assemble_submission_vector(
            cite_test=cite_test,
            multi_test_z=multi_test_z,
            multi_components=components,
            multi_means=means,
            eval_index=eval_idx,
        )
        write_submission_zip(stage / SUBMISSION_ZIP, preds)

    def _verify_cache(rec: CheckRecorder) -> None:
        load_cache(manifest, cache_dir=CACHE_DIR, recorder=rec, read_only=True)

    check_outputs = build_export_check_outputs(
        cv_store=cv_store,
        winner_id=winner_id,
        data_hash=manifest.data_hash,
        split_hash=split_hash,
        cite_donors=cached.cite_donors,
        cite_splits=cite_splits,
        multi_donors=cached.multi_donors,
        multi_splits=multi_splits,
        eval_index=eval_idx,
        eval_index_sha256=cached.eval_index_sha256,
        eval_csv_sha256=manifest.file_hashes["evaluation_ids.csv"],
        eval_alignment_evidence=cached.eval_alignment_evidence,
        eval_spec=eval_spec,
        verify_cache_fn=_verify_cache,
    )

    def _validate_out(d: Path) -> None:
        validate_submission_zip(d / SUBMISSION_ZIP, {"expected_rows": N_EVAL_ROWS})

    out_path = publish_export(
        cv_store,
        export_id,
        plan=plan,
        receipt=rec_path,
        assess=assess,
        source=base_source,
        write=write,
        required_outputs=(SUBMISSION_ZIP,),
        validate_outputs=_validate_out,
        export_files=export_files,
        check_outputs=check_outputs,
        artifact_contract=contract,
    )
    selected = verify_selection(cv_store, plan, rec_path, assess)
    audit_export(
        export_store,
        export_id,
        artifact_contract=contract,
        expected_selection=selected,
        require_level="semantic_reverified",
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="#095 export CLI")
    parser.add_argument("--export-id", required=True)
    parser.add_argument("--phase", default="p4", choices=sorted(PLANS))
    args = parser.parse_args()
    path = run_export(args.export_id, phase=args.phase)
    print(f"exported: {path}")


if __name__ == "__main__":
    main()
