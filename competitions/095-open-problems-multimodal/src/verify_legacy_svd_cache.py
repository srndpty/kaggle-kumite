"""既存 svd_fold_v1 の全 9 キャッシュを cache_dir=None で外側学習行から独立再計算し完全一致を検証する。

P3–P8 レビュー対応（P1-1 / P2-1）として、旧キャッシュから生成された基底・埋め込みに
リークや不整合がないことをゼロから独立検証するために使用した再現スクリプト。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import sklearn
from cache import CACHE_DIR, load_cache
from features import SVD_N_ITER, compute_basis_hash, fit_target_svd
from folds import make_donor_splits
from inputs import DATA, ROOT, audit_input, sparse_shape
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

from kumite.provenance import array_sha256, file_sha256


def _csr_content_sha256(mat: sparse.csr_matrix) -> str:
    csr = mat.tocsr()
    h = hashlib.sha256()
    r, c = sparse_shape(csr)
    h.update(f"{r}x{c}:".encode())
    h.update(np.ascontiguousarray(csr.data).tobytes())
    h.update(np.ascontiguousarray(csr.indices).tobytes())
    h.update(np.ascontiguousarray(csr.indptr).tobytes())
    return h.hexdigest()


def _legacy_in_key(x_train: sparse.csr_matrix, k: int, use_tfidf: bool, seed: int) -> str:
    payload = {
        "kind": "input_svd_v1",
        "x_sha256": _csr_content_sha256(x_train),
        "n_components": k,
        "use_tfidf": use_tfidf,
        "seed": seed,
        "sklearn": sklearn.__version__,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _legacy_tgt_key(y_train: sparse.csr_matrix, idx_hash: str, k: int, seed: int) -> str:
    payload = {
        "kind": "target_svd_v1",
        "y_sha256": _csr_content_sha256(y_train),
        "train_indices_hash": idx_hash,
        "n_components": k,
        "seed": seed,
        "sklearn": sklearn.__version__,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def run_reverification(
    out_path: Path | None = None, *, audit_id: str = "svd_cache_reverification_v1"
) -> dict[str, object]:
    """svd_fold_v1 の全ファイルをキャッシュなしで再計算し、最大絶対誤差とハッシュを照合する。

    既存証跡ファイルの上書きは禁止し、追加監査には別の audit_id または out_path を要求する。
    """
    target = out_path if out_path is not None else ROOT / "analysis" / f"{audit_id}.json"
    if target.exists():
        raise FileExistsError(
            f"既存の監査証跡は上書きできません（別の --audit-id または --out を指定してください）: {target}"
        )
    t0 = time.perf_counter()
    v1_dir = ROOT / "outputs" / "derived_cache" / "svd_fold_v1"
    existing_files = {p.name: p for p in sorted(v1_dir.glob("*.npz"))}
    verified_names: set[str] = set()

    manifest = audit_input(DATA)
    cached = load_cache(manifest, cache_dir=CACHE_DIR, read_only=True)
    cite_splits = make_donor_splits(cached.cite_donors)
    multi_splits = make_donor_splits(cached.multi_donors)

    s01_basis_path = ROOT / "outputs" / "runs" / "S01" / "multi_basis.npz"
    with np.load(s01_basis_path) as sb:
        s01_comps = sb["components"].copy()
        s01_means = sb["means"].copy()
        s01_idx_hashes = [str(x) for x in sb["train_indices_hashes"]]
        s01_basis_hashes = [str(x) for x in sb["basis_hashes"]]

    entries: list[dict[str, object]] = []

    cite_train_x = cached.load_cite_train_x()
    for fold, (tr, _) in enumerate(cite_splits):
        f_seed = 42 + fold
        x_tr = cite_train_x[tr]
        fname = f"in_{_legacy_in_key(x_tr, 128, True, f_seed)}.npz"
        if fname not in existing_files:
            raise FileNotFoundError(f"期待するキャッシュが見つかりません: {fname}")
        tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)
        work = sparse.csr_matrix(tfidf.fit_transform(x_tr))
        svd = TruncatedSVD(n_components=128, random_state=f_seed, n_iter=SVD_N_ITER)
        fresh_emb = np.asarray(svd.fit_transform(work), dtype=np.float32)
        fresh_comp = np.asarray(svd.components_, dtype=np.float32)
        with np.load(existing_files[fname]) as z:
            c_comp = np.asarray(z["components"], dtype=np.float32)
            c_emb = np.asarray(z["emb"], dtype=np.float32)
        comp_diff = float(np.max(np.abs(fresh_comp - c_comp)))
        emb_diff = float(np.max(np.abs(fresh_emb - c_emb)))
        if comp_diff != 0.0 or emb_diff != 0.0:
            raise ValueError(f"CITE 入力 SVD 不一致 ({fname}): {comp_diff}, {emb_diff}")
        verified_names.add(fname)
        entries.append(
            {
                "kind": "cite_input_svd",
                "fold": fold,
                "cache_file": fname,
                "cache_file_sha256": file_sha256(existing_files[fname]),
                "x_train_csr_sha256": _csr_content_sha256(x_tr),
                "components_sha256": array_sha256(fresh_comp),
                "emb_sha256": array_sha256(fresh_emb),
                "max_abs_diff_components": comp_diff,
                "max_abs_diff_emb": emb_diff,
                "exact_bit_match": True,
            }
        )
    del cite_train_x

    multi_train_x = cached.load_multi_train_x()
    for fold, (tr, _) in enumerate(multi_splits):
        f_seed = 42 + 100 + fold
        x_tr = multi_train_x[tr]
        fname = f"in_{_legacy_in_key(x_tr, 128, True, f_seed)}.npz"
        if fname not in existing_files:
            raise FileNotFoundError(f"期待するキャッシュが見つかりません: {fname}")
        tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)
        work = sparse.csr_matrix(tfidf.fit_transform(x_tr))
        svd = TruncatedSVD(n_components=128, random_state=f_seed, n_iter=SVD_N_ITER)
        fresh_emb = np.asarray(svd.fit_transform(work), dtype=np.float32)
        fresh_comp = np.asarray(svd.components_, dtype=np.float32)
        with np.load(existing_files[fname]) as z:
            c_comp = np.asarray(z["components"], dtype=np.float32)
            c_emb = np.asarray(z["emb"], dtype=np.float32)
        comp_diff = float(np.max(np.abs(fresh_comp - c_comp)))
        emb_diff = float(np.max(np.abs(fresh_emb - c_emb)))
        if comp_diff != 0.0 or emb_diff != 0.0:
            raise ValueError(f"Multiome 入力 SVD 不一致 ({fname}): {comp_diff}, {emb_diff}")
        verified_names.add(fname)
        entries.append(
            {
                "kind": "multi_input_svd",
                "fold": fold,
                "cache_file": fname,
                "cache_file_sha256": file_sha256(existing_files[fname]),
                "x_train_csr_sha256": _csr_content_sha256(x_tr),
                "components_sha256": array_sha256(fresh_comp),
                "emb_sha256": array_sha256(fresh_emb),
                "max_abs_diff_components": comp_diff,
                "max_abs_diff_emb": emb_diff,
                "exact_bit_match": True,
            }
        )
    del multi_train_x

    multi_train_y = cached.load_multi_train_y()
    for fold, (tr, _) in enumerate(multi_splits):
        f_seed = 42 + 200 + fold
        idx = np.asarray(tr, dtype=np.int64)
        idx_hash = array_sha256(idx)
        y_tr = multi_train_y[idx]
        fname = f"tgt_{_legacy_tgt_key(y_tr, idx_hash, 128, f_seed)}.npz"
        if fname not in existing_files:
            raise FileNotFoundError(f"期待するキャッシュが見つかりません: {fname}")
        fresh_basis = fit_target_svd(
            multi_train_y, idx, n_components=128, seed=f_seed, cache_dir=None
        )
        with np.load(existing_files[fname]) as z:
            c_comp = np.asarray(z["components"], dtype=np.float32)
            c_mean = np.asarray(z["mean_vec"], dtype=np.float32)
        comp_diff = float(np.max(np.abs(fresh_basis.components - c_comp)))
        mean_diff = float(np.max(np.abs(fresh_basis.mean_vec - c_mean)))
        s01_comp_diff = float(np.max(np.abs(fresh_basis.components - s01_comps[fold])))
        s01_mean_diff = float(np.max(np.abs(fresh_basis.mean_vec - s01_means[fold])))
        if (
            comp_diff != 0.0
            or mean_diff != 0.0
            or s01_comp_diff != 0.0
            or s01_mean_diff != 0.0
            or fresh_basis.train_indices_hash != s01_idx_hashes[fold]
            or fresh_basis.basis_hash != s01_basis_hashes[fold]
            or compute_basis_hash(c_comp, c_mean) != fresh_basis.basis_hash
        ):
            raise ValueError(f"Multiome ターゲット SVD 不一致 ({fname})")
        verified_names.add(fname)
        entries.append(
            {
                "kind": "multi_target_svd",
                "fold": fold,
                "cache_file": fname,
                "cache_file_sha256": file_sha256(existing_files[fname]),
                "y_train_csr_sha256": _csr_content_sha256(y_tr),
                "train_indices_hash": fresh_basis.train_indices_hash,
                "basis_hash": fresh_basis.basis_hash,
                "max_abs_diff_cache_components": comp_diff,
                "max_abs_diff_cache_mean": mean_diff,
                "max_abs_diff_s01_components": s01_comp_diff,
                "max_abs_diff_s01_mean": s01_mean_diff,
                "matches_s01_multi_basis": True,
                "exact_bit_match": True,
            }
        )

    unaccounted = sorted(set(existing_files) - verified_names)
    if unaccounted:
        raise ValueError(f"未照合のキャッシュファイルが残っています: {unaccounted}")

    report: dict[str, object] = {
        "schema_version": 1,
        "verification_kind": "independent_no_cache_recomputation",
        "data_hash": manifest.data_hash,
        "sklearn_version": sklearn.__version__,
        "svd_n_iter": SVD_N_ITER,
        "seed": 42,
        "s01_multi_basis_sha256": file_sha256(s01_basis_path),
        "total_v1_cache_files": len(existing_files),
        "verified_v1_cache_files": len(verified_names),
        "unaccounted_files": unaccounted,
        "all_exact_bit_match": True,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "entries": entries,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="既存 svd_fold_v1 キャッシュのキャッシュなし独立再計算検証"
    )
    parser.add_argument("--audit-id", default="svd_cache_reverification_v1")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    res = run_reverification(out_path=args.out, audit_id=args.audit_id)
    print(
        f"Verified {res['verified_v1_cache_files']}/{res['total_v1_cache_files']} SVD cache files"
    )


if __name__ == "__main__":
    main()
