"""Phase 3B 限定の保存予測照合。リポジトリ直下から別プロセスで1件ずつ実行する。"""

import json
import os
import sys
from collections.abc import Callable, Iterable
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any, cast

from numpy.typing import NDArray

sys.path.insert(0, str(Path.cwd() / "src"))
import numpy as np
import pandas as pd

from kumite.catalog import load_catalog
from kumite.crossfit import folds_to_splits, split_roles
from kumite.experiments import ExperimentRecord
from kumite.provenance import array_sha256, file_sha256
from kumite.runs import RunStore

Metric = Callable[[Any, Any], Any]
Artifact = Callable[[str], Path]
Result = dict[str, Any]


ROOT = Path.cwd()


def guard(event: str, args: tuple[Any, ...]):
    if event == "open":
        path, _, flags = args
        if isinstance(path, (str, bytes)) and flags & (
            os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        ):
            p = Path(os.fsdecode(path)).resolve()
            if not p.is_relative_to((ROOT / "tmp").resolve()) and p != Path(os.devnull).resolve():
                raise PermissionError("読み取り専用")
    if event in ("os.remove", "os.rmdir", "os.rename") and all(
        Path(os.fsdecode(p)).resolve().is_relative_to((ROOT / "tmp").resolve())
        for p in args[: 2 if event == "os.rename" else 1]
    ):
        return
    if event in (
        "socket.connect",
        "socket.getaddrinfo",
        "os.remove",
        "os.rename",
        "os.rmdir",
        "os.system",
        "subprocess.Popen",
    ):
        raise PermissionError(event)


def by_fold(y: Any, folds: Any, metric: Metric):
    return y, folds_to_splits(np.asarray(folds)), metric


def grouped(y: Any, p: Any, f: Any, metric: Metric):
    return [metric(y[f == k], p[f == k]) for k in sorted(set(f))], metric(y, p)


def simple(y: Any, metric: Metric):
    return y, None, metric


def loss(y: Any, p: Any):
    log_loss = import_module("sklearn.metrics").log_loss

    return log_loss(y, p)


@cache
def setup(version: str) -> Callable[..., Any] | tuple[Any, Any, Metric]:
    m = import_module
    if os.environ.get("PHASE3B_LABELS") == "1":
        if n == 63:
            t = m("experiment")
            csv = data / "train.csv"
            if file_sha256(csv) != t.META["csv"]["train.csv"]:
                raise ValueError("ラベルのハッシュ")
            return simple(pd.read_csv(csv)[list(t.LABELS)].to_numpy(np.float32), t.macro_auc)
        if n not in (39, 95):
            raise ValueError("対象外")

        def sealed_labels(path: Artifact, r: ExperimentRecord):
            base = out / ("cache/strokes" if n == 39 else "derived_cache/sparse_v3")
            files, _, digest = generation(
                r, base, "manifest" if n == 39 else "cache_manifest_sha256"
            )
            return labels_assessor(files, digest)(path, r)

        return sealed_labels
    if n == 1:
        t = m("dataset")
        y = t.encode_target(t.load_train()[t.TARGET])
        return by_fold(y.to_numpy(), m("cv").make_folds(y), loss)
    if n == 11:
        t = m("train")
        x = t.load(data)[0]
        return x.loss.to_numpy(), t.make_splits(x.drop(columns=["id", "loss"]))[1], t.mae
    if n == 12:
        t = m("train")
        x, _, y, _ = t.load_data()
        return y, t.make_splits(x)[1], t.r2_score
    if n == 14:
        t = m("train")
        x = pd.concat(
            [
                pd.read_csv(data / file, parse_dates=[t.DATE])
                for file in ["train_2016_v2.csv", "train_2017.csv"]
            ]
        )
        return x[cast(str, t.TARGET)].to_numpy(), t.time_splits(x[t.DATE]), t.mae
    if n == 15:
        t = m("train")
        y = t.load_cards(data)[0][t.TARGET].to_numpy()
        return by_fold(y, t.make_folds(y, 42), t.rmse)
    if n in (19, 24):
        t = m("pipeline")
        key = next(k for k, v in t.SPLITS.items() if v[0] == version)
        if n == 24:
            x = t.load_visits()
            return (
                x[t.TARGET].to_numpy(float),
                t.SPLITS[key][1](x, t.load_test()[t.STORE].unique()),
                t.rmsle,
            )
        x = t.load_data()
        return x.y, x.splits(key), t.rmspe
    if n == 25:
        t = m("final")
        x = t.load_rows(data, "train")
        return x["target"].to_numpy(), t.splits_for(x["time_id"].to_numpy()), t.rmspe
    if n in (27, 28, 29):
        t = m("experiment")
        x = t.load_dataset()
        if n == 28:
            return t.make_assess(x)
        return t.make_assess(
            x, t.build_splits(x.time, version) if n == 27 else t.build_splits(x.train)
        )
    if n == 30:
        t = m("analyze")
        x, _ = t.load()
        return t.assess_oof(x[t.TARGET].to_numpy(), x["Semana"].to_numpy(), t.DATA)
    if n in (38, 39):
        t = m("analyze")
        return t.make_assess(
            t.make_evaluation(t.load_dataset(d) if n == 38 else t.load_dataset(), t.load_plan(d))
        )
    if n == 77 and not any((data / "train").glob("*.png")):
        raise FileNotFoundError("train/*.png")
    if n == 40 and not any((data / "parquet/train").glob("*.parquet")):
        raise FileNotFoundError("parquet/train/*.parquet")
    if n == 40:
        return m("workflow").Context.load(d / "selection-p4.toml").assess
    if n == 41:
        roc_auc_score = import_module("sklearn.metrics").roc_auc_score

        t = m("dataset")
        x = t.load_data()[0]
        return simple(x[list(t.LABELS)].to_numpy(), roc_auc_score)
    if n == 42:
        t = m("dataset")
        x = t.load_train(data)
        return simple(t.labels_and_groups(x)[0], m("metrics").score)
    if n == 44:
        t = m("train")
        y, s, _ = t.evaluate(*t.load_inputs())
        return y, s, t.agreement
    if n == 45:
        return simple(
            pd.read_csv(data / "train.csv", usecols=["is_duplicate"]).is_duplicate.to_numpy(),
            m("train").score,
        )
    if n == 47:
        t = m("quest")
        x, _, sample = t.read_data(data)
        return simple(x[sample.columns[1:]].to_numpy(float), t.score)
    if n == 48:
        t = m("select_model")
        x = t.load(data)[0]
        splits = t.make_folds(x)

        def validate(path: Artifact, r: ExperimentRecord):
            f = pd.read_csv(path("oof.csv"), dtype={t.ID: str}, keep_default_na=False)
            scores = t.validate_oof(f, x, splits, r)
            return [
                scores[f.fold.to_numpy() == k].mean() for k in sorted(f.fold.unique())
            ], scores.mean()

        return validate
    if n == 49:
        root_mean_squared_error = import_module("sklearn.metrics").root_mean_squared_error

        return simple(m("model").load(data)[0].target.to_numpy(), root_mean_squared_error)
    if n == 50:
        t = m("train")
        x = t.load(data)[0]
        return x[t.TARGETS].to_numpy(), t.make_splits(x, random="random" in version), t.mcrmse
    if n == 51:
        t = m("analyze")
        x, h, _ = t.read_corpus()
        return t.assessor(x, h, t.splits(x))
    if n in (52, 53, 56):
        t = m("train")
        if n == 52:
            return simple(t.labels_for(t.read_discourse(data / "train.csv")), t.logloss)
        if n == 56:
            _, y, s, _ = t.load_cv(version)
        else:
            _, y, _, s, _ = t.load_cv()
        return y, s, t.mcrmse if n == 53 else t.roc_auc
    if n == 54:
        return simple(m("inputs").load_data(data)[0].score.to_numpy(), m("model").pearson)
    if n in (55, 77):
        return m("train").assess
    if n == 59:
        x = pd.read_csv(out / (version + ".csv"))

        def accuracy(y: NDArray[Any], p: NDArray[Any]) -> float:
            return np.mean(y == p.argmax(1), dtype=np.float64).item()

        return by_fold(x.label.to_numpy(), x.fold, accuracy)
    if n == 60:
        x = m("dataset").load_train()
        t = m("cv")
        f = t.random_folds(x) if version.startswith("image") else t.driver_folds(x, 5)
        return by_fold(x.label.to_numpy(), f, lambda y, p: m("models").row_logloss(y, p).mean())
    if n == 65:
        return m("final_selection").default_assess(store)
    if n == 81:
        return m("experiment")._assess
    if n == 16:

        def adoption(path: Artifact, r: ExperimentRecord):
            x = pd.read_csv(path("oof.csv"))
            pred = np.load(path("oof.npy"))
            if not np.array_equal(x.prediction, pred):
                raise ValueError("prediction")
            return grouped(x.AdoptionSpeed.to_numpy(), pred, x.fold, m("model").qwk)

        return adoption
    if n == 23:

        def meters(path: Artifact, r: ExperimentRecord):
            import polars as pl

            x = pl.read_parquet(path("validation.parquet"))
            pred = np.load(path("oof.npy"), mmap_mode="r")
            roles = np.load(path("split.npy"))
            valid = (roles == 2).any(axis=0)
            if not np.array_equal(pred[valid], x["predicted"].to_numpy()):
                raise ValueError("order")
            y = x["meter_reading"].to_numpy().astype(float)
            return grouped(y, pred[valid], (roles[:, valid] == 2).argmax(axis=0), m("run").rmsle)

        return meters
    if n == 32:
        t = m("analyze")
        ctx = t.load_context()
        return ctx.data.y, ctx.splits, t.rmsle_log
    if n == 34:

        def bank(path: Artifact, r: ExperimentRecord):
            with np.load(path("evaluation.npz")) as z:
                return grouped(z["labels"], z["ranked"], z["months"], m("model").map_at_7)

        return bank
    if n == 37:

        def retrieval(path: Artifact, r: ExperimentRecord):
            x = pd.read_csv(path("oof.csv")).set_index("posting_id")
            y = pd.read_csv(data / "train.csv").set_index("posting_id").label_group.reindex(x.index)
            pairs = pd.read_csv(path("candidates.csv.gz"))
            keep = pairs[pairs.accepted].copy()
            if "mutual" in str(r.params).lower():
                links = set(zip(keep.posting_id, keep.candidate_id, strict=True))
                keep = keep.loc[
                    [
                        (b, a) in links
                        for a, b in zip(keep.posting_id, keep.candidate_id, strict=True)
                    ]
                ]
            tp = keep[keep.posting_id.map(y) == keep.candidate_id.map(y)]
            f = (
                2
                * (1 + tp.posting_id.value_counts().reindex(x.index, fill_value=0))
                / (
                    1
                    + keep.posting_id.value_counts().reindex(x.index, fill_value=0)
                    + y.map(y.value_counts())
                )
            )
            if not np.allclose(f, x.f1, rtol=0, atol=1e-12):
                raise ValueError("row F1")
            return f.groupby(x.fold).mean().tolist(), f.mean()

        return retrieval
    if n == 58:
        t = m("train")
        x, _ = t.load_cv()
        return x[t.LABEL].to_numpy(int), t.splits_for(x), t.map25
    if n == 67:
        x = m("labels").read_labels(data / "train.csv")
        f = m("folds").assign_folds(x)

        def spine(path: Artifact, r: ExperimentRecord):
            return m("experiment").score_oof(x, f, np.load(path("oof.npy")))

        return spine
    if n == 74:
        import ast

        x = pd.read_csv(data / "train.csv")
        boxes = {
            k: np.array([ast.literal_eval(v) for v in g.bbox], float)
            for k, g in x.groupby("image_id")
        }
        for b in boxes.values():
            b[:, 2:] += b[:, :2]

        def wheat(path: Artifact, r: ExperimentRecord):
            rows: list[Any] = []
            for line in path("oof.jsonl").read_text().splitlines():
                rec = json.loads(line)
                val = m("metric").image_score(
                    boxes.get(rec["image_id"], np.zeros((0, 4))),
                    np.asarray(rec["boxes"]).reshape(-1, 4),
                    np.asarray(rec["scores"]),
                )
                if val is not None:
                    rows.append((rec["fold"], val))
            frame = pd.DataFrame(rows)
            return frame.groupby(0)[1].mean().tolist(), frame[1].mean()

        return wheat
    if n in (83, 84):

        def audio(path: Artifact, r: ExperimentRecord):
            x = pd.read_csv(path("manifest.csv"))
            y = x.label.to_numpy() if n == 83 else np.load(path("labels.npy"))
            f = x.fold.to_numpy()
            p = np.load(path("oof.npy"))
            metric = m("train").accuracy if n == 83 else m("kumite.lwlrap").lwlrap
            good = np.isin(f, np.arange(len(r.fold_scores)))
            return grouped(y[good], p[good], f[good], metric)

        return audio
    if n == 90:
        import polars as pl

        def read(p: Path):
            return pl.read_csv(p, schema_overrides={"series_id": pl.String})

        truth = read(data / "train_events.csv")

        def events(path: Artifact, r: ExperimentRecord):
            preds = read(path("oof.csv"))
            s = read(path("split.csv"))

            def calc(ids: Any):
                return np.mean(
                    list(
                        m("metric")
                        .score(truth.join(ids, on="series_id"), preds.join(ids, on="series_id"))
                        .values()
                    )
                )

            return [
                calc(s.filter(pl.col("fold") == f).select("series_id")) for f in range(3)
            ], calc(s.select("series_id"))

        return events
    if n == 95:
        t = m("experiment")
        manifest = t.audit_input(data)
        x = t.load_cache(manifest, cache_dir=t.CACHE_DIR, read_only=True)
        cs = t.make_donor_splits(x.cite_donors)
        ms = t.make_donor_splits(x.multi_donors)
        y = x.load_multi_train_y()
        mask = t.make_multi_eval_mask(*t.sparse_shape(y))
        h = t.combined_split_hash(x.cite_donors, cs, x.multi_donors, ms, mask)
        return t.make_assessor(
            cite_y=x.load_cite_train_y(),
            cite_splits=cs,
            multi_y=y,
            multi_splits=ms,
            multi_eval_mask=mask,
            expected_data_hash=manifest.data_hash,
            expected_split_hash=h,
        )

    if n == 63:
        t = m("experiment")
        _, y, f, _ = t.data()
        return t.assess(y, f)
    if n == 64:
        t = m("experiment")
        tables = t.load_verified_tables(data)
        _, folds, _ = t.make_patient_folds(tables.train, n_splits=t.N_SPLITS, seed=t.SPLIT_SEED)
        return t.make_assess_oof(tables, folds)
    if n == 66:
        t = m("final_selection")
        t.verify_split()
        return t.make_selection_assess(t.load_labels(), t.load_fold_ids())

    if n == 71:
        return m("run").load_training().assess
    if n == 73:
        t = m("run")
        _, identity, rows = t.current()
        return t.assessor(rows, identity)
    if n in (78, 87):
        # 現行キャッシュのうち評価に必要なラベルとメタデータだけを検証。画像・音声の同一性は未確認。
        def cached_assess(path: Artifact, r: ExperimentRecord):
            from types import SimpleNamespace

            t = m("experiment")
            name = (
                r.params["cache_name"]
                if n == 78
                else t.cache_config_from_common(
                    t.load_plan_bundle(d, t.DEFAULT_PLAN_NAME).common
                ).name
            )
            if Path(name).name != name or name in ("", ".", ".."):
                raise ValueError("cache")
            base = out / "derived_cache" / name
            files, manifest, _ = generation(r, base)
            label = "eval_masks.npy" if n == 78 else "primary_targets.npy"
            for k in ("meta.json", label):
                if file_sha256(files / k) != manifest["files"][k]:
                    raise ValueError("cache label")
            meta = json.loads((files / "meta.json").read_text())
            y = np.load(files / label)
            hashes = manifest["contract"]["input_hashes"]
            csv = "train.csv" if n == 78 else "train_metadata.csv"
            if file_sha256(data / csv) != hashes[csv]:
                raise ValueError("train hash")
            frame = pd.read_csv(data / csv)
            if n == 78:
                split = m("split").build_donor_group_splits(frame, seed=42, split_version=version)
                ds = SimpleNamespace(
                    split=split,
                    data_hash=meta["data_hash"],
                    eval_size=meta["eval_size"],
                    eval_masks=y,
                )
            else:
                audio = [hashes["train_audio/" + x] for x in frame.filename]
                splits, _ = m("split").build_author_group_splits(
                    frame.primary_label.astype(str).tolist(),
                    frame.author.astype(str).tolist(),
                    audio,
                    n_splits=5,
                    seed=42,
                )
                ds = SimpleNamespace(
                    data_hash=meta["data_hash"],
                    splits=splits,
                    split_hash=array_sha256(split_roles(len(frame), splits)),
                    train_df=frame,
                    species=meta["species"],
                    primary_targets=y,
                )
            return t.make_oof_assessor(ds)(path, r)

        return cached_assess
    if n == 79:
        t = m("experiment")
        return t.assessor(*t.audit_input())
    if n == 80:
        if not any((data / "train").glob("case*/case*_day*/scans/*.png")):
            raise FileNotFoundError("train/case*/case*_day*/scans/*.png")
        t = m("sensitivity")
        scans, labels, folds, h, _ = t.dataset()
        return t.assessor(scans, folds, labels, h)
    if n == 82:
        t = m("train")
        return t.assessor(*t.load_manifest())
    if n == 85:
        t = m("train")
        tp = t.read_events(data / "train_tp.csv")
        fp = t.read_events(data / "train_fp.csv")
        keys = sorted(set(tp) | set(fp))
        y = np.zeros((len(keys), len(t.SPECIES)), dtype=bool)
        for i, key in enumerate(keys):
            for event in tp.get(key, []):
                y[i, event.species] = True
        return simple(y, t.lwlrap)
    if n == 91:
        t = m("pipeline")

        def ap(path: Artifact, r: ExperimentRecord):
            y = np.load(path("labels.npy"))
            p = np.load(path("oof.npy"))
            return None, t.score(y, p)

        return ap
    if n == 92:
        t = m("run")
        import tempfile
        from zipfile import ZipFile

        with ZipFile(data / "training_labels.csv") as z, tempfile.TemporaryDirectory() as work:
            labels = Path(work) / "training_labels.csv"
            labels.write_bytes(z.read(labels.name))
            _, y = t.read_ids(labels, training=True)
        return simple(y, t.score)
    if n == 93:
        t = m("train")
        return simple(
            pd.read_csv(data / "train_targets_scored.csv").drop(columns="sig_id").to_numpy(),
            t.log_loss,
        )
    if n == 94:
        t = m("final")
        y = t.read_train()[1].scored()
        r = next(r for r in store.records() if r.split_version == version)
        return y, t.make_splits(t.method_of(r), t.read_train()[0]), t.mcrmse
    if n == 96:
        t = m("experiment")
        ds = t.load_dataset(data)
        return t.make_assess_oof(ds, t.build_splits(ds, version, seed=store.records()[0].seed))
    if n in (97, 98):

        def sealed(path: Artifact, r: ExperimentRecord):
            base = out / ("derived_cache/seq_v2" if n == 97 else "cache/belka_snapshot_v1")
            files, _, digest = generation(r, base)
            return derived_assessor(version, files, digest)(path, r)

        return sealed
    raise NotImplementedError(n)


@cache
def archive(base: Path, digest: str):
    if len(digest) != 64:
        raise ValueError("digest")
    hits = [p for p in base.glob("generations/*/manifest.json") if file_sha256(p) == digest]
    if len(hits) != 1:
        raise ValueError("保存世代の一意性")
    return hits[0].parent, json.loads(hits[0].read_text())


def generation(r: ExperimentRecord, base: Path, key: str = "cache_manifest_sha256"):
    proof = json.loads(store.artifact_path(r.run_id, "cv_evidence.json").read_text())
    (digest,) = {
        x["subject_hashes"][key]
        for x in proof["assurance"]["checks"]
        if key in x.get("subject_hashes", {})
    }
    folder, manifest = archive(base, digest)
    return folder / "files", manifest, digest


@cache
def labels_assessor(files: Path, digest: str):
    """原本全体を照合できない場合に、証跡が指す世代の評価用ファイルだけを使う。"""
    from types import SimpleNamespace

    t = import_module("experiment")
    p = files.parent / "manifest.json"
    if file_sha256(p) != digest:
        raise ValueError("世代の変更")
    doc = json.loads(p.read_bytes())

    def member(name: str):
        return checked(files, name, doc["files"][name])

    inputs = doc["contract"]["input_hashes"]
    if n == 39:
        x = SimpleNamespace(
            **{k: np.load(member("train_" + k + ".npy")) for k in ("label", "key_id", "digest")},
            test_digest=np.load(member("test_digest.npy")),
            classes=json.loads(member("vocab.json").read_bytes())["classes"],
            data_hash=inputs["source_files"],
        )
        return t.make_assess(t.make_evaluation(x, import_module("analyze").load_plan(d)))
    with np.load(member("meta_arrays.npz")) as z:
        cd, md = z["cite_donors"], z["multi_donors"]
    cs, ms = map(t.make_donor_splits, (cd, md))
    y = import_module("cache").load_csr(member("multi_train_y.npz"))
    mask = t.make_multi_eval_mask(*t.sparse_shape(y))
    return t.make_assessor(
        cite_y=np.load(member("cite_train_y.npy")),
        cite_splits=cs,
        multi_y=y,
        multi_splits=ms,
        multi_eval_mask=mask,
        expected_data_hash=import_module("inputs").fingerprint(inputs),
        expected_split_hash=t.combined_split_hash(cd, cs, md, ms, mask),
    )


@cache
def checked(files: Path, name: str, digest: str):
    p = files / name
    if file_sha256(p) != digest:
        raise ValueError("派生ラベル不一致")
    return p


@cache
def derived_assessor(version: str, files: Path, digest: str):
    from types import SimpleNamespace

    t = import_module("experiment")
    manifest = json.loads((files.parent / "manifest.json").read_text())

    def member(name: str):
        return checked(files, name, manifest["files"][name])

    raw = manifest["contract"]["input_hashes"]
    if n == 97:
        source = t.audit_input(data)
        if any(file_sha256(data / k) != raw[k] for k in ["train_data.csv", "test_sequences.csv"]):
            raise ValueError("原本不一致")
        with np.load(member("train_cache.npz")) as z:
            x = SimpleNamespace(
                **{
                    k: z[k]
                    for k in (
                        "reactivity",
                        "sn_filter",
                        "cluster_id",
                        "eval_seq_indices",
                        "seq_len",
                    )
                }
            )
        s = t.make_cluster_splits(x.cluster_id, (x.sn_filter == 1).any(axis=1), n_splits=t.N_SPLITS)
        return t.make_assessor(
            x,
            s,
            expected_data_hash=source.data_hash,
            expected_split_hash=t.compute_split_hash(len(x.cluster_id), s),
        )
    b = t.load_plan_bundle(d)
    x = SimpleNamespace(
        **{
            k: np.load(member(k + ".npy"))
            for k in (
                "train_y",
                "train_bb_idx",
                "train_val_fold",
                "train_is_nonshare",
                "bb1_fold",
                "bb23_fold",
            )
        },
        data_hash=import_module("prepare").compute_data_hash(raw, digest),
    )
    s = t.build_splits(
        x.train_bb_idx,
        x.train_val_fold,
        x.train_is_nonshare,
        x.bb1_fold,
        x.bb23_fold,
        split_version=version,
        n_folds=b.common.n_folds,
        seed=b.common.seed,
    )
    return t.make_assess_oof(x, s)


def score(r: ExperimentRecord) -> Result:
    def path(k: str):
        return store.artifact_path(r.run_id, k)

    scores: list[float] | None
    spec = setup(r.split_version)
    if callable(spec):
        scores, pooled = spec(path, r)
        split = "assessor"
    else:
        y, splits, metric = spec
        y = np.asarray(y)
        p = np.load(path("oof.npy"), allow_pickle=False)
        if len(y) != len(p):
            raise ValueError("length")
        if splits is None and "folds.csv" in r.artifacts:
            splits = folds_to_splits(pd.read_csv(path("folds.csv")).fold.to_numpy())
        scores = None
        mask = np.ones(len(y), bool)
        split = "unknown"
        if splits is not None:
            roles = split_roles(len(y), splits)
            split = "hash" if array_sha256(roles) == r.split_hash else "positions"
            mask = np.zeros(len(y), bool)
            scores = []
            for tr, va in splits:
                if mask[va].any() or np.intersect1d(tr, va).size:
                    raise ValueError("overlap")
                mask[va] = True
                scores.append(metric(y[va], p[va]))
        if not np.isfinite(p[mask]).all():
            raise ValueError("nonfinite")
        pooled = metric(y[mask], p[mask])
    if not np.isfinite(pooled):
        raise ValueError("score")
    delta = abs(float(pooled) - r.oof_score)
    folds = None
    if scores is not None:
        if len(scores) != len(r.fold_scores) or not np.isfinite(scores).all():
            raise ValueError("folds")
        folds = float(max(abs(np.asarray(scores, dtype=float) - r.fold_scores)))
    return dict(
        score=float(pooled),
        error=delta,
        fold_scores=None if scores is None else list(map(float, scores)),
        fold_error=folds,
        split=split,
        status="match" if max(delta, folds or 0) <= 1e-12 else "review",
    )


def execute(
    records: Iterable[ExperimentRecord],
    evaluate: Callable[[ExperimentRecord], Result],
    emit: Callable[[str, Result], None],
):
    for record in records:
        if not record.fold_scores:
            continue
        try:
            result = evaluate(record)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            if isinstance(exc, FileNotFoundError) or (
                type(exc) is LookupError and "の成果物に" in str(exc)
            ):
                status = "unverified"
            elif isinstance(exc, ValueError):
                status = "review"
            else:
                status = "error"
            result = dict(status=status, reason=type(exc).__name__)
        emit(record.run_id, result)
        if result["status"] == "error":
            return 2
    return 0


if __name__ == "__main__":
    n = int(sys.argv[1])
    c = next(c for c in load_catalog(ROOT / "catalog/kaggle100_catalog.csv") if c.number == n)
    d = ROOT / "competitions" / c.dir_name
    data = d / "data"
    out = d / "outputs"
    store = RunStore(d)
    sys.path.insert(0, str(d / "src"))
    with Path(sys.argv[2]).open("x", encoding="utf8") as f:
        sys.addaudithook(guard)
        log = d / "experiments.jsonl"
        original = file_sha256(log)

        def emit(run: str, result: Result):
            doc = dict(
                number=n,
                run=run,
                log_sha256=original,
                batch=Path(sys.argv[2]).parent.name,
                **result,
            )
            print(json.dumps(doc, allow_nan=False), file=f, flush=True)

        rc = execute(store.records(), score, emit)
        if original != file_sha256(log):
            raise RuntimeError("監査中のログ変更")
        sys.exit(rc)
