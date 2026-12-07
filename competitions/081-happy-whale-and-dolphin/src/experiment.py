"""E00–E03 と画像単位診断を Quality Gate v3 で公開する。"""

import csv
import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

import embed
import metric
import numpy as np
import prepare
import rank
import split
import torch
from PIL import Image

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    DerivedAssetContract,
    DerivedAssetStore,
    JsonSchema,
    PinnedAsset,
    TableSchema,
    verify_pinned_asset,
)
from kumite.crossfit import split_roles
from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version, file_sha256
from kumite.quality_gates import (
    Artifact,
    ExecutionContract,
    Scores,
    SelectionPlan,
    SourceSpec,
    publish_export,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    write_selection,
)
from kumite.runs import RunStore

COMPETITION_ID = "081"
SEED = 42
MAIN_SPLIT = "individual-open-v1"
DIAGNOSTIC_SPLIT = "image-random-v1"
DIAGNOSTIC_RUN = "E00R"
SOURCE_FILES = (
    "quality-gates.toml",
    "selection.toml",
    "src/embed.py",
    "src/experiment.py",
    "src/metric.py",
    "src/prepare.py",
    "src/rank.py",
    "src/split.py",
)
SETTINGS: dict[str, object] = {
    "backbone": "resnet18",
    "image_size": embed.IMAGE_SIZE,
    "n_folds": 3,
    "seed": SEED,
    "top_k": metric.TOP_K,
    "top3": 3,
}
CV_CONTRACT = ArtifactContract(
    rules={
        "query_index.npy": ArraySchema(shape=(None,), dtype="int64", min_value=0),
        "fold_id.npy": ArraySchema(shape=(None,), dtype="int64", min_value=0, max_value=2),
        "rankings.npy": ArraySchema(shape=(None, metric.TOP_K), dtype="int32", min_value=-1),
        "scores.npy": ArraySchema(
            shape=(None, metric.TOP_K), dtype="float64", finite="all", min_value=-1, max_value=1
        ),
        "truth.npy": ArraySchema(shape=(None,), dtype="int32", min_value=0),
        "vocab.json": JsonSchema(root_type="array", min_items=1),
        "names.json": JsonSchema(root_type="array", min_items=1),
    }
)
CACHE_CONTRACT = ArtifactContract(
    rules={
        "embeddings.npy": ArraySchema(shape=(None, None), dtype="float64", finite="all"),
        "order.json": JsonSchema(root_type="array", min_items=1),
        "meta.json": JsonSchema(
            required_keys=("backbone", "embedding_dim", "image_size", "mean", "revision", "std"),
            allowed_keys=("backbone", "embedding_dim", "image_size", "mean", "revision", "std"),
        ),
    }
)
EXPORT_CONTRACT = ArtifactContract(
    rules={
        "submission.csv": TableSchema(
            columns=prepare.SUBMISSION_COLUMNS,
            id_column="image",
            non_null_columns=("image", "predictions"),
        )
    },
    roles={"submission.csv": "submission"},
)


@dataclass(frozen=True)
class Frame:
    image: tuple[str, ...]
    species: tuple[str, ...]
    individual_id: tuple[str, ...]
    train: tuple[bool, ...]

    def __post_init__(self) -> None:
        width = len(self.image)
        if (
            not width
            or len({width, len(self.species), len(self.individual_id), len(self.train)}) != 1
        ):
            raise ValueError("画像・種・個体・学習フラグの件数が一致しません")
        if len(set(self.image)) != width:
            raise ValueError("画像名が重複しています")

    def rows(self) -> list[dict[str, object]]:
        return [
            {
                "image": image,
                "individual_id": individual,
                "species": name,
                "train": is_train,
            }
            for image, name, individual, is_train in zip(
                self.image, self.species, self.individual_id, self.train, strict=True
            )
        ]


@dataclass(frozen=True)
class Scored:
    query_index: np.ndarray
    fold_id: np.ndarray
    rankings: np.ndarray
    scores: np.ndarray
    truth: np.ndarray
    vocab: tuple[str, ...]
    names: tuple[str, ...]
    thresholds: tuple[float, ...]
    known_map: float
    new_map: float
    n_known: int
    n_new: int


def load_plan(root: Path) -> SelectionPlan:
    document = tomllib.loads((root / "selection.toml").read_text(encoding="utf-8"))
    configuration = document["configuration"]
    if not isinstance(configuration, dict):
        raise ValueError("selection.toml の configuration が不正です")
    return SelectionPlan(
        candidates=tuple(str(item) for item in document["candidates"]),
        tolerance=float(document["tolerance"]),
        configuration={str(key): value for key, value in configuration.items()},
        score_basis="pooled",
    )


def fingerprint(frame: Frame, weight_path: Path) -> str:
    payload = json.dumps(frame.rows(), ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(payload.encode())
    digest.update(file_sha256(weight_path).encode())
    return digest.hexdigest()


def _source(root: Path, data_hash: str, variant: str, split_version: str) -> SourceSpec:
    return SourceSpec(
        root,
        SOURCE_FILES,
        SETTINGS,
        import_roots=("src",),
        execution=ExecutionContract(
            data_hash,
            {"split_version": split_version, "variant": variant},
        ),
    )


def _pinned(weight_path: Path, revision: str) -> PinnedAsset:
    return PinnedAsset(
        name="resnet18",
        source_url=embed.IMAGENET_URL,
        revision=revision,
        files={weight_path.name: file_sha256(weight_path)},
        hash_origin="local_observed",
    )


def _cache_contract(
    root: Path, data_hash: str, weight_sha: str, asset: PinnedAsset, revision: str
) -> DerivedAssetContract:
    return DerivedAssetContract(
        name="embeddings",
        schema_version=1,
        input_hashes={"table": data_hash, "weights": weight_sha},
        upstream_assets=(asset,),
        generator=SourceSpec(root, SOURCE_FILES, SETTINGS, import_roots=("src",)),
        runtime={"backbone": "resnet18", "image_size": str(embed.IMAGE_SIZE), "revision": revision},
        output_contract=CACHE_CONTRACT,
    )


def _split_hash(n_rows: int, folds: tuple[split.Fold, ...]) -> str:
    roles = split_roles(n_rows, [(fold.train_idx, fold.query_idx) for fold in folds])
    return array_sha256(roles)


def _encode(labels: list[list[str]], vocab_index: dict[str, int]) -> np.ndarray:
    rankings = np.full((len(labels), metric.TOP_K), -1, dtype=np.int32)
    for row, items in enumerate(labels):
        for column, label in enumerate(items):
            if label:
                rankings[row, column] = vocab_index[label]
    return rankings


def _decode(rankings: np.ndarray, vocab: tuple[str, ...]) -> list[list[str]]:
    decoded: list[list[str]] = []
    for row in rankings:
        labels: list[str] = []
        for code in row.tolist():
            labels.append("" if int(code) < 0 else vocab[int(code)])
        decoded.append(labels)
    return decoded


def score_arrays(
    rankings: np.ndarray, truth: np.ndarray, fold_id: np.ndarray, vocab: tuple[str, ...]
) -> Scores:
    predictions = _decode(rankings, vocab)
    truths = [vocab[int(code)] for code in truth.tolist()]
    folds: list[float] = []
    for fold in range(int(fold_id.max()) + 1):
        mask = np.flatnonzero(fold_id == fold)
        if len(mask) == 0:
            raise ValueError(f"fold {fold} のクエリがありません")
        chosen = [predictions[index] for index in mask.tolist()]
        actual = [truths[index] for index in mask.tolist()]
        folds.append(metric.map_at_5(chosen, actual))
    return folds, metric.map_at_5(predictions, truths)


def _slice_map(
    predictions: list[list[str]], truths: list[str], wanted_new: bool
) -> tuple[float, int]:
    chosen = [
        (prediction, truth)
        for prediction, truth in zip(predictions, truths, strict=True)
        if (truth == metric.NEW_INDIVIDUAL) == wanted_new
    ]
    if not chosen:
        return 0.0, 0
    return metric.map_at_5([item[0] for item in chosen], [item[1] for item in chosen]), len(chosen)


def evaluate(
    frame: Frame, embeddings: np.ndarray, folds: tuple[split.Fold, ...], variant: str, seed: int
) -> Scored:
    vocab = tuple(sorted(set(frame.individual_id) | {metric.NEW_INDIVIDUAL}))
    vocab_index = {label: index for index, label in enumerate(vocab)}
    ids = np.asarray(frame.individual_id, dtype=str)
    species = np.asarray(frame.species, dtype=str)
    query_parts: list[np.ndarray] = []
    fold_parts: list[np.ndarray] = []
    ranking_parts: list[np.ndarray] = []
    score_parts: list[np.ndarray] = []
    truth_parts: list[np.ndarray] = []
    name_parts: list[str] = []
    prediction_rows: list[list[str]] = []
    truth_rows: list[str] = []
    thresholds: list[float] = []
    for fold_id, fold in enumerate(folds):
        threshold = None
        if variant == "E01":
            threshold = rank.fit_open_set_threshold(
                embeddings[fold.train_idx], ids[fold.train_idx], species[fold.train_idx], seed=seed
            )
            thresholds.append(threshold)
        labels, scores = rank.rank_queries(
            embeddings[fold.query_idx],
            embeddings[fold.train_idx],
            ids[fold.train_idx],
            species[fold.train_idx],
            variant=variant,
            threshold=threshold,
        )
        rankings = _encode(labels, vocab_index)
        query_parts.append(fold.query_idx.astype(np.int64))
        fold_parts.append(np.full(len(fold.query_idx), fold_id, dtype=np.int64))
        ranking_parts.append(rankings)
        score_parts.append(scores)
        truth_parts.append(np.array([vocab_index[label] for label in fold.labels], dtype=np.int32))
        name_parts.extend(frame.image[index] for index in fold.query_idx.tolist())
        prediction_rows.extend(labels)
        truth_rows.extend(fold.labels)
    known_map, n_known = _slice_map(prediction_rows, truth_rows, wanted_new=False)
    new_map, n_new = _slice_map(prediction_rows, truth_rows, wanted_new=True)
    return Scored(
        query_index=np.concatenate(query_parts),
        fold_id=np.concatenate(fold_parts),
        rankings=np.concatenate(ranking_parts),
        scores=np.concatenate(score_parts),
        truth=np.concatenate(truth_parts),
        vocab=vocab,
        names=tuple(name_parts),
        thresholds=tuple(thresholds),
        known_map=known_map,
        new_map=new_map,
        n_known=n_known,
        n_new=n_new,
    )


def _write_scored(path: Path, scored: Scored) -> None:
    np.save(path / "query_index.npy", scored.query_index)
    np.save(path / "fold_id.npy", scored.fold_id)
    np.save(path / "rankings.npy", scored.rankings)
    np.save(path / "scores.npy", scored.scores)
    np.save(path / "truth.npy", scored.truth)
    (path / "vocab.json").write_text(
        json.dumps(list(scored.vocab), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (path / "names.json").write_text(
        json.dumps(list(scored.names), ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _assess(artifact: Artifact, _record: ExperimentRecord) -> Scores:
    raw = json.loads(artifact("vocab.json").read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("vocab.json が配列ではありません")
    vocab = tuple(item for item in raw if isinstance(item, str))
    if len(vocab) != len(raw):
        raise ValueError("vocab.json に文字列以外が含まれています")
    return score_arrays(
        np.load(artifact("rankings.npy")),
        np.load(artifact("truth.npy")),
        np.load(artifact("fold_id.npy")),
        vocab,
    )


def _changed(variant: str) -> str:
    return {
        "E00": "個体ごとの最大コサイン類似度で上位5個体。new_individual は出さない",
        "E01": "最良類似度が外側学習個体の内側分割で決めた閾値未満なら、1位を new_individual にする",
        "E02": "予測した種の個体だけをギャラリーにする",
        "E03": "個体の画像類似度の上位3件の平均を使う",
        DIAGNOSTIC_RUN: "同じ E00 を画像単位の層化分割で採点する（選定には使わない）",
    }[variant]


def _record(
    run_id: str,
    *,
    data_hash: str,
    split_version: str,
    split_hash: str,
    scored: Scored,
    folds: list[float],
    overall: float,
) -> ExperimentRecord:
    return ExperimentRecord(
        competition_id=COMPETITION_ID,
        run_id=run_id,
        metric="map@5",
        greater_is_better=True,
        data_version="frozen-resnet18-v1",
        data_hash=data_hash,
        split_version=split_version,
        split_hash=split_hash,
        seed=SEED,
        hypothesis=_changed(run_id),
        changed_one_thing=_changed(run_id),
        model="frozen-resnet18",
        params={
            "known_map": scored.known_map,
            "known_queries": scored.n_known,
            "new_map": scored.new_map,
            "new_queries": scored.n_new,
            "thresholds": list(scored.thresholds),
            "variant": run_id if run_id != DIAGNOSTIC_RUN else "E00",
        },
        fold_scores=folds,
        oof_score=overall,
        code_version=code_version(REPO_ROOT),
    )


def _publish_one(
    store: RunStore,
    root: Path,
    plan: SelectionPlan,
    frame: Frame,
    embeddings: np.ndarray,
    weight_path: Path,
    asset: PinnedAsset,
    *,
    run_id: str,
    variant: str,
    split_version: str,
    folds: tuple[split.Fold, ...],
    data_hash: str,
    revision: str,
) -> None:
    source = _source(root, data_hash, variant, split_version)
    cache_dir = root / "outputs" / "cache" / "embeddings"
    with reserve_cv(store, run_id, source, {}, plan) as (reservation, start):
        assert start.recorder is not None
        cached = _materialize(
            start.recorder,
            root=root,
            weight_path=weight_path,
            asset=asset,
            cache_dir=cache_dir,
            embeddings=embeddings,
            frame=frame,
            data_hash=data_hash,
            revision=revision,
        )
        scored = evaluate(frame, cached, folds, variant, SEED)
        fold_scores, overall = score_arrays(
            scored.rankings, scored.truth, scored.fold_id, scored.vocab
        )
        publish_gated_cv(
            store,
            reservation,
            _record(
                run_id,
                data_hash=data_hash,
                split_version=split_version,
                split_hash=_split_hash(len(frame.image), folds),
                scored=scored,
                folds=fold_scores,
                overall=overall,
            ),
            lambda path: _write_scored(path, scored),
            source=source,
            before_training=start,
            assess=_assess,
            artifact_contract=CV_CONTRACT,
        )


def _materialize(
    recorder: CheckRecorder,
    *,
    root: Path,
    weight_path: Path,
    asset: PinnedAsset,
    cache_dir: Path,
    embeddings: np.ndarray,
    frame: Frame,
    data_hash: str,
    revision: str,
) -> np.ndarray:
    verify_pinned_asset(weight_path.parent, asset, recorder=recorder)
    files, receipt = DerivedAssetStore().get_or_compute(
        cache_dir,
        _cache_contract(root, data_hash, asset.files[weight_path.name], asset, revision),
        upstream_roots={"resnet18": weight_path.parent},
        compute=lambda directory: embed.write_cache(
            directory, embeddings, list(frame.image), revision=revision
        ),
        recorder=recorder,
    )
    manifest_sha = receipt["manifest_sha256"]
    if not isinstance(manifest_sha, str):
        raise ValueError("キャッシュのマニフェストハッシュがありません")

    def check_weights() -> dict[str, object]:
        state = torch.load(weight_path, weights_only=True)
        model = embed.resnet18_encoder(state)
        probe = embed.encode_batch(
            model, np.zeros((1, 3, embed.IMAGE_SIZE, embed.IMAGE_SIZE), dtype=np.float32)
        )
        if probe.shape != (1, embed.EMBEDDING_DIM):
            raise ValueError(f"ResNet-18 の出力次元が違います: {probe.shape}")
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError("ResNet-18 が凍結されていません")
        return {"dim": embed.EMBEDDING_DIM}

    def check_cache() -> dict[str, object]:
        cached = np.load(files / "embeddings.npy")
        norms = np.linalg.norm(cached, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-5):
            raise ValueError("キャッシュした埋め込みが L2 正規化されていません")
        return {"rows": int(cached.shape[0]), "dim": int(cached.shape[1])}

    def check_rank() -> dict[str, object]:
        cached = np.load(files / "embeddings.npy")
        labels, _scores = rank.rank_queries(
            cached[:1],
            cached[:1],
            np.asarray(frame.individual_id[:1], dtype=str),
            np.asarray(frame.species[:1], dtype=str),
            variant="E00",
        )
        flat = [label for label in labels[0] if label]
        if len(flat) > metric.TOP_K or len(flat) != len(set(flat)):
            raise ValueError("上位件数が 5 を超えるか、重複しています")
        return {"top_k": metric.TOP_K}

    recorder.run(
        "external_assets",
        kind="asset",
        boundary="model_load",
        subject_paths={"weights": weight_path},
        check=lambda: {"revision": revision},
    )
    recorder.run(
        "model_load",
        kind="invariant",
        boundary="model_load",
        subject_paths={"weights": weight_path},
        check=check_weights,
    )
    recorder.run(
        "derived_cache",
        kind="asset",
        boundary="feature_build",
        subject_hashes={"manifest": manifest_sha},
        check=check_cache,
    )
    recorder.run(
        "pre_postprocess",
        kind="invariant",
        boundary="pre_postprocess",
        subject_hashes={"data_hash": data_hash},
        check=check_rank,
    )
    return np.load(files / "embeddings.npy")


def _train_view(frame: Frame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = np.array(frame.train, dtype=bool)
    indexes = np.flatnonzero(mask).astype(np.int64)
    return (
        indexes,
        np.asarray(frame.individual_id, dtype=str)[indexes],
        np.asarray(frame.species, dtype=str)[indexes],
    )


def _global_folds(local: tuple[split.Fold, ...], train_index: np.ndarray) -> tuple[split.Fold, ...]:
    folds: list[split.Fold] = []
    for fold in local:
        folds.append(
            split.Fold(train_index[fold.train_idx], train_index[fold.query_idx], fold.labels)
        )
    return tuple(folds)


def publish_suite(
    root: Path,
    frame: Frame,
    embeddings: np.ndarray,
    weight_path: Path,
    *,
    revision: str,
) -> str:
    """E00–E03 を選定し、E00R は別計画の診断として公開する。勝者の run_id を返す。"""
    if embeddings.shape[0] != len(frame.image):
        raise ValueError("埋め込みの行数が画像数と一致しません")
    if weight_path.name != "resnet18.pth":
        raise ValueError("重みファイル名は resnet18.pth です")
    plan = load_plan(root)
    data_hash = fingerprint(frame, weight_path)
    asset = _pinned(weight_path, revision)
    train_index, train_ids, train_species = _train_view(frame)
    open_folds = _global_folds(
        split.individual_open_split(train_ids, train_species, n_folds=3, seed=SEED),
        train_index,
    )
    random_folds = _global_folds(
        split.image_random_split(train_ids, train_species, n_folds=3, seed=SEED),
        train_index,
    )
    store = RunStore(root)
    for run_id in plan.candidates:
        _publish_one(
            store,
            root,
            plan,
            frame,
            embeddings,
            weight_path,
            asset,
            run_id=run_id,
            variant=run_id,
            split_version=MAIN_SPLIT,
            folds=open_folds,
            data_hash=data_hash,
            revision=revision,
        )
    if plan.configuration is None:
        raise ValueError("選定計画に実効設定がありません")
    diagnostic = SelectionPlan(
        candidates=(DIAGNOSTIC_RUN,),
        tolerance=0.005,
        configuration={**dict(plan.configuration), "split_version": DIAGNOSTIC_SPLIT},
        score_basis="pooled",
    )
    _publish_one(
        store,
        root,
        diagnostic,
        frame,
        embeddings,
        weight_path,
        asset,
        run_id=DIAGNOSTIC_RUN,
        variant="E00",
        split_version=DIAGNOSTIC_SPLIT,
        folds=random_folds,
        data_hash=data_hash,
        revision=revision,
    )
    selection = select_runs(store, plan, _assess)
    receipt = root / "outputs" / "selection.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    write_selection(receipt, selection)
    _export(
        store,
        root,
        plan,
        receipt,
        frame,
        embeddings,
        weight_path,
        asset,
        data_hash,
        revision,
        selection.winner,
    )
    return selection.winner


def _export(
    store: RunStore,
    root: Path,
    plan: SelectionPlan,
    receipt: Path,
    frame: Frame,
    embeddings: np.ndarray,
    weight_path: Path,
    asset: PinnedAsset,
    data_hash: str,
    revision: str,
    winner: str,
) -> None:
    test_index = np.flatnonzero(~np.array(frame.train, dtype=bool)).astype(np.int64)
    train_index = np.flatnonzero(np.array(frame.train, dtype=bool)).astype(np.int64)
    if len(test_index) == 0:
        raise ValueError("提出用のテスト画像がありません")
    source = _source(root, data_hash, winner if winner != DIAGNOSTIC_RUN else "E00", MAIN_SPLIT)
    cache_dir = root / "outputs" / "cache" / "embeddings"

    def write(path: Path, record: ExperimentRecord) -> None:
        variant = str(record.params["variant"])
        files = _published_cache(cache_dir)
        matrix = np.load(files / "embeddings.npy")
        ids = np.asarray(frame.individual_id, dtype=str)
        species = np.asarray(frame.species, dtype=str)
        threshold = None
        if variant == "E01":
            threshold = rank.fit_open_set_threshold(
                matrix[train_index],
                ids[train_index],
                species[train_index],
                seed=SEED,
            )
        labels, _scores = rank.rank_queries(
            matrix[test_index],
            matrix[train_index],
            ids[train_index],
            species[train_index],
            variant=variant,
            threshold=threshold,
        )
        destination = path / "submission.csv"
        with destination.open("w", newline="", encoding="utf-8") as handle:
            handle.write("image,predictions\n")
            for index, row in zip(test_index.tolist(), labels, strict=True):
                handle.write(f"{frame.image[index]},{metric.prediction_string(row)}\n")

    def check_outputs(path: Path, recorder: CheckRecorder) -> None:
        _materialize(
            recorder,
            root=root,
            weight_path=weight_path,
            asset=asset,
            cache_dir=cache_dir,
            embeddings=embeddings,
            frame=frame,
            data_hash=data_hash,
            revision=revision,
        )
        text = (path / "submission.csv").read_text(encoding="utf-8")
        for line in text.splitlines()[1:]:
            tokens = line.split(",", 1)[1].split(" ")
            if not 1 <= len(tokens) <= metric.TOP_K or len(tokens) != len(set(tokens)):
                raise ValueError("提出文字列が最大 5 件の重複なしではありません")

    publish_export(
        store,
        "F00",
        plan=plan,
        receipt=receipt,
        assess=_assess,
        source=source,
        write=write,
        required_outputs=("submission.csv",),
        validate_outputs=lambda path: check_submission_file(path / "submission.csv"),
        check_outputs=check_outputs,
        artifact_contract=EXPORT_CONTRACT,
    )


def _published_cache(cache_dir: Path) -> Path:
    current = json.loads((cache_dir / "CURRENT").read_text(encoding="utf-8"))
    generation = str(current["generation"])
    return cache_dir / "generations" / generation / "files"


def check_submission_file(path: Path) -> None:
    text = path.read_text(encoding="utf-8").splitlines()
    if not text or text[0] != "image,predictions":
        raise ValueError("提出ヘッダが image,predictions ではありません")
    seen: set[str] = set()
    for line in text[1:]:
        image, _sep, predictions = line.partition(",")
        tokens = predictions.split(" ")
        if (
            not image
            or image in seen
            or not 1 <= len(tokens) <= metric.TOP_K
            or len(tokens) != len(set(tokens))
        ):
            raise ValueError(f"提出行が不正です: {line}")
        seen.add(image)


def official_frame(root: Path) -> tuple[Frame, list[Path]]:
    """公式 CSV の並びで、学習画像の後ろに sample 順のテスト画像を続ける。"""
    train_csv, sample_csv, train_dir, test_dir = prepare.official_paths(root)
    rows = prepare.load_train_csv(train_csv)
    header = prepare.read_header(sample_csv)
    if "image" not in header:
        raise ValueError("sample_submission.csv に image 列がありません")
    with sample_csv.open(newline="", encoding="utf-8") as handle:
        test_images = [(row["image"] or "").strip() for row in csv.DictReader(handle)]
    if not test_images:
        raise ValueError("sample_submission.csv に画像がありません")
    images = [row["image"] for row in rows] + test_images
    species = [row["species"] for row in rows] + ["unknown"] * len(test_images)
    individuals = [row["individual_id"] for row in rows] + ["held-out"] * len(test_images)
    train = (True,) * len(rows) + (False,) * len(test_images)
    paths = [train_dir / name for name in images[: len(rows)]] + [
        test_dir / name for name in test_images
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("画像ファイルがありません: " + missing[0])
    return Frame(tuple(images), tuple(species), tuple(individuals), train), paths


def encode_paths(paths: list[Path], weight_path: Path, batch_size: int = 32) -> np.ndarray:
    state = torch.load(weight_path, weights_only=True)
    model = embed.resnet18_encoder(state)
    outputs: list[np.ndarray] = []
    for start in range(0, len(paths), batch_size):
        batch = [
            embed.preprocess(np.asarray(Image.open(path).convert("RGB")))
            for path in paths[start : start + batch_size]
        ]
        outputs.append(embed.encode_batch(model, np.stack(batch)))
    return np.concatenate(outputs)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    train_csv, _sample, train_dir, _test_dir = prepare.official_paths(root)
    if not train_csv.is_file() or not train_dir.is_dir():
        raise SystemExit(
            "公式の train.csv または train_images がありません。"
            "画像と Kaggle 認証が揃ってから実行します。"
            "合成データでの経路はテストが確認しています。"
        )
    weight_path = root / "data" / "weights" / "resnet18.pth"
    embed.download_imagenet_weights(weight_path)
    frame, paths = official_frame(root)
    embeddings = encode_paths(paths, weight_path)
    winner = publish_suite(root, frame, embeddings, weight_path, revision=embed.IMAGENET_REVISION)
    print(f"選定: {winner}")


if __name__ == "__main__":
    main()
