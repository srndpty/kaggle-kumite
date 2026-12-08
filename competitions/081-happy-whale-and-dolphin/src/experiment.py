"""E00–E03 と画像単位診断を Quality Gate v3 で公開する。"""

import csv
import hashlib
import io
import json
import re
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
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
from kumite.experiments import ExperimentRecord, read_records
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
_ATTEMPT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_]*")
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


_SHA256 = re.compile(r"[0-9a-f]{64}")


def image_manifest_sha(images: tuple[str, ...], contents: tuple[str, ...]) -> str:
    """画像名と画像ファイルの SHA-256 の対応表のハッシュ。埋め込みに使った実体を契約に結び付ける。"""
    if len(images) != len(contents) or not images:
        raise ValueError("画像名と画像ハッシュの件数が一致しません")
    if any(_SHA256.fullmatch(item) is None for item in contents):
        raise ValueError("画像ハッシュが SHA-256 の 16 進表記ではありません")
    payload = json.dumps(list(zip(images, contents, strict=True)), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def fingerprint(frame: Frame, weight_path: Path, images_sha: str) -> str:
    payload = json.dumps(frame.rows(), ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(payload.encode())
    digest.update(file_sha256(weight_path).encode())
    digest.update(images_sha.encode())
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


@dataclass(frozen=True)
class View:
    """埋め込みの入力の切り方。full は画像全体、fullbody は外部の全身 bbox で切り出す。"""

    name: str
    extra_inputs: tuple[tuple[str, str], ...] = ()

    @property
    def cache(self) -> str:
        return "embeddings" if self.name == "full" else f"embeddings-{self.name}"


FULL = View("full")


def view_hash(data_hash: str, view: View) -> str:
    """切り方の外部入力（bbox CSV）を、実行契約のデータハッシュに含める。"""
    if not view.extra_inputs:
        return data_hash
    digest = hashlib.sha256(data_hash.encode())
    for name, value in view.extra_inputs:
        digest.update(f"{name}={value}".encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class Inputs:
    """1 回の実行の入力。images_sha は埋め込み時に読んだ画像ファイルの内容から作る。"""

    root: Path
    frame: Frame
    weight_path: Path
    revision: str
    images_sha: str

    def __post_init__(self) -> None:
        if _SHA256.fullmatch(self.images_sha) is None:
            raise ValueError("images_sha が SHA-256 の 16 進表記ではありません")
        if self.weight_path.name != "resnet18.pth":
            raise ValueError("重みファイル名は resnet18.pth です")

    @cached_property
    def asset(self) -> PinnedAsset:
        return _pinned(self.weight_path, self.revision)

    @cached_property
    def base_hash(self) -> str:
        return fingerprint(self.frame, self.weight_path, self.images_sha)

    def data_hash(self, view: View) -> str:
        return view_hash(self.base_hash, view)

    def cache_dir(self, view: View) -> Path:
        return self.root / "outputs" / "cache" / view.cache


def _cache_contract(inputs: Inputs, view: View) -> DerivedAssetContract:
    return DerivedAssetContract(
        name=view.cache,
        schema_version=1,
        input_hashes={
            "table": inputs.data_hash(view),
            "images": inputs.images_sha,
            "weights": inputs.asset.files[inputs.weight_path.name],
            **dict(view.extra_inputs),
        },
        upstream_assets=(inputs.asset,),
        generator=SourceSpec(inputs.root, SOURCE_FILES, SETTINGS, import_roots=("src",)),
        runtime={
            "backbone": "resnet18",
            "image_size": str(embed.IMAGE_SIZE),
            "revision": inputs.revision,
        },
        output_contract=CACHE_CONTRACT,
    )


@dataclass(frozen=True)
class CacheUse:
    """検証済みのキャッシュ世代と、そこから読んだ行列。"""

    generation: str
    manifest_sha256: str
    files: Path
    matrix: np.ndarray


def _fetch_cache(
    inputs: Inputs,
    view: View,
    *,
    embeddings: np.ndarray | None,
    recorder: CheckRecorder | None,
) -> CacheUse:
    """embeddings があれば取得または生成、無ければ既存の公開世代を読み取り専用で照合する。

    行列は照合済みハッシュと一致したバイト列からだけ読む（照合後の差し替えを拒否する）。
    """
    store = DerivedAssetStore()
    contract = _cache_contract(inputs, view)
    roots = {"resnet18": inputs.weight_path.parent}
    cache_dir = inputs.cache_dir(view)
    if embeddings is None:
        files, receipt = store.verify_cached(
            cache_dir, contract, upstream_roots=roots, recorder=recorder
        )
    else:
        matrix = embeddings
        files, receipt = store.get_or_compute(
            cache_dir,
            contract,
            upstream_roots=roots,
            compute=lambda directory: embed.write_cache(
                directory, matrix, list(inputs.frame.image), revision=inputs.revision
            ),
            recorder=recorder,
        )
    generation = receipt["generation"]
    manifest_sha = receipt["manifest_sha256"]
    hashes = receipt["files"]
    if not isinstance(generation, str) or not isinstance(manifest_sha, str):
        raise ValueError("キャッシュの世代かマニフェストハッシュがありません")
    if not isinstance(hashes, dict):
        raise ValueError("キャッシュのファイルハッシュがありません")
    payload = (files / "embeddings.npy").read_bytes()
    if hashlib.sha256(payload).hexdigest() != hashes.get("embeddings.npy"):
        raise ValueError("照合後に埋め込みキャッシュが変わりました")
    return CacheUse(generation, manifest_sha, files, np.load(io.BytesIO(payload)))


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


def _predict(
    embeddings: np.ndarray,
    train_idx: np.ndarray,
    query_idx: np.ndarray,
    ids: np.ndarray,
    species: np.ndarray,
    variant: str,
    seed: int,
) -> tuple[list[list[str]], np.ndarray, float | None]:
    """ギャラリー行だけで閾値を決めて、クエリを順位付けする。P6A の閾値はクエリの類似度だけで決める。"""
    if variant == "P6A":
        return rank.rank_by_ratio(
            embeddings[query_idx], embeddings[train_idx], ids[train_idx], species[train_idx]
        )
    threshold = None
    if variant == "E01":
        threshold = rank.fit_open_set_threshold(
            embeddings[train_idx], ids[train_idx], species[train_idx], seed=seed
        )
    labels, scores = rank.rank_queries(
        embeddings[query_idx],
        embeddings[train_idx],
        ids[train_idx],
        species[train_idx],
        variant=variant,
        threshold=threshold,
    )
    return labels, scores, threshold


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
        labels, scores, threshold = _predict(
            embeddings, fold.train_idx, fold.query_idx, ids, species, variant, seed
        )
        if threshold is not None:
            thresholds.append(threshold)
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


def validate_attempt(attempt: str) -> None:
    """試行名は run_id の接尾辞にする。空文字はレシピ名をそのまま run_id にする。"""
    if attempt != "" and _ATTEMPT.fullmatch(attempt) is None:
        raise ValueError(
            f"attempt {attempt!r} は英数字で始まり、英数字と _ だけからなる必要があります"
        )


def run_id_for(recipe: str, attempt: str) -> str:
    """レシピ名と、記録する run_id を分ける。空の試行ではレシピ名が run_id になる。"""
    validate_attempt(attempt)
    if attempt == "":
        return recipe
    return f"{recipe}-{attempt}"


def _configuration(plan: SelectionPlan, attempt: str, **extra: object) -> dict[str, object]:
    if plan.configuration is None:
        raise ValueError("選定計画に実効設定がありません")
    configuration = dict(plan.configuration)
    if attempt:
        configuration["attempt"] = attempt
    configuration.update(extra)
    return configuration


def _attempted(plan: SelectionPlan, attempt: str) -> SelectionPlan:
    """候補の run_id だけを試行名付きにし、空の試行では計画そのものを返す。"""
    validate_attempt(attempt)
    if attempt == "":
        return plan
    return SelectionPlan(
        candidates=tuple(run_id_for(recipe, attempt) for recipe in plan.candidates),
        tolerance=plan.tolerance,
        configuration=_configuration(plan, attempt),
        score_basis=plan.score_basis,
    )


def _selection_receipt(root: Path, attempt: str) -> Path:
    name = "selection.json" if attempt == "" else f"selection-{attempt}.json"
    return root / "outputs" / name


def _changed(story: str) -> str:
    return {
        "E00": "個体ごとの最大コサイン類似度で上位5個体。new_individual は出さない",
        "E01": "最良類似度が外側学習個体の内側分割で決めた閾値未満なら、1位を new_individual にする",
        "E02": "予測した種の個体だけをギャラリーにする",
        "E03": "個体の画像類似度の上位3件の平均を使う",
        DIAGNOSTIC_RUN: "同じ E00 を画像単位の層化分割で採点する（選定には使わない）",
        "P6A": "E00 に、クエリの最良類似度の 16.5% 分位で決めた new_individual をスコア順に差し込む（1 位）",
        "P6B": "全身 bbox で切り出してから埋め込む（上位解法に共通）。順位は E00",
        "P6AB": "P6B の埋め込みに P6A の規則",
    }[story]


def _record(
    run_id: str,
    *,
    data_hash: str,
    split_version: str,
    split_hash: str,
    scored: Scored,
    folds: list[float],
    overall: float,
    variant: str,
    view: View,
    story: str,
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
        hypothesis=_changed(story),
        changed_one_thing=_changed(story),
        model="frozen-resnet18",
        params={
            "known_map": scored.known_map,
            "known_queries": scored.n_known,
            "new_map": scored.new_map,
            "new_queries": scored.n_new,
            "thresholds": list(scored.thresholds),
            "variant": variant,
            "view": view.name,
        },
        fold_scores=folds,
        oof_score=overall,
        code_version=code_version(REPO_ROOT),
    )


def _publish_one(
    store: RunStore,
    inputs: Inputs,
    plan: SelectionPlan,
    embeddings: np.ndarray,
    *,
    run_id: str,
    variant: str,
    story: str,
    split_version: str,
    folds: tuple[split.Fold, ...],
    view: View = FULL,
) -> None:
    if embeddings.shape[0] != len(inputs.frame.image):
        raise ValueError("埋め込みの行数が画像数と一致しません")
    data_hash = inputs.data_hash(view)
    source = _source(inputs.root, data_hash, variant, split_version)
    with reserve_cv(store, run_id, source, {}, plan) as (reservation, start):
        assert start.recorder is not None
        cached = _checked_cache(start.recorder, inputs, view, embeddings=embeddings)
        scored = evaluate(inputs.frame, cached.matrix, folds, variant, SEED)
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
                split_hash=_split_hash(len(inputs.frame.image), folds),
                scored=scored,
                folds=fold_scores,
                overall=overall,
                variant=variant,
                view=view,
                story=story,
            ),
            lambda path: _write_scored(path, scored),
            source=source,
            before_training=start,
            assess=_assess,
            artifact_contract=CV_CONTRACT,
        )


def _checked_cache(
    recorder: CheckRecorder, inputs: Inputs, view: View, *, embeddings: np.ndarray | None
) -> CacheUse:
    """重み・キャッシュ・順位付けの境界検査を記録し、照合済みの世代を返す。"""
    weight_path = inputs.weight_path
    verify_pinned_asset(weight_path.parent, inputs.asset, recorder=recorder)
    cached = _fetch_cache(inputs, view, embeddings=embeddings, recorder=recorder)
    frame = inputs.frame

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
        matrix = cached.matrix
        if matrix.shape[0] != len(frame.image):
            raise ValueError("キャッシュの行数が画像数と一致しません")
        norms = np.linalg.norm(matrix, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-5):
            raise ValueError("キャッシュした埋め込みが L2 正規化されていません")
        return {
            "rows": int(matrix.shape[0]),
            "dim": int(matrix.shape[1]),
            "generation": cached.generation,
        }

    def check_rank() -> dict[str, object]:
        labels, _scores = rank.rank_queries(
            cached.matrix[:1],
            cached.matrix[:1],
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
        check=lambda: {"revision": inputs.revision},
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
        subject_hashes={"manifest": cached.manifest_sha256, "images": inputs.images_sha},
        check=check_cache,
    )
    recorder.run(
        "pre_postprocess",
        kind="invariant",
        boundary="pre_postprocess",
        subject_hashes={"data_hash": inputs.data_hash(view)},
        check=check_rank,
    )
    return cached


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


def open_folds(frame: Frame) -> tuple[split.Fold, ...]:
    train_index, train_ids, train_species = _train_view(frame)
    return _global_folds(
        split.individual_open_split(train_ids, train_species, n_folds=3, seed=SEED),
        train_index,
    )


def publish_suite(inputs: Inputs, embeddings: np.ndarray, *, attempt: str = "") -> str:
    """E00–E03 を選定し、E00R は別計画の診断として公開する。勝者の run_id を返す。

    attempt はレシピ名の後ろに付ける試行名。空なら run_id はレシピ名のまま。
    順位の規則（variant）と仮説の文はレシピに固定し、run_id では引かない。
    """
    root, frame = inputs.root, inputs.frame
    base = load_plan(root)
    plan = _attempted(base, attempt)
    train_index, train_ids, train_species = _train_view(frame)
    main_folds = open_folds(frame)
    random_folds = _global_folds(
        split.image_random_split(train_ids, train_species, n_folds=3, seed=SEED),
        train_index,
    )
    store = RunStore(root)
    for recipe, run_id in zip(base.candidates, plan.candidates, strict=True):
        _publish_one(
            store,
            inputs,
            plan,
            embeddings,
            run_id=run_id,
            variant=recipe,
            story=recipe,
            split_version=MAIN_SPLIT,
            folds=main_folds,
        )
    diagnostic_id = run_id_for(DIAGNOSTIC_RUN, attempt)
    diagnostic = SelectionPlan(
        candidates=(diagnostic_id,),
        tolerance=0.005,
        configuration=_configuration(plan, attempt, split_version=DIAGNOSTIC_SPLIT),
        score_basis="pooled",
    )
    _publish_one(
        store,
        inputs,
        diagnostic,
        embeddings,
        run_id=diagnostic_id,
        variant="E00",
        story=DIAGNOSTIC_RUN,
        split_version=DIAGNOSTIC_SPLIT,
        folds=random_folds,
    )
    selection = select_runs(store, plan, _assess)
    receipt = _selection_receipt(root, attempt)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    write_selection(receipt, selection)
    variant_of = dict(zip(plan.candidates, base.candidates, strict=True))
    export(
        store,
        inputs,
        plan,
        receipt,
        export_id=run_id_for("F00", attempt),
        variant=variant_of[selection.winner],
        view=FULL,
    )
    return selection.winner


P6_RUNS: tuple[tuple[str, str, str], ...] = (
    # (run_id, 順位の規則, 埋め込みの切り方)
    ("P6A", "P6A", "full"),
    ("P6B", "E00", "fullbody"),
    ("P6AB", "P6A", "fullbody"),
)


def publish_p6(
    inputs: Inputs, views: dict[str, tuple[View, np.ndarray]], *, attempt: str = ""
) -> None:
    """P6 の run を、1 件ずつの計画で公開して export する。選定はやり直さない（診断）。"""
    plan = load_plan(inputs.root)
    if plan.configuration is None:
        raise ValueError("選定計画に実効設定がありません")
    main_folds = open_folds(inputs.frame)
    store = RunStore(inputs.root)
    for recipe, variant, view_name in P6_RUNS:
        view, embeddings = views[view_name]
        run_id = run_id_for(recipe, attempt)
        single = SelectionPlan(
            candidates=(run_id,),
            tolerance=plan.tolerance,
            configuration=_configuration(plan, attempt),
            score_basis="pooled",
        )
        _publish_one(
            store,
            inputs,
            single,
            embeddings,
            run_id=run_id,
            variant=variant,
            story=recipe,
            split_version=MAIN_SPLIT,
            folds=main_folds,
            view=view,
        )
        selection = select_runs(store, single, _assess)
        receipt = inputs.root / "outputs" / f"selection-{run_id}.json"
        write_selection(receipt, selection)
        export(
            store,
            inputs,
            single,
            receipt,
            export_id=f"F-{run_id}",
            variant=variant,
            view=view,
        )


def export(
    store: RunStore,
    inputs: Inputs,
    plan: SelectionPlan,
    receipt: Path,
    *,
    export_id: str,
    variant: str,
    view: View,
) -> None:
    """選定済み run の提出を、照合済みのキャッシュ世代だけから作る。

    write で照合して使った世代を、check_outputs で記録する世代と突き合わせる。
    """
    frame = inputs.frame
    test_index = np.flatnonzero(~np.array(frame.train, dtype=bool)).astype(np.int64)
    train_index = np.flatnonzero(np.array(frame.train, dtype=bool)).astype(np.int64)
    if len(test_index) == 0:
        raise ValueError("提出用のテスト画像がありません")
    test_images = tuple(frame.image[index] for index in test_index.tolist())
    vocabulary = frozenset(frame.individual_id[index] for index in train_index.tolist()) | {
        metric.NEW_INDIVIDUAL
    }
    source = _source(inputs.root, inputs.data_hash(view), variant, MAIN_SPLIT)
    used: list[CacheUse] = []

    def write(path: Path, record: ExperimentRecord) -> None:
        if str(record.params["variant"]) != variant:
            raise ValueError("export する run の規則が、export の指定と違います")
        if str(record.params["view"]) != view.name:
            raise ValueError("export する run の切り方が、export の指定と違います")
        cached = _fetch_cache(inputs, view, embeddings=None, recorder=None)
        used.append(cached)
        ids = np.asarray(frame.individual_id, dtype=str)
        species = np.asarray(frame.species, dtype=str)
        labels, _scores, _threshold = _predict(
            cached.matrix, train_index, test_index, ids, species, variant, SEED
        )
        with (path / "submission.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(prepare.SUBMISSION_COLUMNS)
            for image, row in zip(test_images, labels, strict=True):
                writer.writerow((image, metric.prediction_string(row)))

    def check_outputs(_path: Path, recorder: CheckRecorder) -> None:
        checked = _checked_cache(recorder, inputs, view, embeddings=None)
        if len(used) != 1:
            raise ValueError("提出を書いたキャッシュ世代が 1 つに定まりません")
        written = used[0]

        def same_generation() -> dict[str, object]:
            if (written.generation, written.manifest_sha256) != (
                checked.generation,
                checked.manifest_sha256,
            ):
                raise ValueError("提出に使ったキャッシュ世代と、検査した世代が違います")
            return {"generation": written.generation}

        recorder.run(
            "export_cache_identity",
            kind="evidence",
            boundary="feature_build",
            subject_hashes={"manifest": written.manifest_sha256},
            check=same_generation,
        )

    publish_export(
        store,
        export_id,
        plan=plan,
        receipt=receipt,
        assess=_assess,
        source=source,
        write=write,
        required_outputs=("submission.csv",),
        validate_outputs=lambda path: check_submission_file(
            path / "submission.csv", test_images, vocabulary
        ),
        check_outputs=check_outputs,
        artifact_contract=EXPORT_CONTRACT,
    )


def check_submission_file(path: Path, images: tuple[str, ...], vocabulary: frozenset[str]) -> None:
    """テスト画像の集合・順序と、予測ラベルの語彙・件数・重複を厳密に検査する。"""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if not rows or tuple(rows[0]) != prepare.SUBMISSION_COLUMNS:
        raise ValueError("提出ヘッダが image,predictions ではありません")
    body = rows[1:]
    if len(body) != len(images):
        raise ValueError(f"提出の行数が {len(body)} 件で、テスト画像 {len(images)} 件と違います")
    for line, (row, expected) in enumerate(zip(body, images, strict=True), start=2):
        if len(row) != 2:
            raise ValueError(f"{line} 行目の列数が 2 ではありません: {row}")
        image, predictions = row
        if image != expected:
            raise ValueError(f"{line} 行目の画像が {image!r} で、期待する {expected!r} と違います")
        tokens = predictions.split(" ")
        if not 1 <= len(tokens) <= metric.TOP_K or len(tokens) != len(set(tokens)):
            raise ValueError(
                f"{line} 行目の予測が 1〜5 件の重複なしではありません: {predictions!r}"
            )
        unknown = [token for token in tokens if token not in vocabulary]
        if unknown:
            raise ValueError(f"{line} 行目に学習に無いラベルがあります: {unknown}")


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


def crop(image: np.ndarray, box: prepare.Box) -> np.ndarray:
    """bbox を画像の範囲に収めて切り出す。収めた結果が空なら拒否する。"""
    height, width = image.shape[:2]
    x0, y0 = max(box[0], 0), max(box[1], 0)
    x1, y1 = min(box[2], width), min(box[3], height)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"bbox が画像の外です: {box} ({width}x{height})")
    return image[y0:y1, x0:x1]


def _load(item: tuple[Path, prepare.Box | None]) -> tuple[str, list[np.ndarray]]:
    """画像を 1 回だけ読み、そのバイト列の SHA-256 と、そこから作った入力を返す。"""
    path, box = item
    payload = path.read_bytes()
    with Image.open(io.BytesIO(payload)) as image:
        pixels = np.asarray(image.convert("RGB"))
    views = [embed.preprocess(pixels)]
    if box is not None:
        views.append(embed.preprocess(np.ascontiguousarray(crop(pixels, box))))
    return hashlib.sha256(payload).hexdigest(), views


@dataclass(frozen=True)
class Encoded:
    views: tuple[np.ndarray, ...]
    contents: tuple[str, ...]


def encode_paths(
    paths: list[Path],
    weight_path: Path,
    boxes: list[prepare.Box] | None = None,
    batch_size: int = 64,
    workers: int = 16,
) -> Encoded:
    """画像全体（と、boxes があれば切り出し）の埋め込みと、読んだ画像の SHA-256。paths の順。"""
    if boxes is not None and len(boxes) != len(paths):
        raise ValueError("bbox と画像の件数が一致しません")
    items = list(zip(paths, boxes if boxes is not None else [None] * len(paths), strict=True))
    state = torch.load(weight_path, weights_only=True)
    model = embed.resnet18_encoder(state)
    n_views = 1 if boxes is None else 2
    outputs: list[list[np.ndarray]] = [[] for _ in range(n_views)]
    contents: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(items), batch_size):
            batch = list(pool.map(_load, items[start : start + batch_size]))
            contents.extend(digest for digest, _views in batch)
            for view in range(n_views):
                stacked = np.stack([views[view] for _digest, views in batch])
                outputs[view].append(embed.encode_batch(model, stacked))
            done = min(start + batch_size, len(items))
            if done % (batch_size * 100) == 0 or done == len(items):
                print(f"埋め込み {done}/{len(items)}", flush=True)
    return Encoded(tuple(np.concatenate(parts) for parts in outputs), tuple(contents))


ROOT = Path(__file__).resolve().parents[1]


def _taken(store: RunStore) -> set[str]:
    found: set[str] = set()
    if store.log_path.is_file():
        found.update(record.run_id for record in read_records(store.log_path))
    if store.runs_dir.is_dir():
        found.update(
            path.name
            for path in store.runs_dir.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )
    return found


def planned_ids(
    root: Path, *, p6: bool, attempt: str
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[Path, ...]]:
    """この実行が予約する CV の run_id、export の run_id、選定レシート。"""
    validate_attempt(attempt)
    if p6:
        cv_ids = tuple(run_id_for(recipe, attempt) for recipe, _variant, _view in P6_RUNS)
        export_ids = tuple(f"F-{run_id}" for run_id in cv_ids)
        receipts = tuple(root / "outputs" / f"selection-{run_id}.json" for run_id in cv_ids)
        return cv_ids, export_ids, receipts
    recipes = tuple(load_plan(root).candidates)
    cv_ids = tuple(run_id_for(recipe, attempt) for recipe in (*recipes, DIAGNOSTIC_RUN))
    export_ids = (run_id_for("F00", attempt),)
    return cv_ids, export_ids, (_selection_receipt(root, attempt),)


def refuse_if_recorded(root: Path, *, p6: bool, attempt: str) -> None:
    """同じ run_id が残っているときは、埋め込みを始める前に止める。"""
    cv_ids, export_ids, receipts = planned_ids(root, p6=p6, attempt=attempt)
    busy = [run_id for run_id in cv_ids if run_id in _taken(RunStore(root))]
    busy.extend(
        run_id for run_id in export_ids if run_id in _taken(RunStore(root / "outputs" / "exports"))
    )
    busy.extend(str(path.relative_to(root)) for path in receipts if path.exists())
    if busy:
        shown = ", ".join(busy)
        raise SystemExit(
            f"記録済みです: {shown}。別の --attempt（例: r2）を指定してください。既存のログは残します。"
        )


def parse_cli(argv: list[str]) -> tuple[bool, str]:
    p6 = False
    attempt = ""
    pending = argv[1:]
    while pending:
        item = pending.pop(0)
        if item == "--p6":
            p6 = True
        elif item == "--attempt":
            if not pending:
                raise SystemExit("--attempt には試行名が必要です（例: r2）")
            attempt = pending.pop(0)
        elif item.startswith("--attempt="):
            attempt = item.split("=", 1)[1]
        else:
            raise SystemExit(f"未知の引数です: {item}")
    try:
        validate_attempt(attempt)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    return p6, attempt


def main(root: Path = ROOT, *, p6: bool = False, attempt: str = "") -> None:
    train_csv, _sample, train_dir, _test_dir = prepare.official_paths(root)
    if not train_csv.is_file() or not train_dir.is_dir():
        raise SystemExit(
            "公式の train.csv または train_images がありません。"
            "画像と Kaggle 認証が揃ってから実行します。"
            "合成データでの経路はテストが確認しています。"
        )
    refuse_if_recorded(root, p6=p6, attempt=attempt)
    weight_path = root / "data" / "weights" / "resnet18.pth"
    embed.download_imagenet_weights(weight_path)
    frame, paths = official_frame(root)
    if not p6:
        encoded = encode_paths(paths, weight_path)
        inputs = Inputs(
            root,
            frame,
            weight_path,
            embed.IMAGENET_REVISION,
            image_manifest_sha(frame.image, encoded.contents),
        )
        print(f"選定: {publish_suite(inputs, encoded.views[0], attempt=attempt)}")
        return
    train_boxes_csv, test_boxes_csv = prepare.fullbody_paths(root)
    boxes = prepare.load_fullbody_boxes(train_boxes_csv) | prepare.load_fullbody_boxes(
        test_boxes_csv
    )
    missing = [name for name in frame.image if name not in boxes]
    if missing:
        raise ValueError(f"全身 bbox が無い画像があります: {missing[0]}")
    encoded = encode_paths(paths, weight_path, [boxes[name] for name in frame.image])
    full, cropped = encoded.views
    fullbody = View(
        "fullbody",
        (
            ("fullbody_train", file_sha256(train_boxes_csv)),
            ("fullbody_test", file_sha256(test_boxes_csv)),
        ),
    )
    inputs = Inputs(
        root,
        frame,
        weight_path,
        embed.IMAGENET_REVISION,
        image_manifest_sha(frame.image, encoded.contents),
    )
    publish_p6(inputs, {"full": (FULL, full), "fullbody": (fullbody, cropped)}, attempt=attempt)


if __name__ == "__main__":
    _p6, _attempt = parse_cli(sys.argv)
    main(p6=_p6, attempt=_attempt)
