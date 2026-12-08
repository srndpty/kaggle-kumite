import shutil
from pathlib import Path

import experiment
import numpy as np
import pytest
import torch
from embed import encode_batch, preprocess
from experiment import (
    FULL,
    SOURCE_FILES,
    Frame,
    Inputs,
    View,
    check_submission_file,
    encode_paths,
    image_manifest_sha,
    publish_p6,
    publish_suite,
)
from PIL import Image
from torchvision.models import resnet18

from kumite.runs import RunStore

REAL = Path(__file__).resolve().parents[1]


def _stage(tmp_path: Path) -> Path:
    root = tmp_path / "competition"
    for name in SOURCE_FILES:
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REAL / name, destination)
    return root


def _weights(tmp_path: Path) -> Path:
    torch.manual_seed(42)
    path = tmp_path / "weights" / "resnet18.pth"
    path.parent.mkdir(parents=True)
    torch.save(resnet18(weights=None).state_dict(), path)
    return path


def _inputs(root: Path, frame: Frame, weights: Path, revision: str) -> Inputs:
    contents = tuple(f"{index:064x}" for index in range(len(frame.image)))
    return Inputs(root, frame, weights, revision, image_manifest_sha(frame.image, contents))


def _orthogonal_frame() -> tuple[Frame, np.ndarray]:
    images: list[str] = []
    species: list[str] = []
    individuals: list[str] = []
    vectors: list[np.ndarray] = []
    width = 16
    for group in range(2):
        for offset in range(6):
            individual = group * 6 + offset
            for shot in range(2):
                vector = np.zeros(width, dtype=np.float64)
                vector[individual] = 1.0
                vector[(individual + 1) % width] = 0.02 * shot
                images.append(f"s{group}_{individual}_{shot}.jpg")
                species.append(f"sp{group}")
                individuals.append(f"id{individual:02d}")
                vectors.append(vector)
    for index in range(2):
        vector = np.zeros(width, dtype=np.float64)
        vector[index] = 1.0
        images.append(f"test_{index}.jpg")
        species.append("sp0")
        individuals.append(f"id{index:02d}")
        vectors.append(vector)
    frame = Frame(tuple(images), tuple(species), tuple(individuals), (True,) * 24 + (False,) * 2)
    return frame, np.stack(vectors)


def test_gate_selects_the_threshold_rule(tmp_path: Path) -> None:
    root = _stage(tmp_path)
    frame, embeddings = _orthogonal_frame()
    winner = publish_suite(
        _inputs(root, frame, _weights(tmp_path), "orthogonal-fixture"), embeddings
    )
    assert winner == "E01"
    store = RunStore(root)
    assert store.record("E00").split_version == "individual-open-v1"
    assert store.record("E00R").split_version == "image-random-v1"
    assert store.record("E01").oof_score > store.record("E00").oof_score + 0.005
    submission = (
        RunStore(root / "outputs" / "exports").runs_dir / "F00" / "submission.csv"
    ).read_text(encoding="utf-8")
    assert submission.splitlines()[0] == "image,predictions"
    assert "test_0.jpg" in submission


def test_attempt_appends_a_new_run_id(tmp_path: Path) -> None:
    """レシピ名は規則のまま、run_id と export だけを試行名付きで追記する。"""
    root = _stage(tmp_path)
    frame, embeddings = _orthogonal_frame()
    inputs = _inputs(root, frame, _weights(tmp_path), "orthogonal-fixture")
    assert publish_suite(inputs, embeddings) == "E01"
    log = (root / "experiments.jsonl").read_bytes()
    receipt = (root / "outputs" / "selection.json").read_bytes()
    assert publish_suite(inputs, embeddings, attempt="r2") == "E01-r2"
    assert (root / "experiments.jsonl").read_bytes().startswith(log)
    assert (root / "outputs" / "selection.json").read_bytes() == receipt
    store = RunStore(root)
    rerun = store.record("E01-r2")
    assert rerun.params["variant"] == "E01"
    assert rerun.hypothesis == store.record("E01").hypothesis
    diagnostic = store.record("E00R-r2")
    assert diagnostic.params["variant"] == "E00"
    assert diagnostic.hypothesis == store.record("E00R").hypothesis
    assert diagnostic.hypothesis != store.record("E00").hypothesis
    exports = RunStore(root / "outputs" / "exports").runs_dir
    assert (exports / "F00" / "submission.csv").is_file()
    assert (exports / "F00-r2" / "submission.csv").is_file()
    with pytest.raises(SystemExit, match="E00-r2"):
        experiment.refuse_if_recorded(root, p6=False, attempt="r2")
    experiment.refuse_if_recorded(root, p6=False, attempt="r3")


def test_recorded_run_stops_before_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _stage(tmp_path)
    data = root / "data"
    (data / "train_images").mkdir(parents=True)
    (data / "train.csv").write_text("image,species,individual_id\n", encoding="utf-8")
    (root / "outputs" / "runs" / "E00").mkdir(parents=True)

    def boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("埋め込みを始めています")

    monkeypatch.setattr(experiment, "encode_paths", boom)
    monkeypatch.setattr(experiment.embed, "download_imagenet_weights", boom)
    with pytest.raises(SystemExit, match="E00"):
        experiment.main(root)


def test_attempt_token_and_p6_ids(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="attempt"):
        experiment.run_id_for("E00", "r2!")
    with pytest.raises(SystemExit, match="attempt"):
        experiment.parse_cli(["experiment.py", "--attempt", "r2!"])
    assert experiment.parse_cli(["experiment.py", "--p6", "--attempt", "r2"]) == (True, "r2")
    root = _stage(tmp_path)
    cv_ids, export_ids, _receipts = experiment.planned_ids(root, p6=True, attempt="r2")
    assert cv_ids == ("P6A-r2", "P6B-r2", "P6AB-r2")
    assert export_ids == ("F-P6A-r2", "F-P6B-r2", "F-P6AB-r2")


def test_p6_attempt_keeps_the_ranking_rule(tmp_path: Path) -> None:
    root = _stage(tmp_path)
    frame, embeddings = _orthogonal_frame()
    rng = np.random.default_rng(0)
    cropped = embeddings + 0.05 * rng.random(embeddings.shape)
    fullbody = View("fullbody", (("fullbody_train", "0" * 64), ("fullbody_test", "1" * 64)))
    publish_p6(
        _inputs(root, frame, _weights(tmp_path), "orthogonal-fixture"),
        {"full": (FULL, embeddings), "fullbody": (fullbody, cropped)},
        attempt="r2",
    )
    store = RunStore(root)
    cropped_run = store.record("P6B-r2")
    assert cropped_run.params["variant"] == "E00"
    assert "全身 bbox" in str(cropped_run.hypothesis)
    assert (root / "outputs" / "selection-P6A-r2.json").is_file()
    exports = RunStore(root / "outputs" / "exports").runs_dir
    assert (exports / "F-P6B-r2" / "submission.csv").is_file()


def test_gate_runs_frozen_resnet18(tmp_path: Path) -> None:
    root = _stage(tmp_path)
    weights = _weights(tmp_path)
    state = torch.load(weights, weights_only=True)
    from embed import resnet18_encoder

    model = resnet18_encoder(state)
    images: list[str] = []
    species: list[str] = []
    individuals: list[str] = []
    batches: list[np.ndarray] = []
    for group in range(2):
        for offset in range(3):
            individual = group * 3 + offset
            for shot in range(2):
                pixels = np.zeros((32, 32, 3), dtype=np.uint8)
                pixels[..., group] = 40 + individual * 20
                pixels[..., 2] = shot * 80
                images.append(f"g{group}_{individual}_{shot}.jpg")
                species.append(f"sp{group}")
                individuals.append(f"id{individual:02d}")
                batches.append(preprocess(pixels))
    for index in range(2):
        pixels = np.full((32, 32, 3), 180 + index, dtype=np.uint8)
        images.append(f"test_{index}.jpg")
        species.append("sp0")
        individuals.append("id00")
        batches.append(preprocess(pixels))
    encoded = encode_batch(model, np.stack(batches))
    frame = Frame(tuple(images), tuple(species), tuple(individuals), (True,) * 12 + (False,) * 2)
    winner = publish_suite(_inputs(root, frame, weights, "untrained-resnet18"), encoded)
    assert winner in {"E00", "E01", "E02", "E03"}
    assert RunStore(root).record("E00R").metric == "map@5"


def test_cli_stops_without_official_csv(tmp_path: Path) -> None:
    try:
        experiment.main(tmp_path)
    except SystemExit as error:
        assert error.code != 0
    else:
        raise AssertionError("公式 CSV が無いのに終了しませんでした")


def test_p6_publishes_each_run_and_exports_it(tmp_path: Path) -> None:
    root = _stage(tmp_path)
    frame, embeddings = _orthogonal_frame()
    rng = np.random.default_rng(0)
    cropped = embeddings + 0.05 * rng.random(embeddings.shape)
    fullbody = View("fullbody", (("fullbody_train", "0" * 64), ("fullbody_test", "1" * 64)))
    publish_p6(
        _inputs(root, frame, _weights(tmp_path), "orthogonal-fixture"),
        {"full": (FULL, embeddings), "fullbody": (fullbody, cropped)},
    )
    store = RunStore(root)
    expected = {"P6A": ("P6A", "full"), "P6B": ("E00", "fullbody"), "P6AB": ("P6A", "fullbody")}
    for run_id, (variant, view) in expected.items():
        record = store.record(run_id)
        assert (record.params["variant"], record.params["view"]) == (variant, view)
        assert record.split_version == "individual-open-v1"
    # 切り出しの run は別のキャッシュと、bbox を含むデータハッシュを使う。
    assert store.record("P6B").data_hash != store.record("P6A").data_hash
    assert (root / "outputs" / "cache" / "embeddings-fullbody" / "CURRENT").is_file()
    exports = RunStore(root / "outputs" / "exports").runs_dir
    for run_id in expected:
        assert (exports / f"F-{run_id}" / "submission.csv").is_file()


def test_image_content_change_invalidates_cache(tmp_path: Path) -> None:
    """CSV・画像名・重みが同じでも、画像の中身を変えたらキャッシュを使い回さない。"""
    root = _stage(tmp_path)
    weights = _weights(tmp_path)
    paths = [tmp_path / "images" / f"img_{index}.png" for index in range(2)]
    paths[0].parent.mkdir()
    for index, path in enumerate(paths):
        Image.fromarray(np.full((32, 32, 3), 60 * (index + 1), dtype=np.uint8)).save(path)
    frame = Frame(("img_0.png", "img_1.png"), ("sp0", "sp0"), ("id0", "id1"), (True, True))

    def fetch() -> experiment.CacheUse:
        encoded = encode_paths(paths, weights, workers=1)
        inputs = Inputs(
            root, frame, weights, "fixture", image_manifest_sha(frame.image, encoded.contents)
        )
        return experiment._fetch_cache(inputs, FULL, embeddings=encoded.views[0], recorder=None)  # pyright: ignore[reportPrivateUsage]

    first = fetch()
    assert fetch().generation == first.generation
    Image.fromarray(np.full((32, 32, 3), 250, dtype=np.uint8)).save(paths[1])
    second = fetch()
    assert second.generation != first.generation
    assert not np.allclose(second.matrix[1], first.matrix[1])


def test_export_rejects_corrupted_cache(tmp_path: Path) -> None:
    """照合に通らないキャッシュからは提出を作らない。"""
    root = _stage(tmp_path)
    frame, embeddings = _orthogonal_frame()
    inputs = _inputs(root, frame, _weights(tmp_path), "orthogonal-fixture")
    winner = publish_suite(inputs, embeddings)
    cache = experiment._fetch_cache(inputs, FULL, embeddings=None, recorder=None)  # pyright: ignore[reportPrivateUsage]
    corrupted = cache.matrix.copy()
    corrupted[0] = corrupted[1]
    np.save(cache.files / "embeddings.npy", corrupted)
    exports = RunStore(root / "outputs" / "exports")
    plan = experiment.load_plan(root)
    with pytest.raises(ValueError, match="派生資産ハッシュが不一致"):
        experiment.export(
            RunStore(root),
            inputs,
            plan,
            root / "outputs" / "selection.json",
            export_id="F01",
            variant=winner,
            view=FULL,
        )
    assert not (exports.runs_dir / "F01" / "submission.csv").exists()


IMAGES = ("a.jpg", "b.jpg")
VOCABULARY = frozenset({"id00", "id01", "new_individual"})


def _submission(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "submission.csv"
    path.write_text("".join(f"{row}{chr(10)}" for row in ["image,predictions", *rows]), "utf-8")
    return path


@pytest.mark.parametrize(
    "rows",
    [
        [],  # ヘッダのみ
        ["a.jpg,id00"],  # 1 件欠落
        ["a.jpg,id00", "z.jpg,id00"],  # 存在しない画像
        ["b.jpg,id00", "a.jpg,id00"],  # 順序違い
        ["a.jpg,id00", "b.jpg,id99"],  # 存在しない個体
        ["a.jpg,id00", "b.jpg,"],  # 空の予測
        ["a.jpg,id00", "b.jpg"],  # カンマなし
        ["a.jpg,id00", "b.jpg,id00 id00"],  # 重複
        ["a.jpg,id00", "b.jpg,id00  id01"],  # 空のラベル
        ["a.jpg,id00", "b.jpg,id00,x"],  # 余分な列
        ["a.jpg,id00", "b.jpg,id00", "b.jpg,id01"],  # 余分な行
    ],
)
def test_submission_check_rejects_malformed_rows(tmp_path: Path, rows: list[str]) -> None:
    with pytest.raises(ValueError):
        check_submission_file(_submission(tmp_path, rows), IMAGES, VOCABULARY)


def test_submission_check_accepts_valid_rows(tmp_path: Path) -> None:
    path = _submission(tmp_path, ["a.jpg,id00 new_individual", "b.jpg,new_individual"])
    check_submission_file(path, IMAGES, VOCABULARY)
