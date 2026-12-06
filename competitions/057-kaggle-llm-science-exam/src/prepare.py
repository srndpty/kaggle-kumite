"""原本、グループ分割、検索インデックスを封印する。"""

import argparse
import json
import platform
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import sklearn
from acquire import BOOKS
from science import (
    MODEL_FILES,
    REVISION,
    build_index,
    matching_model_hashes,
    normalize,
    questions,
    tokenizer,
)
from sklearn.model_selection import StratifiedGroupKFold

from kumite.provenance import file_sha256

COMP = Path(__file__).resolve().parents[1]
OUTPUT = COMP / "outputs"
SPLIT = "science-group-v1"
SEED = 42
FILES = ("train.csv", "test.csv", "sample_submission.csv")


def groups(texts: list[str]) -> np.ndarray:
    normalized = [normalize(text) for text in texts]
    grams = [{s[i : i + 5] for i in range(len(s) - 4)} for s in normalized]
    parents = list(range(len(texts)))

    def root(i: int) -> int:
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, left in enumerate(grams):
        for j in range(i):
            right = grams[j]
            if normalized[i] == normalized[j] or (
                left and right and 100 * len(left & right) >= 85 * len(left | right)
            ):
                parents[root(i)] = root(j)
    return np.array([root(i) for i in range(len(texts))], dtype=np.int32)


def split(y: np.ndarray, group: np.ndarray, test_group: np.ndarray) -> np.ndarray:
    eligible = np.flatnonzero(~np.isin(group, test_group))
    roles = np.full(len(y), -2, dtype=np.int8)
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    dev, holdout = next(outer.split(eligible, y[eligible], group[eligible]))
    roles[eligible[holdout]] = -1
    dev = eligible[dev]
    inner = StratifiedGroupKFold(4, shuffle=True, random_state=SEED)
    for k, (_, val) in enumerate(inner.split(dev, y[dev], group[dev])):
        roles[dev[val]] = k
    if any(set(y[roles == r]) != set(range(5)) for r in range(-1, 4)):
        raise ValueError("Split lacks one or more answer choices")
    return roles


EXCLUDED_TAGS = frozenset({"exercise", "solution", "answer", "problem", "question", "example"})
EXCLUDED_KINDS = (
    "exercise",
    "assessment",
    "review-question",
    "answer-key",
    "visual-connection",
    "critical-thinking",
    "multiple-choice",
    "short-answer",
)


def local_name(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def excluded(element: ET.Element) -> bool:
    kind = f"{element.get('class', '')} {element.get('type', '')}".casefold()
    return local_name(element) in EXCLUDED_TAGS or any(key in kind for key in EXCLUDED_KINDS)


def paragraphs(element: ET.Element):
    if excluded(element):
        return
    if local_name(element) == "para":
        if any(excluded(node) for node in element.iter() if node is not element):
            return
        text = " ".join(" ".join(element.itertext()).split())
        if text:
            yield text
        return
    for node in element:
        yield from paragraphs(node)


def file_hashes(path: Path, names: tuple[str, ...]) -> dict[str, str]:
    return {name: file_sha256(path / name) for name in names}


def runtime_versions() -> dict[str, str]:
    import tokenizers
    import transformers

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "tokenizers": tokenizers.__version__,
        "transformers": transformers.__version__,
    }


def asset_record(raw: dict) -> dict:
    return {"revision": raw["revision"], "model": raw["model"], "corpus": raw["corpus"]}


def provenance(root: Path) -> dict:
    result = {}
    for book, (_, revision) in BOOKS.items():
        base = root / "corpus" / book
        path = base / "manifest.json"
        doc = json.loads(path.read_bytes())
        if (
            doc["revision"] != revision
            or not doc["license_urls"]
            or not all("creativecommons.org/licenses/" in url for url in doc["license_urls"])
        ):
            raise ValueError(f"Unexpected corpus revision or license: {book}")
        if any(file_sha256(base / name) != entry["sha256"] for name, entry in doc["files"].items()):
            raise ValueError(f"Original corpus fingerprint differs: {book}")
        result[book] = {"manifest_sha256": file_sha256(path), **doc}
    model = file_hashes(root / "model", MODEL_FILES)
    matching_model_hashes(model)
    return {
        "official": file_sha256(root / "kaggle-llm-science-exam.zip"),
        "corpus": result,
        "model": model,
        "revision": REVISION,
    }


def prepare(root: Path, output: Path) -> None:
    output = output.absolute()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    raw = provenance(root)
    archive = root / "kaggle-llm-science-exam.zip"
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, ZipFile(archive) as z:
        if (
            sorted(z.namelist()) != sorted(FILES)
            or sum(i.file_size for i in z.infolist()) > 1_000_000
        ):
            raise ValueError("Official ZIP inventory differs")
        stage = Path(tmp) / "prepared"
        stage.mkdir()
        for file in FILES:
            (stage / file).write_bytes(z.read(file))
        train = questions(stage / "train.csv", labelled=True)
        test = questions(stage / "test.csv", labelled=False)
        y = np.array([q.answer for q in train], dtype=np.int8)
        combined = groups([q.prompt for q in [*train, *test]])
        group, test_group = combined[: len(train)], combined[len(train) :]
        # 配布時の全件コピーは提出形式の見本。隠し採点データは Notebook 実行時に供給される。
        public_mirror = [(q.id, q.prompt, q.options) for q in train] == [
            (q.id, q.prompt, q.options) for q in test
        ]
        roles = split(y, group, np.empty(0, dtype=np.int32) if public_mirror else test_group)
        np.savez(stage / "split.npz", roles=roles, groups=group, test_groups=test_group, y=y)
        block = {normalize(q.prompt) for q in [*train, *test]}
        tok = tokenizer(root / "model")
        chunks = []
        dropped = 0
        for book, desc in raw["corpus"].items():
            for module in desc["modules"]:
                xml = ET.parse(root / "corpus" / book / module).getroot()
                for para, text in enumerate(paragraphs(xml)):
                    if normalize(text) in block:
                        dropped += 1
                        continue
                    ids = tok.encode(text, add_special_tokens=False, verbose=False)
                    for start in range(0, len(ids), 48):
                        tokens = ids[start : start + 64]
                        chunks.append(
                            {
                                "id": len(chunks),
                                "book": book,
                                "module": module,
                                "paragraph": para,
                                "offset": start,
                                "tokens": tokens,
                                "text": tok.decode(tokens, skip_special_tokens=True),
                            }
                        )
                        if start + 64 >= len(ids):
                            break
        index = build_index(chunks)
        (stage / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
        paths = (*FILES, "split.npz", "index.json")
        doc = {
            "split": SPLIT,
            "seed": SEED,
            "raw": raw,
            "files": file_hashes(stage, paths),
            "prepare_sha256": file_sha256(Path(__file__)),
            "science_sha256": file_sha256(Path(__file__).with_name("science.py")),
            "runtime": runtime_versions(),
            "counts": {str(r): int((roles == r).sum()) for r in range(-2, 4)},
            "chunks": len(chunks),
            "public_test_is_train_mirror": public_mirror,
            "exact_question_paragraphs_removed": dropped,
        }
        (stage / "manifest.json").write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
        stage.rename(output)
        print(doc["counts"], "chunks", len(chunks), "matched paragraphs", dropped, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", required=True, type=Path)
    cli.add_argument("--output", type=Path, default=OUTPUT / "prepared")
    args = cli.parse_args()
    prepare(args.raw, args.output)
