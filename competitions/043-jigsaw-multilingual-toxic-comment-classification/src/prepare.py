"""公式テキストから、重複監査・学習サンプル・3分割を作る。"""

import argparse
import hashlib
import json
import re
import tempfile
import unicodedata
from difflib import SequenceMatcher
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from kumite.provenance import file_sha256

SEED = 42
SPLIT_VERSION = "lang-text-group-v1"
SOURCES = {
    "wiki": "jigsaw-toxic-comment-train.csv",
    "civil": "jigsaw-unintended-bias-train.csv",
    "dev": "validation.csv",
    "test": "test.csv",
    "sample": "sample_submission.csv",
}
SAMPLE = 100_000


def canonical(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def fingerprint(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def normalized_keys(texts: list[str]) -> list[str]:
    return [canonical(text).casefold() for text in texts]


def text_groups(keys: list[str]) -> np.ndarray:
    """完全一致と、正逆の辞書順で近接する類似テキストを連結する。"""
    parent = list(range(len(keys)))

    def root(i: int) -> int:
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i: int, j: int) -> None:
        left, right = sorted((root(i), root(j)))
        parent[right] = left

    first: dict[str, int] = {}
    for i, key in enumerate(keys):
        join(first.setdefault(key, i), i)
    unique = [i for key, i in first.items() if len(key) >= 40]
    for reverse in (False, True):
        ordered = sorted(unique, key=lambda i: keys[i][::-1] if reverse else keys[i])
        for offset, i in enumerate(ordered):
            text = keys[i]
            anchor = text[-16:] if reverse else text[:16]
            for j in ordered[offset + 1 : offset + 5]:
                other = keys[j]
                if (other[-16:] if reverse else other[:16]) != anchor:
                    break
                if min(len(text), len(other)) < 0.90 * max(len(text), len(other)):
                    continue
                if SequenceMatcher(None, text, other).ratio() >= 0.95:
                    join(i, j)
    return np.asarray([root(i) for i in range(len(keys))], dtype=np.int64)


def split_development(dev: pd.DataFrame) -> np.ndarray:
    strata = dev["lang"].astype(str) + ":" + dev["toxic"].astype(str)
    folds = np.full(len(dev), -1, dtype=np.int64)
    expected = set(strata)
    if len(expected) != 2 * dev["lang"].nunique():
        raise ValueError("A development language lacks both classes")
    splitter = StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
    for fold, (_, valid) in enumerate(splitter.split(dev, strata, dev["group"])):
        if set(strata.iloc[valid]) != expected:
            raise ValueError(f"Fold {fold} lacks a language/class stratum")
        folds[valid] = fold
    if (folds < 0).any():
        raise ValueError("Missing fold assignment")
    return folds


def prepare(data: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    tables: dict[str, pd.DataFrame] = {}
    input_hashes: dict[str, str] = {}
    for source, name in SOURCES.items():
        payload = (data / name).read_bytes()
        input_hashes[name] = fingerprint(payload)
        frame = pd.read_csv(
            BytesIO(payload),
            dtype={"id": str},
            usecols=lambda name: name in {"id", "comment_text", "content", "lang", "toxic"},
        )
        del payload
        if frame["id"].isna().any() or not frame["id"].is_unique:
            raise ValueError(f"Invalid IDs: {source}")
        if source == "sample":
            tables[source] = frame
            continue
        frame = frame.rename(columns={"comment_text": "text", "content": "text"})
        frame["text"] = frame["text"].fillna("").map(canonical)
        frame["key"] = frame["text"].str.casefold()
        if source != "test":
            if not frame["toxic"].between(0, 1).all():
                raise ValueError(f"Invalid labels: {source}")
            frame["toxic"] = (frame["toxic"] >= 0.5).astype(int)
        tables[source] = frame
    if set(tables["sample"]["id"]) != set(tables["test"]["id"]):
        raise ValueError("Test and submission IDs differ")

    audit: dict[str, object] = {
        "inputs": input_hashes,
        "split_version": SPLIT_VERSION,
        "seed": SEED,
    }
    target_keys = set(tables["test"]["key"]) | set(tables["dev"]["key"])
    for name in ("wiki", "civil"):
        df = tables[name]
        keep = df["text"].ne("") & ~df["key"].isin(target_keys)
        audit[f"{name}_exact_or_empty_excluded"] = int((~keep).sum())
        audit[f"{name}_exact_conflicting_groups"] = int(
            df.groupby("key")["toxic"].nunique().gt(1).sum()
        )
        frame = df.loc[keep].drop_duplicates("key")
        if name == "civil":
            # 近似監査の対象は E02 用の無作為な候補プールに限定する。
            frame = pd.concat(
                [
                    group.sample(n=min(len(group), 100_000), random_state=SEED)
                    for _, group in frame.groupby("toxic")
                ]
            )
        tables[name] = frame.reset_index(drop=True)

    names = ("wiki", "civil", "dev", "test")
    combined = pd.concat([tables[name].assign(source=name) for name in names], ignore_index=True)
    combined["group"] = text_groups(combined["key"].tolist())
    groups = {name: set(combined.loc[combined["source"].eq(name), "group"]) for name in names}
    eligible = combined.loc[
        combined["source"].eq("test")
        | (
            combined["text"].ne("")
            & ~combined["group"].isin(groups["test"])
            & (combined["source"].eq("dev") | ~combined["group"].isin(groups["dev"]))
        )
    ]
    development = combined.loc[combined["source"].eq("dev")].copy()
    development["reason"] = np.select(
        [
            development["text"].eq(""),
            development["key"].isin(tables["test"]["key"]),
            development["group"].isin(groups["test"]),
        ],
        ["empty", "exact_test", "near_test"],
        default="kept",
    )
    audit["development_by_reason"] = (
        development.groupby(["lang", "toxic", "reason"])
        .size()
        .reset_index(name="n")
        .to_dict("records")
    )
    audited = combined.loc[~combined["source"].eq("test")]
    audit["conflicting_group_labels_by_source"] = {
        name: int(
            audited.loc[audited["source"].eq(name)].groupby("group")["toxic"].nunique().gt(1).sum()
        )
        for name in ("wiki", "civil", "dev")
    }
    for name in names:
        audit[f"{name}_overlap_or_empty_excluded"] = int(
            combined["source"].eq(name).sum() - eligible["source"].eq(name).sum()
        )
    wiki = eligible.loc[eligible["source"].eq("wiki")].drop_duplicates("group")
    civil = eligible.loc[
        eligible["source"].eq("civil") & ~eligible["group"].isin(set(wiki["group"]))
    ].drop_duplicates("group")
    wiki_sample, mix_wiki, mix_civil = [], [], []
    positive = round(float(wiki["toxic"].mean()) * SAMPLE)
    for label, n in ((0, SAMPLE - positive), (1, positive)):
        base = wiki.loc[wiki["toxic"].eq(label)].sample(n=n, random_state=SEED)
        n_civil = n // 2 if label == 0 else (n + 1) // 2
        if SAMPLE % 2 == 0 and label == 1:
            n_civil = SAMPLE // 2 - (SAMPLE - positive) // 2
        wiki_sample.append(base)
        mix_wiki.append(base.iloc[: n - n_civil])
        mix_civil.append(civil.loc[civil["toxic"].eq(label)].sample(n=n_civil, random_state=SEED))

    base = pd.concat(wiki_sample)
    mixed = pd.concat([*mix_wiki, *mix_civil])
    train = pd.concat([base, *mix_civil]).assign(
        base=lambda df: df.index.isin(base.index),
        mixed=lambda df: df.index.isin(mixed.index),
    )
    dev = eligible.loc[eligible["source"].eq("dev")].copy()
    dev["fold"] = split_development(dev)
    test = (
        eligible.loc[eligible["source"].eq("test")]
        .set_index("id")
        .loc[tables["sample"]["id"]]
        .reset_index()
    )
    audit["fold_counts"] = (
        dev.groupby(["fold", "lang", "toxic"]).size().reset_index(name="n").to_dict("records")
    )
    audit["source_fingerprints"] = {Path(__file__).name: file_sha256(Path(__file__))}
    audit["near_rule"] = (
        "length >= 40; four forward neighbors in forward/reverse lexical order; shared 16-char anchor; similarity >= .95"
    )
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        ready = Path(folder) / "prepared"
        ready.mkdir()
        for name, frame in (("train", train), ("dev", dev), ("test", test)):
            frame.drop(columns="key").to_csv(ready / f"{name}.csv", index=False)
        audit["artifacts"] = {
            name: file_sha256(ready / f"{name}.csv") for name in ("train", "dev", "test")
        }
        (ready / "manifest.json").write_text(
            json.dumps(audit, sort_keys=True) + "\n", encoding="utf-8"
        )
        ready.rename(destination)
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.data, args.destination)
