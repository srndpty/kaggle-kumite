"""公式テストの本文から Kaggle 上で提出確率を生成する。"""

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


def unique_file(name: str) -> Path:
    candidates = list(Path("/kaggle/input").rglob(name))
    if len(candidates) != 1:
        raise ValueError(f"Expected one input {name}, found {len(candidates)}")
    return candidates[0]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def embed(texts: list[str], directory: Path) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModel.from_pretrained(directory, local_files_only=True).eval().to(device)
    result = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Inference device={device}; bf16={bf16}", flush=True)
    with torch.inference_mode():
        for start in range(0, len(order), 128):
            rows = order[start : start + 128]
            tokens = tokenizer(
                [texts[i] for i in rows],
                return_tensors="pt",
                truncation=True,
                max_length=128,
                padding=True,
                pad_to_multiple_of=8,
            ).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                values = model(**tokens).last_hidden_state.float()
            mask = tokens["attention_mask"].unsqueeze(-1)
            result[rows] = ((values * mask).sum(dim=1) / mask.sum(dim=1)).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Non-finite embeddings")
    return result


def main() -> None:
    package = unique_file("jigsaw043-package.json")
    manifest = json.loads(package.read_bytes())
    directory = package.parent
    for name, sha in manifest["files"].items():
        if digest(directory / name) != sha:
            raise ValueError(f"Published model file changed: {name}")
    model = joblib.load(directory / "model.joblib")
    if list(model["components"]) != manifest["components"]:
        raise ValueError("Published model recipe differs")
    sample = pd.read_csv(unique_file("sample_submission.csv"), dtype={"id": str})
    test = pd.read_csv(unique_file("test.csv"), dtype={"id": str})
    if (
        list(sample.columns) != ["id", "toxic"]
        or not sample["id"].is_unique
        or not test["id"].is_unique
        or set(sample["id"]) != set(test["id"])
    ):
        raise ValueError("Invalid official test IDs")
    ordered = test.set_index("id").loc[sample["id"]]
    texts = ordered["content"].fillna("").map(normalized).tolist()
    encoded = embed(texts, directory) if any(v != "E01" for v in model["components"]) else None
    scores = [
        estimator.predict_proba(texts if variant == "E01" else encoded)[:, 1]
        for variant, estimator in zip(model["components"], model["models"], strict=True)
    ]
    probability = scores[0] if len(scores) == 1 else 0.8 * scores[0] + 0.2 * scores[1]
    if (
        probability.shape != (len(sample),)
        or not np.isfinite(probability).all()
        or not ((probability >= 0) & (probability <= 1)).all()
    ):
        raise ValueError("Invalid submission probabilities")
    sample.assign(toxic=probability).to_csv("submission.csv", index=False)


if __name__ == "__main__":
    main()
