"""来歴を照合した凍結 XLM-R 埋め込みを作成する。"""

import argparse
import hashlib
import json
import tempfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import tokenizers
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

from kumite.provenance import checked_bytes, file_sha256

ENCODER_FILES = (
    "config.json",
    "model.safetensors",
    "revision.txt",
    "sentencepiece.bpe.model",
    "tokenizer.json",
    "tokenizer_config.json",
)
MAX_LENGTH = 128
BATCH_SIZE = 128
TABLES = ("train", "dev", "test")


REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"


def generation_contract() -> dict[str, object]:
    return {
        "source_sha256": file_sha256(Path(__file__)),
        "revision": REVISION,
        "pooling": "attention-masked mean with float32 reduction",
        "tokenization": {
            "max_length": MAX_LENGTH,
            "padding": "longest multiple of 8",
            "truncation": True,
            "batch_size": BATCH_SIZE,
            "order": "joint length sort",
        },
        "device": "cuda-bfloat16" if torch.cuda.is_available() else "cpu-float32",
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
    }


def read_prepared(path: Path) -> tuple[bytes, dict[str, pd.DataFrame]]:
    manifest = (path / "manifest.json").read_bytes()
    metadata = json.loads(manifest)
    tables = {
        name: pd.read_csv(
            BytesIO(checked_bytes(path / f"{name}.csv", metadata["artifacts"][name])),
            dtype={"id": str},
            keep_default_na=False,
        )
        for name in TABLES
    }
    return manifest, tables


def encode(texts: list[str], encoder: Path) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True)
    model = AutoModel.from_pretrained(encoder, local_files_only=True).to(device).eval()
    result = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    # 長さ順でまとめ、短文・長文を同じ padding に入れない。
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    truncated = np.zeros(len(texts), dtype=np.bool_)
    with torch.inference_mode():
        for start in range(0, len(order), BATCH_SIZE):
            rows = order[start : start + BATCH_SIZE]
            batch_text = [texts[i] for i in rows]
            untruncated = tokenizer(batch_text, verbose=False)["input_ids"]
            truncated[rows] = [len(ids) > MAX_LENGTH for ids in untruncated]
            inputs = tokenizer(
                batch_text,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_LENGTH,
                padding=True,
                pad_to_multiple_of=8,
            ).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                hidden = model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            if not torch.isfinite(pooled).all():
                raise ValueError("Non-finite embeddings")
            result[rows] = pooled.cpu().numpy()
            if start % (BATCH_SIZE * 100) == 0:
                print(f"encoded {min(start + BATCH_SIZE, len(order)):,}/{len(order):,}", flush=True)
    return result, truncated


def build_cache(prepared: Path, encoder: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    prepared_bytes, tables = read_prepared(prepared)
    digests = {name: file_sha256(encoder / name) for name in ENCODER_FILES}
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        temp = Path(folder)
        snapshot = temp / "encoder"
        snapshot.mkdir()
        for name, digest in digests.items():
            (snapshot / name).write_bytes(checked_bytes(encoder / name, digest))
        if (snapshot / "revision.txt").read_text(encoding="ascii").strip() != REVISION:
            raise ValueError("Encoder revision differs from preregistration")
        contract = generation_contract()
        ready = temp / "cache"
        ready.mkdir()
        # まとめて一度だけモデルをロードする。
        joined = [text for frame in tables.values() for text in frame["text"]]
        values, truncated = encode(joined, snapshot)
        start = 0
        truncation: dict[str, dict[str, int]] = {}
        for name, frame in tables.items():
            end = start + len(frame)
            np.save(ready / f"{name}.npy", values[start:end], allow_pickle=False)
            if "lang" in frame:
                counts = (
                    frame.assign(truncated=truncated[start:end]).groupby("lang")["truncated"].sum()
                )
                truncation[name] = {str(lang): int(count) for lang, count in counts.items()}
            start = end
        manifest = {
            "generation": contract,
            "arrays": {
                name: {"dtype": str(values.dtype), "shape": [len(frame), values.shape[1]]}
                for name, frame in tables.items()
            },
            "prepared": hashlib.sha256(prepared_bytes).hexdigest(),
            "encoder": digests,
            "revision": (snapshot / "revision.txt").read_text(encoding="ascii").strip(),
            "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE,
            "device": "cuda-bfloat16" if torch.cuda.is_available() else "cpu-float32",
            "torch": str(torch.__version__),
            "truncated_total": int(truncated.sum()),
            "truncated_by_language": truncation,
            "embeddings": {name: file_sha256(ready / f"{name}.npy") for name in TABLES},
        }
        (ready / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8"
        )
        if generation_contract() != contract:
            raise ValueError("Embedding generator changed during cache construction")
        ready.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build_cache(args.prepared, args.encoder, args.destination)
