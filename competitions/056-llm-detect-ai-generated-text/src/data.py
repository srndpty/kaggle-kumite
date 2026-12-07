"""公式の学習課題に限って、公開コーパスの行を組む。"""

import hashlib
import json
from pathlib import Path

import pandas as pd

CORPUS_NAME = "daigt-v2-official-prompts.csv"
# 学習に使う固定資産。採点時に差し替わる test_essays.csv は含めない。
TRAINING_FILES = ("train_essays.csv", "train_prompts.csv", f"external/{CORPUS_NAME}")
OFFICIAL_PROMPTS = {
    "Car-free cities": 0,
    "Does the electoral college work?": 1,
}


def text_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def table_sha256(frame: pd.DataFrame) -> str:
    """改行を LF に固定する。既定の os.linesep だと Windows と Linux でハッシュが変わる。"""
    payload = frame.loc[:, ["id", "prompt_id", "generated", "text"]].to_csv(
        index=False, lineterminator="\n"
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_training_files(data_dir: Path, manifest: Path) -> None:
    """学習に使う3ファイルの SHA-256 を data-manifest.json と照合する。"""
    expected = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    for name in TRAINING_FILES:
        with (data_dir / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected[name]["sha256"]:
                raise ValueError(f"{name} が data-manifest.json と一致しません")


def _read_columns(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} に列がありません: {', '.join(missing)}")
    return frame


def load_training_table(essays: Path, prompts: Path, corpus: Path) -> pd.DataFrame:
    """公式2課題の行だけを残す。同じ本文のラベルが食い違う行は捨て、一致する重複は1行にする。"""
    prompt_frame = _read_columns(prompts, ("prompt_id", "prompt_name"))
    observed = {
        str(name): int(prompt_id)
        for prompt_id, name in zip(
            prompt_frame["prompt_id"].tolist(), prompt_frame["prompt_name"].tolist(), strict=True
        )
    }
    if observed != OFFICIAL_PROMPTS:
        raise ValueError("公式の課題名または番号が想定と違います")

    official = _read_columns(essays, ("id", "prompt_id", "text", "generated"))
    if official["text"].isna().any() or (official["text"].str.len() == 0).any():
        raise ValueError("公式学習データに空の本文があります")
    official_ids = {text_id(text) for text in official["text"].astype(str)}

    raw = _read_columns(corpus, ("text", "label", "prompt_name"))
    kept = raw[raw["prompt_name"].isin(OFFICIAL_PROMPTS)].copy()
    if kept.empty:
        raise ValueError("公開コーパスに公式課題の行がありません")
    if kept["text"].isna().any():
        raise ValueError("公開コーパスに空の本文があります")
    kept["text"] = kept["text"].astype(str)
    kept = kept[kept["text"].str.len() > 0]
    labels = pd.to_numeric(kept["label"], errors="coerce")
    if labels.isna().any() or ~labels.isin([0, 1]).all():
        raise ValueError("公開コーパスのラベルは 0 と 1 だけが必要です")
    kept["generated"] = labels.astype(int)
    kept["prompt_id"] = kept["prompt_name"].map(OFFICIAL_PROMPTS).astype(int)
    kept["id"] = kept["text"].map(text_id)

    ambiguous = kept.groupby("id")["prompt_id"].nunique()
    if (ambiguous > 1).any():
        raise ValueError("同じ本文が複数の課題に割り当てられています")
    conflict = kept.groupby("id")["generated"].nunique()
    conflict_ids = set(conflict[conflict > 1].index)
    kept = kept[~kept["id"].isin(conflict_ids)]
    kept = kept.drop_duplicates("id").sort_values(["prompt_id", "id"]).reset_index(drop=True)
    if not official_ids <= set(kept["id"]):
        raise ValueError("公式学習データの本文が、組んだ表にすべて含まれていません")
    matched = official.assign(id=official["text"].astype(str).map(text_id)).merge(
        kept.loc[:, ["id", "prompt_id", "generated"]], on="id", suffixes=("_official", "_corpus")
    )
    for column in ("generated", "prompt_id"):
        if (matched[f"{column}_official"] != matched[f"{column}_corpus"]).any():
            raise ValueError(f"公式学習データとコーパスで {column} が食い違う本文があります")
    table = kept.loc[:, ["id", "prompt_id", "generated", "text"]].reset_index(drop=True)
    if table["id"].duplicated().any() or not set(table["prompt_id"]).issubset({0, 1}):
        raise ValueError("学習表の id または課題番号が不正です")
    return table
