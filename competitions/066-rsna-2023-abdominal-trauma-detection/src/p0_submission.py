"""P0 のダミー提出の結果を記録し、隠しテストの `any_injury` 陽性率を逆算する。

提出したのは公式 `sample_submission.csv` そのまま（2 値群 0.5 / 3 値群 1/3 の一様予測）なので、
5 群の loss はテストの構成に依らず `ln 2`（bowel, extravasation）と `ln 3`（固形臓器 3 群）に決まる。
したがって、公表されたスコアから `any_injury` の loss が一意に出せる。

    score = (2·ln2 + 3·ln3 + any_loss) / 6
    any_loss = 6·score − (2·ln2 + 3·ln3)

さらに、一様予測では各群の `1 − p(healthy)` が 0.5 / 0.5 / 2/3 / 2/3 / 2/3 なので、
`any_injury` の予測は必ず 2/3 になる。陽性率を r とすると加重 log loss は

    any_loss(r) = (6r·(−ln(2/3)) + (1−r)·(−ln(1/3))) / (6r + (1−r))

で、r について単調なので逆に解ける。これで隠しテストの損傷患者の割合が分かる。

**これは metric の定義からの導出であって、観測値ではない。** 前提は「提出が公式 sample そのまま」
であることだけで、それは提出 Notebook のログ（`rows 3` と passthrough）で確かめている。

実行（リポジトリの根で）:
`uv run python competitions/066-.../src/p0_submission.py --create`
"""

import argparse
import ast
import json
import math
from pathlib import Path
from typing import Any

from data import ANALYSIS_DIR, COMPETITION_DIR, COMPETITION_SLUG
from targets import ANY_INJURY_WEIGHTS

from kumite.provenance import file_sha256

RECORD_PATH = ANALYSIS_DIR / "p0-submission.json"
NOTEBOOK_DIR = COMPETITION_DIR / "notebooks" / "p0"

KERNEL = "shion5/kumite-rsna-abdomen-066-p0"
KERNEL_VERSION = 4
SUBMISSION_REF = 60375259
PUBLIC_SCORE = 0.87399
PRIVATE_SCORE = 0.87681
SUBMITTED_AT = "2026-12-24"

# 一様予測における各群の loss（群内で正規化されるのでテストの構成に依らない）。
UNIFORM_GROUP_LOSSES = {
    "bowel": math.log(2.0),
    "extravasation": math.log(2.0),
    "kidney": math.log(3.0),
    "liver": math.log(3.0),
    "spleen": math.log(3.0),
}
# 一様予測では max(1 − p(healthy)) = max(0.5, 0.5, 2/3, 2/3, 2/3) = 2/3。
UNIFORM_ANY_PREDICTION = 2.0 / 3.0


def any_injury_loss(score: float) -> float:
    """6 項目の平均から `any_injury` の loss を取り出す。"""
    return 6.0 * score - sum(UNIFORM_GROUP_LOSSES.values())


def any_injury_loss_at_rate(rate: float) -> float:
    """陽性率 `rate` のときの `any_injury` 加重 log loss。"""
    positive = ANY_INJURY_WEIGHTS[1] * rate * -math.log(UNIFORM_ANY_PREDICTION)
    negative = ANY_INJURY_WEIGHTS[0] * (1.0 - rate) * -math.log(1.0 - UNIFORM_ANY_PREDICTION)
    total_weight = ANY_INJURY_WEIGHTS[1] * rate + ANY_INJURY_WEIGHTS[0] * (1.0 - rate)
    return (positive + negative) / total_weight


def any_injury_rate(loss: float) -> float:
    """`any_injury` の loss から陽性率を逆算する（二分法。loss は rate に対し単調減少）。"""
    low, high = 0.0, 1.0
    if not any_injury_loss_at_rate(high) <= loss <= any_injury_loss_at_rate(low):
        raise ValueError(
            f"loss {loss} が取りうる範囲 "
            f"[{any_injury_loss_at_rate(1.0):.5f}, {any_injury_loss_at_rate(0.0):.5f}] の外です"
        )
    for _ in range(200):
        mid = (low + high) / 2.0
        if any_injury_loss_at_rate(mid) > loss:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def build_record(train_any_injury_rate: float) -> dict[str, Any]:
    public_loss = any_injury_loss(PUBLIC_SCORE)
    private_loss = any_injury_loss(PRIVATE_SCORE)
    return {
        "competition": COMPETITION_SLUG,
        "kernel": KERNEL,
        "kernel_version": KERNEL_VERSION,
        "submission_ref": SUBMISSION_REF,
        "submitted_at": SUBMITTED_AT,
        "submission": "公式 sample_submission.csv をそのまま（2 値群 0.5 / 3 値群 1/3）",
        "late_submission_available": True,
        "scores": {"public": PUBLIC_SCORE, "private": PRIVATE_SCORE},
        "uniform_group_losses": UNIFORM_GROUP_LOSSES,
        "theoretical_score_range": {
            "min": (sum(UNIFORM_GROUP_LOSSES.values()) + any_injury_loss_at_rate(1.0)) / 6.0,
            "max": (sum(UNIFORM_GROUP_LOSSES.values()) + any_injury_loss_at_rate(0.0)) / 6.0,
        },
        "derived_any_injury": {
            "usage": "diagnostic_only",
            "note": (
                "metric の定義からの導出であり観測値ではない。"
                "前提は提出が公式 sample そのままであること。"
                "隠しテストの正解ラベルを使った採点結果から復元した値なので、"
                "モデルの較正に使わない（診断専用。P7 の CV と Late の差の分析にだけ使う）。"
            ),
            "uniform_prediction": UNIFORM_ANY_PREDICTION,
            "public_loss": public_loss,
            "private_loss": private_loss,
            "public_rate": any_injury_rate(public_loss),
            "private_rate": any_injury_rate(private_loss),
            "train_rate": train_any_injury_rate,
        },
        "notebook": notebook_fingerprint(),
    }


def notebook_fingerprint() -> dict[str, Any]:
    """提出した Notebook の素性を残す。

    逆算は「提出が一様予測そのもの」という前提に立つので、提出コードが
    公式 sample をそのまま書き出すものだったことを記録に残して照合できるようにする。
    """
    notebook = NOTEBOOK_DIR / "submit.ipynb"
    metadata = NOTEBOOK_DIR / "kernel-metadata.json"
    if not notebook.is_file() or not metadata.is_file():
        raise FileNotFoundError(f"提出 Notebook がありません: {NOTEBOOK_DIR}")
    meta: dict[str, Any] = json.loads(metadata.read_text(encoding="utf-8"))
    cells: dict[str, Any] = json.loads(notebook.read_text(encoding="utf-8"))
    code = "".join(
        "".join(cell.get("source", []))
        for cell in cells.get("cells", [])
        if cell.get("cell_type") == "code"
    )
    return {
        "kernel_id": meta["id"],
        "enable_gpu": meta["enable_gpu"],
        "enable_internet": meta["enable_internet"],
        "competition_sources": meta["competition_sources"],
        "notebook_sha256": file_sha256(notebook),
        "generator_sha256": file_sha256(Path(__file__).resolve().parent / "dummy.py"),
        "writes_sample_submission_unchanged": writes_sample_unchanged(code),
    }


def writes_sample_unchanged(code: str) -> bool:
    """提出コードが、読み込んだ CSV を一切変えずに書き出しているかを構文から判定する。

    逆算は「提出が公式 sample そのもの（= 一様予測）」という前提に立つので、ここを確かめる。
    文字列の一致では確かめられない（Notebook 生成時にクォートが正規化される）ので構文木を見る。

    条件: `to_csv` に渡される変数が `read_csv` の結果そのもので、その変数へ
    再代入も要素代入もされていないこと。
    """
    tree = ast.parse(code)

    written: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "to_csv"
            and isinstance(node.func.value, ast.Name)
            and any(
                isinstance(arg, ast.Constant) and "submission.csv" in str(arg.value)
                for arg in node.args
            )
        ):
            written.add(node.func.value.id)
    if len(written) != 1:
        return False
    name = written.pop()

    from_read_csv = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == name:
                call = node.value
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "read_csv"
                ):
                    from_read_csv += 1
                else:
                    return False  # read_csv 以外からの代入がある
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and target.value.id == name
            ):
                return False  # 列や行を書き換えている
    return from_read_csv == 1


def verify_record(record: dict[str, Any], record_path: Path = RECORD_PATH) -> dict[str, Any]:
    """記録全体が、いま再構築した内容と完全に一致することを確かめる。

    スコアだけを見ていると、提出 ref・Notebook の版・理論範囲・逆算した陽性率が
    書き換えられても通ってしまう。`build_record` は全項目を再構築できるので全部を照合する。
    """
    if not record_path.is_file():
        raise FileNotFoundError(f"提出の記録がありません: {record_path}")
    existing: dict[str, Any] = json.loads(record_path.read_text(encoding="utf-8"))
    if existing != record:
        differing = sorted(
            key for key in set(existing) | set(record) if existing.get(key) != record.get(key)
        )
        raise ValueError(f"提出の記録が再構築した内容と一致しません: {differing}")
    return existing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true", help="記録が無いときに新規作成する")
    args = parser.parse_args()

    eda = json.loads((ANALYSIS_DIR / "p1-eda.json").read_text(encoding="utf-8"))
    record = build_record(eda["labels"]["any_injury"]["rate"])

    if RECORD_PATH.is_file():
        verify_record(record)
        print(f"提出の記録と一致しました: {RECORD_PATH}")
        return
    if not args.create:
        raise SystemExit(f"記録がありません: {RECORD_PATH}（作成するなら --create）")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    RECORD_PATH.write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    print(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
