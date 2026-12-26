"""Kaggle の提出が「本当に採点されたか」の判定。

Kaggle API の `status` は実態を表さない。Code Competition では、Notebook が例外で落ちても
提出の状態が `COMPLETE` のまま publicScore が空で返ることがある（#066 の提出 60440990。
Web UI では `Notebook Threw Exception` と表示された）。状態名だけを見て成功扱いすると、
採点されていない提出を外部評価として記録してしまう。

そのため判定は状態名とスコアの有無の両方で行い、スコアは採点済みのときだけ取り出せる型に入れる。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any
from unicodedata import east_asian_width

# kaggle CLI の JSON 出力は `SubmissionStatus.COMPLETE`、Python API は `COMPLETE` を返す。
# gRPC 生成の列挙名（`SUBMISSION_STATUS_COMPLETE`）も同じ状態として扱う。
_STATUS_PREFIX = "SUBMISSION_STATUS_"

COMPLETE_STATUSES = frozenset({"COMPLETE"})
PENDING_STATUSES = frozenset({"PENDING"})
FAILED_STATUSES = frozenset({"ERROR", "FAILED", "CANCEL", "CANCELED", "CANCELLED"})


class Grading(Enum):
    """提出 1 件の採点成立の区別。"""

    SCORED = "scored"
    """採点された（状態が完了系で publicScore がある）。外部評価として使えるのはこれだけ。"""

    COMPLETE_WITHOUT_SCORE = "complete_without_score"
    """実行は終わったがスコアが無い（Code Competition では Notebook の例外が疑われる）。"""

    PENDING = "pending"
    """採点待ち。"""

    FAILED = "failed"
    """明示的な失敗（ERROR / CANCEL 系）。"""


LABELS = {
    Grading.SCORED: "採点済み",
    Grading.COMPLETE_WITHOUT_SCORE: "完了なのにスコアなし",
    Grading.PENDING: "採点待ち",
    Grading.FAILED: "失敗",
}

# 一覧での目印。採点が成立していない完了（Notebook の例外が疑われる）を最も目立たせる。
MARKS = {
    Grading.SCORED: "  ",
    Grading.PENDING: "  ",
    Grading.COMPLETE_WITHOUT_SCORE: "!!",
    Grading.FAILED: " !",
}


@dataclass(frozen=True)
class SubmissionScores:
    """採点された提出のスコア。private は最終評価の公開前は空のことがある。"""

    public: float
    private: float | None


@dataclass(frozen=True)
class SubmissionVerdict:
    """提出 1 件の判定。`scores` は `Grading.SCORED` のときだけ入る。"""

    ref: int
    file_name: str
    submitted_at: str
    description: str
    status: str
    grading: Grading
    scores: SubmissionScores | None
    error_description: str

    def __post_init__(self) -> None:
        scored = self.grading is Grading.SCORED
        if scored != (self.scores is not None):
            raise ValueError(
                f"提出 {self.ref}: 判定 {self.grading.value} とスコアの有無が矛盾します"
            )

    @property
    def is_scored(self) -> bool:
        return self.grading is Grading.SCORED

    def require_scores(self) -> SubmissionScores:
        """採点済みならスコアを返す。そうでなければ理由を付けて失敗する。"""
        if self.scores is None:
            raise ValueError(
                f"提出 {self.ref} は採点されていません（{LABELS[self.grading]}"
                f" / status={self.status}）: {self.description}"
            )
        return self.scores


def normalize_status(value: object) -> str:
    """API が返す状態名を `COMPLETE` のような素の名前にそろえる。"""
    text = str(value).strip()
    if not text:
        raise ValueError("採点状態が空です")
    text = text.rsplit(".", 1)[-1].upper()
    return text.removeprefix(_STATUS_PREFIX)


def parse_score(value: object) -> float | None:
    """スコアを読む。未採点は空文字・None で返るので、それを区別して None にする。"""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "none":
        return None
    return float(text)


def _ref(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise ValueError(f"提出番号が整数ではありません: {value!r}")
    text = str(value).strip()
    if not text.isdigit():
        raise ValueError(f"提出番号が整数ではありません: {value!r}")
    return int(text)


def judge_submission(row: Mapping[str, Any]) -> SubmissionVerdict:
    """提出一覧の 1 行を判定する。未知の状態名は成功扱いにせず失敗させる。"""
    ref = _ref(row["ref"])
    status = normalize_status(row["status"])
    public = parse_score(row.get("publicScore"))
    private = parse_score(row.get("privateScore"))

    if status in FAILED_STATUSES:
        grading, scores = Grading.FAILED, None
    elif status in PENDING_STATUSES:
        if public is not None:
            raise ValueError(f"提出 {ref}: 採点待ちなのに publicScore があります（{public}）")
        grading, scores = Grading.PENDING, None
    elif status in COMPLETE_STATUSES:
        if public is None:
            grading, scores = Grading.COMPLETE_WITHOUT_SCORE, None
        else:
            grading = Grading.SCORED
            scores = SubmissionScores(public=public, private=private)
    else:
        raise ValueError(f"提出 {ref}: 未知の採点状態です: {status}")

    return SubmissionVerdict(
        ref=ref,
        file_name=str(row.get("fileName", "")),
        submitted_at=str(row.get("date", "")),
        description=str(row.get("description", "")),
        status=status,
        grading=grading,
        scores=scores,
        error_description=str(row.get("errorDescription") or ""),
    )


def judge_submissions(rows: Iterable[Mapping[str, Any]]) -> list[SubmissionVerdict]:
    return [judge_submission(row) for row in rows]


def find_verdict(verdicts: Sequence[SubmissionVerdict], ref: int) -> SubmissionVerdict:
    for verdict in verdicts:
        if verdict.ref == ref:
            return verdict
    raise ValueError(f"提出 {ref} が提出一覧にありません")


def _score_text(verdict: SubmissionVerdict) -> str:
    if verdict.scores is None:
        return "public -        private -"
    private = "-" if verdict.scores.private is None else f"{verdict.scores.private:.5f}"
    return f"public {verdict.scores.public:<9.5f}private {private}"


def _pad(text: str, width: int) -> str:
    """全角を幅 2 で数えて左詰めする（日本語の見出しで桁がそろわないため）。"""
    used = sum(2 if east_asian_width(c) in "WF" else 1 for c in text)
    return text + " " * max(width - used, 0)


def format_verdicts(verdicts: Sequence[SubmissionVerdict]) -> str:
    """提出一覧を人間向けに整形する。採点が成立していない行は目印を付ける。"""
    if not verdicts:
        return "提出がありません"

    lines: list[str] = []
    for verdict in verdicts:
        lines.append(
            f"{MARKS[verdict.grading]} {_pad(LABELS[verdict.grading], 22)}{verdict.ref}  "
            f"{verdict.submitted_at:<28}{_score_text(verdict)}  "
            f"{verdict.file_name}  {verdict.description}"
        )
        if verdict.error_description:
            lines.append(f"      エラー: {verdict.error_description}")

    unscored = [v for v in verdicts if v.grading is Grading.COMPLETE_WITHOUT_SCORE]
    if unscored:
        refs = ", ".join(str(v.ref) for v in unscored)
        lines.append("")
        lines.append(
            f"!! 完了なのにスコアが無い提出があります: {refs}"
            "（Code Competition では Notebook の例外が疑われる。Web UI の Notebook の状態を確認すること。"
            "採点されていないので外部評価には使えない）"
        )
    return "\n".join(lines)
