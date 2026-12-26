"""提出が本当に採点されたかの判定。"""

from typing import Any

import pytest

from kumite.submission_status import (
    Grading,
    SubmissionScores,
    SubmissionVerdict,
    find_verdict,
    format_verdicts,
    judge_submission,
    judge_submissions,
    normalize_status,
    parse_score,
)

# #066（rsna-2023-abdominal-trauma-detection）で実測した提出一覧を模した行。
# kaggle CLI の `--format json` は status を `SubmissionStatus.COMPLETE` の形で返す。
SCORED_ROW: dict[str, Any] = {
    "ref": 60375259,
    "fileName": "submission.csv",
    "date": "2026-12-24T05:01:11.007000",
    "description": "P0 dummy: official sample_submission passthrough",
    "status": "SubmissionStatus.COMPLETE",
    "publicScore": "0.87399",
    "privateScore": "0.87681",
}
COMPLETE_WITHOUT_SCORE_ROW: dict[str, Any] = {
    "ref": 60440990,
    "fileName": "submission.csv",
    "date": "2026-12-25T10:22:53.930000",
    "description": "E06 focal loss gamma=2, 5-fold ensemble (CV 0.501537)",
    "status": "SubmissionStatus.COMPLETE",
    "publicScore": "",
    "privateScore": "",
}
PENDING_ROW: dict[str, Any] = {
    "ref": 60473184,
    "fileName": "submission.csv",
    "date": "2026-12-26T01:55:14.977000",
    "description": "E06 5-fold ensemble, fail-closed export",
    "status": "SubmissionStatus.PENDING",
    "publicScore": "",
    "privateScore": "",
}
FAILED_ROW: dict[str, Any] = {
    "ref": 60400001,
    "fileName": "submission.csv",
    "date": "2026-12-24T22:10:00.000000",
    "description": "E05 broken export",
    "status": "SubmissionStatus.ERROR",
    "errorDescription": "Submission CSV is missing required columns",
    "publicScore": "",
    "privateScore": "",
}


def test_judges_four_outcomes() -> None:
    gradings = [
        v.grading
        for v in judge_submissions(
            [SCORED_ROW, COMPLETE_WITHOUT_SCORE_ROW, PENDING_ROW, FAILED_ROW]
        )
    ]
    assert gradings == [
        Grading.SCORED,
        Grading.COMPLETE_WITHOUT_SCORE,
        Grading.PENDING,
        Grading.FAILED,
    ]


def test_scored_submission_exposes_scores() -> None:
    verdict = judge_submission(SCORED_ROW)

    assert verdict.is_scored
    assert verdict.status == "COMPLETE"
    assert verdict.require_scores() == SubmissionScores(public=0.87399, private=0.87681)


def test_complete_without_score_is_not_treated_as_success() -> None:
    """#066 の提出 60440990。status は COMPLETE だが採点されていない。"""
    verdict = judge_submission(COMPLETE_WITHOUT_SCORE_ROW)

    assert verdict.grading is Grading.COMPLETE_WITHOUT_SCORE
    assert verdict.status == "COMPLETE"
    assert not verdict.is_scored
    assert verdict.scores is None
    with pytest.raises(ValueError, match="採点されていません"):
        verdict.require_scores()


def test_pending_and_failed_expose_no_scores() -> None:
    pending = judge_submission(PENDING_ROW)
    failed = judge_submission(FAILED_ROW)

    assert (pending.scores, failed.scores) == (None, None)
    assert not pending.is_scored
    assert not failed.is_scored
    assert failed.error_description == "Submission CSV is missing required columns"
    with pytest.raises(ValueError, match="採点されていません"):
        pending.require_scores()


def test_private_score_may_be_missing_while_public_exists() -> None:
    verdict = judge_submission({**SCORED_ROW, "privateScore": ""})

    assert verdict.grading is Grading.SCORED
    assert verdict.require_scores() == SubmissionScores(public=0.87399, private=None)


def test_accepts_python_api_status_names() -> None:
    assert normalize_status("COMPLETE") == "COMPLETE"
    assert normalize_status("SubmissionStatus.PENDING") == "PENDING"
    assert normalize_status("SUBMISSION_STATUS_ERROR") == "ERROR"
    with pytest.raises(ValueError, match="空です"):
        normalize_status("  ")


def test_parse_score_distinguishes_empty_from_zero() -> None:
    assert parse_score("") is None
    assert parse_score(None) is None
    assert parse_score("0.0") == 0.0
    assert parse_score(1.5) == 1.5


def test_unknown_status_is_an_error() -> None:
    with pytest.raises(ValueError, match="未知の採点状態"):
        judge_submission({**SCORED_ROW, "status": "SubmissionStatus.SOMETHING_NEW"})


def test_pending_with_a_score_is_an_error() -> None:
    with pytest.raises(ValueError, match="採点待ちなのに"):
        judge_submission({**PENDING_ROW, "publicScore": "0.5"})


def test_non_numeric_ref_is_an_error() -> None:
    with pytest.raises(ValueError, match="提出番号"):
        judge_submission({**SCORED_ROW, "ref": "latest"})


def test_verdict_cannot_hold_scores_without_being_scored() -> None:
    with pytest.raises(ValueError, match="矛盾"):
        SubmissionVerdict(
            ref=1,
            file_name="submission.csv",
            submitted_at="",
            description="",
            status="COMPLETE",
            grading=Grading.COMPLETE_WITHOUT_SCORE,
            scores=SubmissionScores(public=0.5, private=None),
            error_description="",
        )


def test_format_marks_complete_without_score() -> None:
    text = format_verdicts(judge_submissions([SCORED_ROW, COMPLETE_WITHOUT_SCORE_ROW, PENDING_ROW]))
    lines = text.splitlines()

    assert lines[0].startswith("   採点済み")
    assert lines[1].startswith("!! 完了なのにスコアなし")
    assert "60440990" in lines[1]
    assert "!! 完了なのにスコアが無い提出があります: 60440990" in text
    assert format_verdicts([]) == "提出がありません"


def test_find_verdict() -> None:
    verdicts = judge_submissions([SCORED_ROW, PENDING_ROW])

    assert find_verdict(verdicts, 60473184).grading is Grading.PENDING
    with pytest.raises(ValueError, match="提出一覧にありません"):
        find_verdict(verdicts, 1)
