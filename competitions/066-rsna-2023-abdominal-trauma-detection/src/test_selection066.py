"""最終採用の判定が、事前に決めた規則どおりに動くことを確かめる。

P6（上位解法の再現）の勝者は、P4（自力の仮説）の勝者を許容差を超えて下回ったときだけ採る。
境界ちょうどでは採らない（「超えて」なので）。
"""

import pytest
from final_selection import Stage, decide_final, stage_plan
from inputs import DEFAULT_TIE_TOLERANCE

from kumite.quality_gates import Selection

SPLIT_HASH = "e" * 64


def _selection(winner: str, scores: dict[str, float], *, stage: Stage = "p4") -> Selection:
    return Selection(
        plan=stage_plan(stage, SPLIT_HASH),
        winner=winner,
        scores=scores,
        evidence=dict.fromkeys(scores, "f" * 64),
    )


def _decide(p4_best: float, p6_best: float, tolerance: float = DEFAULT_TIE_TOLERANCE) -> Stage:
    decision = decide_final(
        _selection("E01", {"E00": 0.627, "E01": p4_best}),
        "a" * 64,
        _selection("E05", {"E05": p6_best}, stage="p6"),
        "b" * 64,
        p4_plan_hash="c" * 64,
        p6_plan_hash="d" * 64,
        required_improvement=tolerance,
    )
    return decision.adopted_stage


def test_p6_adopted_only_when_improvement_exceeds_tolerance() -> None:
    assert _decide(0.500, 0.400) == "p6"  # 0.1 の改善
    assert _decide(0.500, 0.4979) == "p6"  # 0.0021 > 0.002
    assert _decide(0.500, 0.499) == "p4"  # 0.001 の改善では足りない
    assert _decide(0.500, 0.510) == "p4"  # 悪化


def test_improvement_exactly_at_the_tolerance_is_not_adopted() -> None:
    """境界ちょうど（「超えて」いない）は採らない。

    既定の 0.002 では `0.500 - 0.498` が 0.0020000000000000018 になり、
    **浮動小数点の誤差で境界の向きが変わる**。判定の規則そのものを確かめたいので、
    ここでは 2 の冪で正確に表せる値を使う。実運用の 0.002 付近の差は、
    この誤差より小さい差を有意と見なせないという意味でもある。
    """
    assert 0.5 - 0.498 > 0.002  # 誤差で境界を越えることの明示
    assert _decide(0.5, 0.25, tolerance=0.25) == "p4"  # 0.25 ちょうど
    assert _decide(0.5, 0.2499, tolerance=0.25) == "p6"  # わずかに超える


def test_default_keeps_the_self_derived_winner_on_a_tie() -> None:
    """同点なら自力の仮説（P4）を残す。上位解法の再現は「同点以上」では採らない。"""
    assert _decide(0.500, 0.500) == "p4"


def test_decide_final_records_both_plan_hashes_and_receipts() -> None:
    decision = decide_final(
        _selection("E01", {"E00": 0.627, "E01": 0.5}),
        "a" * 64,
        _selection("E05", {"E05": 0.4}, stage="p6"),
        "b" * 64,
        p4_plan_hash="c" * 64,
        p6_plan_hash="d" * 64,
    )
    doc = decision.to_dict()
    assert doc["p4_receipt_sha256"] == "a" * 64
    assert doc["p6_receipt_sha256"] == "b" * 64
    assert doc["p4_plan_hash"] == "c" * 64
    assert doc["p6_plan_hash"] == "d" * 64
    assert doc["final_winner"] == "E05"
    assert doc["adopted_stage"] == "p6"
    assert doc["greater_is_better"] is False
    assert doc["observed_improvement"] == pytest.approx(0.1)


def test_decide_final_rejects_negative_tolerance() -> None:
    with pytest.raises(ValueError, match="required_improvement は非負"):
        decide_final(
            _selection("E01", {"E01": 0.5}),
            "a" * 64,
            _selection("E05", {"E05": 0.4}, stage="p6"),
            "b" * 64,
            p4_plan_hash="c" * 64,
            p6_plan_hash="d" * 64,
            required_improvement=-0.1,
        )


def test_adopted_selection_points_at_the_chosen_stage() -> None:
    p4 = _selection("E01", {"E01": 0.5})
    p6 = _selection("E05", {"E05": 0.4}, stage="p6")
    decision = decide_final(
        p4, "a" * 64, p6, "b" * 64, p4_plan_hash="c" * 64, p6_plan_hash="d" * 64
    )
    assert decision.adopted_selection is p6
    kept = decide_final(
        p4,
        "a" * 64,
        _selection("E05", {"E05": 0.4999}, stage="p6"),
        "b" * 64,
        p4_plan_hash="c" * 64,
        p6_plan_hash="d" * 64,
    )
    assert kept.adopted_selection is p4
