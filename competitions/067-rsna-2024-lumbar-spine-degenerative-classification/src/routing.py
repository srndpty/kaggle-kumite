"""条件群ごとに入力へ使うシリーズの割り当て規則と、その検査。

割り当ては (study, 条件群, 役割) → series_id のタプル。役割は分類器の入力 `input` と、
座標の局所化に使う `locator`。規則（policy）から期待する割り当てを組み立て、実際に Dataset へ
渡した割り当てと完全一致することを要求する。

- 同じ種別が複数あるときの代表は、スライス枚数が最多のもの（同数なら series_id 最小）。
- 必要な種別が study に無いときは割り当てを作らず、その条件群は学習側 fold の部位別頻度で予測する。
  これは実データの欠損であり、規則上作るべき割り当ての欠落（実装の誤り）とは区別して数える。
"""

from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np
from labels import GROUP_MASKS

SAG_T2, SAG_T1, AXIAL = "Sagittal T2/STIR", "Sagittal T1", "Axial T2"
ROUTES = {"spinal": SAG_T2, "foraminal": SAG_T1, "subarticular": AXIAL}
GROUPS = tuple(ROUTES)

SeriesTable = Mapping[int, Mapping[str, list[int]]]
SliceCounts = Mapping[tuple[int, int], int]
Key = tuple[int, str, str]
Assignment = dict[Key, tuple[int, ...]]


def primary(series: SeriesTable, counts: SliceCounts, study: int, kind: str) -> int | None:
    ids = series[study].get(kind, [])
    if not ids:
        return None
    return min(ids, key=lambda sid: (-counts[(study, sid)], sid))


def _routed(
    series: SeriesTable, counts: SliceCounts, study: int, group: str
) -> dict[str, tuple[int, ...]] | None:
    """E00〜E02: 条件群に対応する種別の代表 1 本を入力にする。"""
    sid = primary(series, counts, study, ROUTES[group])
    return None if sid is None else {"input": (sid,)}


def _crop(
    series: SeriesTable, counts: SliceCounts, study: int, group: str
) -> dict[str, tuple[int, ...]] | None:
    """E03: Sagittal T2 の代表で椎間レベルを局所化し、対応する種別から切り出す（Axial は全シリーズ）。"""
    locator = primary(series, counts, study, SAG_T2)
    if locator is None:
        return None
    if group == "subarticular":
        axial = tuple(series[study].get(AXIAL, []))
        return None if not axial else {"locator": (locator,), "input": axial}
    sid = primary(series, counts, study, ROUTES[group])
    return None if sid is None else {"locator": (locator,), "input": (sid,)}


def _crop_all(
    series: SeriesTable, counts: SliceCounts, study: int, group: str
) -> dict[str, tuple[int, ...]] | None:
    """E04: E03 と同じ局所化で、3 種別すべての切り出しを入力にする。

    対応する種別か局所化用の Sagittal T2 が無いときは E03 と同じく頻度予測にする。
    対応しない種別が無いときは、その入力チャネルを 0 で埋める（割り当てには含めない）。
    """
    routed = _crop(series, counts, study, group)
    if routed is None:
        return None
    inputs: list[int] = []
    for kind in (SAG_T2, SAG_T1):
        sid = primary(series, counts, study, kind)
        if sid is not None:
            inputs.append(sid)
    inputs.extend(series[study].get(AXIAL, []))
    return {"locator": routed["locator"], "input": tuple(inputs)}


POLICIES: dict[
    str, Callable[[SeriesTable, SliceCounts, int, str], dict[str, tuple[int, ...]] | None]
] = {
    "routed": _routed,
    "crop": _crop,
    "crop_all": _crop_all,
}


def expected_assignment(
    policy: str, series: SeriesTable, counts: SliceCounts, studies: Iterable[int]
) -> tuple[Assignment, list[tuple[int, str]]]:
    """規則から期待する割り当てと、シリーズ欠損で頻度予測に回る (study, 条件群) を返す。"""
    rule = POLICIES[policy]
    expected: Assignment = {}
    fallback: list[tuple[int, str]] = []
    for study in studies:
        for group in GROUPS:
            roles = rule(series, counts, study, group)
            if roles is None:
                fallback.append((study, group))
                continue
            for role, ids in roles.items():
                expected[(study, group, role)] = ids
    return expected, fallback


def check_series_routing(
    policy: str,
    series: SeriesTable,
    counts: SliceCounts,
    studies: Iterable[int],
    actual: Mapping[Key, tuple[int, ...]],
) -> dict[str, object]:
    """実際に渡した割り当てが規則どおりで、欠落・余剰・種別違いがないことを確かめる。"""
    studies = tuple(studies)
    expected, fallback = expected_assignment(policy, series, counts, studies)
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing:
        raise ValueError(f"規則上必要な割り当てが欠けています（{len(missing)} 件）: {missing[:5]}")
    if extra:
        raise ValueError(f"規則にない割り当てがあります（{len(extra)} 件）: {extra[:5]}")
    for key, ids in actual.items():
        study = key[0]
        known = {sid: kind for kind, sids in series[study].items() for sid in sids}
        unknown = [sid for sid in ids if sid not in known]
        if unknown:
            raise ValueError(f"{key} に study に存在しないシリーズがあります: {unknown}")
        if ids != expected[key]:
            got = [known[sid] for sid in ids]
            raise ValueError(
                f"{key} の割り当てが規則と異なります: {ids} ({got}) / 期待 {expected[key]}"
            )
    return {
        "policy": policy,
        "studies": len(studies),
        "assigned": len(actual),
        "fallback": len(fallback),
        "fallback_by_group": {g: sum(1 for _, x in fallback if x == g) for g in GROUPS},
    }


def expected_writes(
    policy: str, series: SeriesTable, counts: SliceCounts, studies: Sequence[int]
) -> np.ndarray:
    """規則上モデルが予測を書くべき (study, 部位) の真偽 (studies, 25)。偽はシリーズ欠損による頻度予測。"""
    _, fallback = expected_assignment(policy, series, counts, studies)
    position = {study: i for i, study in enumerate(studies)}
    mask = np.ones((len(studies), len(next(iter(GROUP_MASKS.values())))), dtype=bool)
    for study, group in fallback:
        mask[position[study], GROUP_MASKS[group]] = False
    return mask


def check_coverage(expected: np.ndarray, writes: np.ndarray, times: int) -> dict[str, int]:
    """予測すべき部位にちょうど times 回、頻度予測の部位には 0 回書き込んだことを確かめる。

    確率の値（事前分布と同じか）では判定しない。書き込み回数だけを数える。
    """
    if expected.shape != writes.shape:
        raise ValueError(f"書き込み回数の形が違います: {writes.shape} / {expected.shape}")
    short = expected & (writes != times)
    extra = ~expected & (writes != 0)
    if short.any():
        rows, cols = np.nonzero(short)
        raise ValueError(
            f"予測の書き込みが {times} 回でない部位があります（{int(short.sum())} 件）: "
            f"{list(zip(rows.tolist()[:5], cols.tolist()[:5], strict=True))}"
        )
    if extra.any():
        raise ValueError(f"頻度予測のはずの部位に書き込みがあります（{int(extra.sum())} 件）")
    return {"predicted": int(expected.sum()), "fallback": int((~expected).sum()), "times": times}
