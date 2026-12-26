"""#066 の run が共有する `SourceSpec` と選定計画。

Quality Gate v3 では `quality-gates.toml` を `SourceSpec.files` に含める必要がある
（学習前に宣言した特性・不変条件・適用除外が、公開時まで変わっていないことを縛るため）。
"""

from pathlib import Path
from typing import Any

from kumite.quality_gates import ExecutionContract, SelectionPlan, SourceSpec
from kumite.source_audit import kumite_source_files

REPO_ROOT = Path(__file__).resolve().parents[3]
COMPETITION_REL = "competitions/066-rsna-2023-abdominal-trauma-detection"

# どの run にも共通して効くファイル。レシピ固有のものは extra_files で足す。
COMMON_SOURCE_FILES: tuple[str, ...] = (
    f"{COMPETITION_REL}/quality-gates.toml",
    f"{COMPETITION_REL}/src/targets.py",
    f"{COMPETITION_REL}/src/metric.py",
    f"{COMPETITION_REL}/src/data.py",
    f"{COMPETITION_REL}/src/folds.py",
    f"{COMPETITION_REL}/src/split_report.py",
    f"{COMPETITION_REL}/src/sources.py",
    f"{COMPETITION_REL}/src/inputs.py",
)

IMPORT_ROOTS = ("src", f"{COMPETITION_REL}/src")

# P3〜P4 の比較候補。選定は pooled OOF で行う（6 項目は sample weight の分母が違うため
# fold スコアの単純平均は pooled と一致しない）。
# **上位解法を読む前に確定した自力の仮説だけ**を入れる。
P4_SELECTION_CANDIDATES: tuple[str, ...] = ("E00", "E01", "E02", "E03", "E04")

# P6 の再現アブレーション。上位解法（README の S1〜S3）を読んだ後に設計したので、
# P4 の候補と**混ぜない**。混ぜると「自力で得た結論」と「再現した結論」が区別できなくなる。
# 最終勝者は P4 の選定記録を基準に、P6 の増分を別途評価する。
P6_ABLATION_CANDIDATES: tuple[str, ...] = ("E05", "E06", "E07", "E08")

# 実質同点の許容差。RSNA Trauma Metric は 6 群平均の log loss なので、
# 3,147 患者・5 fold での seed 差の目安から 0.002 を比較実験の前に固定する。
# 同点なら「構成が単純な方」を採る（採用順は candidates の並び）。
DEFAULT_TIE_TOLERANCE = 0.002


def build_source_spec(
    *,
    extra_files: tuple[str, ...] = (),
    settings: dict[str, Any],
    execution: ExecutionContract | None = None,
) -> SourceSpec:
    """#066 用の `SourceSpec` を構築する。"""
    files = tuple(
        dict.fromkeys((*COMMON_SOURCE_FILES, *kumite_source_files(REPO_ROOT), *extra_files))
    )
    return SourceSpec(
        root=REPO_ROOT,
        files=files,
        settings=settings,
        import_roots=IMPORT_ROOTS,
        execution=execution,
    )


def build_selection_plan(configuration: dict[str, Any], *, stage: str = "p4") -> SelectionPlan:
    """事前固定の `SelectionPlan`（pooled OOF）。

    `stage` で P4（自力の仮説）と P6（上位解法の再現）の候補を分ける。
    両方ともこのファイルで**最初の画像実験より前に**確定している。
    """
    if stage == "p4":
        candidates = P4_SELECTION_CANDIDATES
    elif stage == "p6":
        candidates = P6_ABLATION_CANDIDATES
    else:
        raise ValueError(f"未知の選定段階です: {stage}")
    return SelectionPlan(
        candidates=candidates,
        tolerance=DEFAULT_TIE_TOLERANCE,
        score_basis="pooled",
        configuration={**configuration, "stage": stage},
    )
