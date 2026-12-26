"""事前計画からの逸脱を、起きた順に証跡として残す。

**なぜ要るのか。** この 100 本ノックの手順は事前登録型の実験を前提にしているが、
#066 では 4 件の逸脱があった。README と `report.md` には経緯を書いたが、
**選定計画が run ID しか封印していない**ため、ID が同じまま中身を差し替えたことが
記録から機械的に追えない（レビュー指摘 P2-3）。

ここに残すのは次の 5 点である。

1. 当初の候補定義と、変更後の候補定義
2. 変更した時点で既に得られていた実験結果
3. 実際に使った recipe のパラメータとそのハッシュ
4. P4・P6 に探索的な要素が含まれていたことの明示
5. 退避した E00 の旧記録と新記録の対応関係

**この記録は、今回の実験を事前登録型だったことにするものではない。** むしろ逆で、
どこが事前登録でどこが探索だったかを後から区別できるようにするためのものである。

当初の候補定義は実装前に差し替えたのでコードには残っていない。README に書いた
計画が唯一の記録なので、ここでは**その計画の文面をそのまま転記**し、
転記元を `source` に明記する。実測値と混同しないよう、計画側に値は書かない。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from data import COMPETITION_DIR
from experiment import RECIPES
from inputs import COMPETITION_REL

from kumite.contracts import AnalysisManifest, audit_analysis_bundle, write_analysis_bundle
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.runs import RunStore

ANALYSIS_ID = "p6_deviation_audit_v3"
ANALYSIS_DIR = COMPETITION_DIR / "analysis"
AUDIT_CODE_FILES = (
    f"{COMPETITION_REL}/src/deviation_audit.py",
    f"{COMPETITION_REL}/src/experiment.py",
)

# P6 候補の当初計画。転記元は README の実装プラン（P3〜P4 の表）で、
# 実装前に差し替えたためコードには残っていない。
PLANNED_CANDIDATES: dict[str, dict[str, str]] = {
    "E07": {
        "changed_one_thing": "補助 segmentation 損失を足す",
        "source": "README の実装プラン（P5 の着眼点から）",
    },
    "E08": {
        "changed_one_thing": "セグメンテーションマスクで臓器ごとにクロップしてから入力",
        "source": "README の実装プラン（P5 の着眼点から）",
    },
}

# 差し替えを決めた時点で既に得られていた結果（E05・E06 の公開直後）。
RESULTS_KNOWN_AT_REVISION = ("E00", "E01", "E02", "E03", "E04", "E05", "E06")

DEVIATIONS: tuple[dict[str, Any], ...] = (
    {
        "id": "D1",
        "phase": "P4",
        "what": "P4 の比較実験が終わる前に P5 の上位解法調査を始めた",
        "why": "GPU 学習の待ち時間に調査を進めたため",
        "effect": (
            "P4 の仮説は E01〜E04 の学習開始前に登録済みなので、"
            "仮説そのものは汚染されていない。ただし P4 の解釈を書く時点では"
            "上位解法を読んでいたので、**事後の解釈に影響した可能性は否定できない**"
        ),
        "control": "P4 の選定は learning 前に封印した SelectionPlan で独立再検証した",
    },
    {
        "id": "D2",
        "phase": "P4",
        "what": "E00 の記録を削除して作り直した",
        "why": (
            "E00 を公開した後に `inputs.build_selection_plan` へ `stage` 欄を足したため、"
            "E00 の plan_hash だけが E01〜E04 と食い違い、選定が実行できなくなった"
        ),
        "effect": "計測値は変わっていない（成果物 3 件がビット一致）",
        "control": "旧記録と新記録のハッシュ対応を `e00_record_revision` に残した",
    },
    {
        "id": "D3",
        "phase": "P6",
        "what": "E05 の学習中に quality-gates.toml を編集した",
        "why": "D2 の経緯を契約ファイルへ書き足そうとしたため",
        "effect": (
            "`publish_gated_cv` が「学習開始時から変更された」として公開を拒否し、"
            "5 fold 完走後の GPU 127 分が無駄になった。E05 は再実行した"
        ),
        "control": "検査が意図どおり働いた例であり、結果の信頼性には影響しない",
    },
    {
        "id": "D4",
        "phase": "P6",
        "what": "E07・E08 の実験内容を、当初計画から差し替えた",
        "why": (
            "当初計画はセグメンテーションを前提にしており、方式A で持っている"
            "派生キャッシュ（窓処理済み JPEG）では実装できなかった。"
            "生データを置き直す時間がなかったため、既存キャッシュで回せる着眼点にした"
        ),
        "effect": (
            "**P6 の候補は事前登録ではなく探索である。** run ID だけが封印されていて"
            "中身は差し替えられるので、選定計画は候補の同一性を保証していない"
        ),
        "control": (
            "差し替え時点で得られていた結果を `results_known_at_revision` に明記し、"
            "当初計画と実際の recipe を併記して後から区別できるようにした"
        ),
    },
)


def recipe_snapshot() -> dict[str, dict[str, Any]]:
    """実際に使った recipe のパラメータを run ごとに控える。"""
    return {run_id: cfg.to_dict() for run_id, cfg in sorted(RECIPES.items())}


def e00_record_revision(store: RunStore) -> dict[str, Any]:
    """E00 の作り直しについて、現在の記録から確かめられることだけを書く。

    旧記録そのものは scratchpad に退避したまま消えるので、ここには
    **新記録の側から観測できる値**と、旧記録について分かっている事実を残す。
    """
    record = store.record("E00")
    return {
        "reason": "公開後に SelectionPlan へ stage 欄を足したため、plan_hash が不一致になった",
        "old_plan_hash_prefix": "f75a18fc430dfe7b67ea",
        "new_plan_hash_prefix": "742b56df02109335fc00",
        "bit_identical_artifacts": ["oof.csv", "fold_constants.json", "fold_metrics.json"],
        "changed_artifacts": ["cv_evidence.json"],
        "current_artifacts": dict(record.artifacts),
        "current_oof_score": record.oof_score,
        "current_created_at": record.created_at,
        "note": (
            "旧記録のファイルはセッション作業領域に退避したため永続化していない。"
            "ここに書いた旧 plan_hash は、作り直し時にエラーメッセージで観測した値である"
        ),
    }


def build_manifest(store: RunStore) -> AnalysisManifest:
    record = store.record("E06")
    return AnalysisManifest(
        analysis_id=ANALYSIS_ID,
        competition_id=record.competition_id,
        input_runs={
            run_id: {"oof.csv": file_sha256(store.artifact_path(run_id, "oof.csv"))}
            for run_id in RESULTS_KNOWN_AT_REVISION
        },
        code_files={rel: file_sha256(REPO_ROOT / rel) for rel in AUDIT_CODE_FILES},
        parameters={
            "preregistered": False,
            "note": (
                "P4 の仮説は事前登録だが、P6 の候補は探索である。"
                "この記録は逸脱をなかったことにするものではない"
            ),
        },
        results={
            "deviations": list(DEVIATIONS),
            "planned_candidates": PLANNED_CANDIDATES,
            "actual_recipes": recipe_snapshot(),
            "results_known_at_revision": list(RESULTS_KNOWN_AT_REVISION),
            "e00_record_revision": e00_record_revision(store),
        },
    )


def audit_path() -> Path:
    return ANALYSIS_DIR / f"{ANALYSIS_ID}.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "verify"))
    args = parser.parse_args()

    store = RunStore(COMPETITION_DIR)
    if args.action == "write":
        ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
        write_analysis_bundle(audit_path(), build_manifest(store))
        print(f"書き出しました: {audit_path()}")
        return

    report = audit_analysis_bundle(
        audit_path(),
        cv_store=store,
        repo_root=REPO_ROOT,
        recompute=lambda _: dict(build_manifest(store).results),
        require_level="analysis_reproduced",
    )
    print(
        json.dumps(
            {"level": report.level, "unverified": report.unverified_aspects}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
