"""最終勝者の提出 Notebook を生成する（#066 は Code Competition）。

**2 つのモード。**

- `parity`: train の数系列を生 DICOM から推論経路で処理し、学習に使った派生キャッシュの
  JPEG と SHA-256 で突き合わせる。ローカルには生 DICOM を置かない方式なので、
  「学習データを作った経路」と「推論経路」が同じ画素を出すことは Kaggle 上でしか確かめられない。
- `submit`: 隠しテストに対して 5 fold のアンサンブル推論を行い `submission.csv` を書く。

**推論コアの共有。** `inference_core.py` の `BEGIN/END_INFERENCE_CORE` に挟まれた部分を
`inspect.getsource` でそのまま埋め込む。モードが違っても推論コアは同一の文字列になる。

**チェックポイントの出どころ。** `checkpoint_audit.py` が記録した SHA-256 を埋め込み、
Notebook 側で照合する。これは学習時の封印ではなくローカル観測値なので、
この記録より後の差し替えしか検出できない（`checkpoint_audit.py` の docstring を参照）。
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import inference_core
import pandas as pd
from baseline import group_constant
from cache import load_cache
from checkpoint_audit import (
    checkpoint_dataset_name,
    checkpoint_paths,
    external_root,
    load_expected,
    resolve_recipe_name,
)
from ct_prep import CT_PREP_SPEC_VERSION, CtPrepSpec
from data import COMPETITION_DIR, COMPETITION_SLUG, load_labels, load_series_meta
from dataset import TarSeriesReader
from experiment import RECIPES, RecipeConfig
from final_selection import FINAL_SELECTION_REL, final_decision, make_selection_assess
from inference_core import check_checkpoint_payload
from oof_reinference import TRACKED_RUN_ARTIFACTS as TRACKED_ARTIFACTS
from oof_reinference import audit_path as reinference_audit_path
from oof_reinference import load_report as load_reinference_report
from preprocess_kernel import PINNED_KUMITE_WHEEL, WHEEL_DATASET
from split_report import load_fold_ids, verify_split
from targets import ALL_GROUPS, group_columns, target_columns

from kumite.contracts import audit_analysis_bundle
from kumite.kaggle_assets import DatasetSpec, write_dataset_metadata
from kumite.kaggle_notebook import NotebookSpec, write_notebook
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.runs import RunStore

Mode = Literal["parity", "submit"]

CORE_BEGIN_MARKER = "# --- BEGIN_INFERENCE_CORE ---"
CORE_END_MARKER = "# --- END_INFERENCE_CORE ---"
N_FOLDS = 5
MODEL_DATASET = "shion5/kumite-rsna-abdomen-066-models-e06"
NUM_SHARDS = 16
# 照合に使う train 系列（全系列を昇順に並べた先頭 3 件。決定論的に選ぶ）。
PARITY_SERIES_COUNT = 3
OWNER = "shion5"


@dataclass(frozen=True)
class ParityExpectation:
    """1 系列ぶんの照合値。派生キャッシュ（学習に使った実体）から取る。"""

    series_id: str
    patient_id: int
    total_slices: int
    sampled_indices: list[int]
    jpeg_digest: str


def resolve_weights_run() -> str:
    """提出に使う run を、最終選定記録から導く。

    以前は `WEIGHTS_RUN = "E06"` と直接書いていたが、それでは
    **選定の結論と提出が別々に決まる**（レビュー指摘 P1-1）。
    `final_selection.py` が書いた記録を読み、そこに書かれた勝者だけを使う。
    記録が無ければ落とす（勝手に既定値へ倒さない）。
    """
    path = COMPETITION_DIR / FINAL_SELECTION_REL
    if not path.is_file():
        raise FileNotFoundError(
            f"最終選定記録がありません: {path}（`final_selection.py final` を先に実行すること）"
        )
    decision = json.loads(path.read_text(encoding="utf-8"))
    winner = str(decision["final_winner"])
    if resolve_recipe_name(winner) not in RECIPES:
        raise ValueError(f"選定記録の勝者が実験レシピにありません: {winner}")
    return winner


@dataclass(frozen=True)
class SelectionEvidence:
    """選定結合の検証に要る証跡をひとまとめにしたもの。

    **なぜ分けるのか。** 検証（`check_selection_evidence`）と収集
    （`gather_selection_evidence`）が一体だったので、「選定結果と違う run を拒否する」
    という CPU でも成り立つ検査が、公式学習データ・fold 分割記録・E00〜E08 の成果物・
    P4/P6 の選定記録を**先に**必要としていた。クリーンな CI では期待する
    `ValueError` より前に `FileNotFoundError` が出る（レビュー指摘 P1-2）。
    判定規則だけを合成証跡で検査できるようにする。
    """

    run_id: str
    recomputed_winner: str
    p4_receipt_sha256: str
    p6_receipt_sha256: str
    split_hash: str
    decision: Mapping[str, Any]
    audit_level: str
    reinference: Mapping[str, Any]
    sealed_artifacts: Mapping[str, str]
    audited_checkpoints: Mapping[str, str]
    local_checkpoints: Mapping[str, str]
    reinference_manifest_sha256: str


def check_selection_evidence(evidence: SelectionEvidence) -> dict[str, Any]:
    """集めた証跡が揃っているかを判定する（ディスクに触らない）。"""
    run_id = evidence.run_id

    # 1. 再計算した選定と提出する run が一致すること
    if evidence.recomputed_winner != run_id:
        raise ValueError(
            f"提出する run が再計算した選定結果と違います: {run_id} != {evidence.recomputed_winner}"
        )

    # 2. ディスク上の選定記録が、その再計算と一致すること
    for key, actual_value in (
        ("final_winner", evidence.recomputed_winner),
        ("p4_receipt_sha256", evidence.p4_receipt_sha256),
        ("p6_receipt_sha256", evidence.p6_receipt_sha256),
    ):
        if str(evidence.decision[key]) != str(actual_value):
            raise ValueError(
                f"選定記録の {key} が再計算と違います: {evidence.decision[key]} != {actual_value}"
            )

    # 3. 再推論監査そのものの同一性
    if evidence.audit_level != "analysis_identity":
        raise ValueError(f"再推論監査の同一性を確認できません: {evidence.audit_level}")

    # 4. 監査記録が、選定された run の封印済み成果物に結び付いていること
    audited_inputs = dict(evidence.reinference["input_runs"].get(run_id, {}))
    missing = {
        name
        for name in TRACKED_ARTIFACTS
        if audited_inputs.get(name) != evidence.sealed_artifacts.get(name)
    }
    if missing:
        raise ValueError(f"再推論監査が参照する成果物が封印済みと違います: {sorted(missing)}")

    # 5. 一致条件を明示的に検査する。フラグだけでなく数値も見る
    results = evidence.reinference["results"]["reinference"]
    if not results["raw_identical"] or not results["oof_identical"]:
        raise ValueError(f"再推論が封印済み成果物と一致していません: {run_id}")
    for key in ("raw_max_abs_diff", "oof_max_abs_diff", "pooled_abs_diff"):
        value = float(results[key])
        if value != 0.0:
            raise ValueError(f"再推論の {key} が 0 ではありません: {value}")

    # 6. チェックポイントの照合
    if dict(evidence.audited_checkpoints) != dict(evidence.local_checkpoints):
        differing = sorted(
            name
            for name in set(evidence.audited_checkpoints) | set(evidence.local_checkpoints)
            if evidence.audited_checkpoints.get(name) != evidence.local_checkpoints.get(name)
        )
        raise ValueError(f"手元のチェックポイントが監査記録と違います: {differing}")

    return {
        "run_id": run_id,
        "adopted_stage": evidence.decision["adopted_stage"],
        "split_hash": evidence.split_hash,
        "p4_receipt_sha256": evidence.p4_receipt_sha256,
        "p6_receipt_sha256": evidence.p6_receipt_sha256,
        "selection_recomputed": True,
        "reinference_audit_level": evidence.audit_level,
        "reinference_manifest_sha256": evidence.reinference_manifest_sha256,
        "reinference_raw_identical": results["raw_identical"],
        "reinference_oof_identical": results["oof_identical"],
        "reinference_pooled_abs_diff": float(results["pooled_abs_diff"]),
    }


def verify_selection_binding(run_id: str) -> dict[str, Any]:
    """提出に使う run を、記録を信用せずに検証する（fail-closed）。

    **記録を読むだけでは足りない。** 前の版は `final_selection.json` の勝者と
    監査 JSON のフラグを読むだけだったので、`pooled_abs_diff` を 100.0 に、
    成果物ハッシュを全桁 0 に書き換えた監査記録が受理された（指摘の反例を再現済み）。

    1. 分割を検証し、`final_decision()` で選定を**再計算**する
    2. ディスク上の選定記録が、その再計算と一致する
    3. `audit_analysis_bundle()` で再推論監査の同一性（results_sha256 とソース）を検証する
    4. 監査が参照する成果物が、選定された run の封印済みハッシュと一致する
    5. 一致条件を数値で検査する（フラグだけでなく最大差と pooled 差が 0 であること）
    6. 手元のチェックポイントが監査記録と一致する

    どれかが欠けていれば落とす。**証跡が無いまま提出物を作らない。**

    判定規則そのものは `check_selection_evidence` にある。ここはディスクから
    証跡を集めるだけで、集める順序に判定を依存させない。
    """
    return check_selection_evidence(gather_selection_evidence(run_id))


def gather_selection_evidence(run_id: str) -> SelectionEvidence:
    """ディスクから選定結合の証跡を集める（公式データと実験成果物が要る）。"""
    store = RunStore(COMPETITION_DIR)

    # 1. 分割を検証し、選定を**実際に再計算**する。記録された勝者を信用しない
    #    （レビュー指摘 P1-1: final_decision() が export 経路から呼ばれていなかった）。
    split_hash = str(verify_split()["split_hash"])
    labels = load_labels()
    fold_ids = load_fold_ids()
    recomputed = final_decision(store, make_selection_assess(labels, fold_ids), split_hash)

    # 2. ディスク上の選定記録
    decision = json.loads((COMPETITION_DIR / FINAL_SELECTION_REL).read_text(encoding="utf-8"))

    # 3. 再推論監査そのものの同一性を検証する。
    #    **`load_report` のフラグ読みだけでは、pooled_abs_diff を 100.0 に書き換え、
    #    成果物ハッシュを全桁 0 にした記録が受理される**（指摘の反例を再現した）。
    #    `audit_analysis_bundle` は results_sha256 とソースのハッシュまで照合する。
    audit = audit_analysis_bundle(
        reinference_audit_path(),
        cv_store=store,
        repo_root=REPO_ROOT,
        external_root=external_root(),
        require_level="analysis_identity",
    )

    # 4〜6. 封印済み成果物・監査記録・手元のチェックポイント
    reinference = load_reinference_report(run_id)
    record = store.record(run_id)
    checkpoint_shas = load_expected(run_id, store=store)
    audited = {
        checkpoint_dataset_name(run_id, Path(rel)): sha
        for rel, sha in reinference["external_outputs"].items()
    }
    if audited != checkpoint_shas:
        raise ValueError("再推論監査とチェックポイント監査のハッシュが食い違います")

    return SelectionEvidence(
        run_id=run_id,
        recomputed_winner=str(recomputed.final_winner),
        p4_receipt_sha256=recomputed.p4_receipt_sha256,
        p6_receipt_sha256=recomputed.p6_receipt_sha256,
        split_hash=split_hash,
        decision=decision,
        audit_level=audit.level,
        reinference=reinference,
        sealed_artifacts={rel.rsplit("/", 1)[-1]: sha for rel, sha in record.artifacts.items()},
        audited_checkpoints=checkpoint_shas,
        local_checkpoints={
            checkpoint_dataset_name(run_id, path): file_sha256(path)
            for path in checkpoint_paths(run_id, store=store)
        },
        reinference_manifest_sha256=file_sha256(reinference_audit_path()),
    )


def fallback_prior(labels: pd.DataFrame | None = None) -> dict[str, float]:
    """推論に失敗した患者を埋める定数（学習データ全体の加重出現割合）。

    **なぜ必要か。** 提出 60440990 は `Notebook Threw Exception` で落ちた。
    患者ループに例外処理が無く、1 患者でも落ちると全患者の予測を失う。
    公開テストは 3 患者・各 1 スライスなので、そこを通ったことは
    隠しテスト（約 1,100 患者）で通る保証にならない。

    埋める値は E00 と同じ加重出現割合 `q_k = w_k p_k / Σ_j w_j p_j` である。
    これは **CV で 0.626998 を出した定数**で、この指標に対する群内最適の定数にあたる。
    ランダムや一様で埋めるより損失が小さい。学習データのラベルだけから作るので、
    テストのラベルは使っていない。

    **黙って使わない。** 何人を埋めたかを Notebook のログと `fallback_report.json` に残す。

    `labels` を渡せる（既定は公式の `train_2024.csv`）。CPU 回帰テストが
    公式データを置かずに計算規則だけを検査できるようにするため
    （レビュー指摘 P1-2: クリーンな CI では `load_labels()` が落ちていた）。
    """
    frame = load_labels() if labels is None else labels
    out: dict[str, float] = {}
    for group in ALL_GROUPS:
        for column, value in zip(
            group_columns(group), group_constant(frame, group, prior="weighted"), strict=True
        ):
            out[column] = float(value)
    missing = [c for c in target_columns() if c not in out]
    if missing:
        raise ValueError(f"事前分布に列が足りません: {missing}")
    return out


def parity_expectations(spec: CtPrepSpec) -> list[ParityExpectation]:
    """派生キャッシュから照合用の値を取り出す。"""
    series = load_series_meta()
    all_ids = sorted(str(int(s)) for s in series["series_id"])
    cache = load_cache(spec, num_shards=NUM_SHARDS, expected_series=all_ids)
    reader = TarSeriesReader(cache.files_dir, NUM_SHARDS)
    patient_of = {
        str(int(s)): int(p) for s, p in zip(series["series_id"], series["patient_id"], strict=True)
    }
    out: list[ParityExpectation] = []
    try:
        for series_id in all_ids[:PARITY_SERIES_COUNT]:
            meta = reader.read_meta(series_id)
            digest = hashlib.sha256()
            for index in range(spec.num_slices):
                digest.update(reader.read_member(series_id, f"{index:03d}.jpg"))
            out.append(
                ParityExpectation(
                    series_id=series_id,
                    patient_id=patient_of[series_id],
                    total_slices=int(meta["total_slices"]),
                    sampled_indices=[int(i) for i in meta["sampled_indices"]],
                    jpeg_digest=digest.hexdigest(),
                )
            )
    finally:
        reader.close()
    return out


def inference_core_source() -> str:
    """`inference_core.py` の推論コア部をそのまま取り出す。"""
    src = inspect.getsource(inference_core)
    if CORE_BEGIN_MARKER not in src or CORE_END_MARKER not in src:
        raise ValueError("推論コアのマーカーがありません")
    return src.split(CORE_BEGIN_MARKER, 1)[1].split(CORE_END_MARKER, 1)[0].strip("\n")


def recipe_prep_spec(cfg: RecipeConfig) -> CtPrepSpec:
    """そのレシピで使う前処理仕様。**Notebook を作る経路はすべてここを通す。**

    提出・parity・切り分けの 3 Notebook が同じ前処理で動くための唯一の定義である。
    以前は `stage_probe.py` がウィンドウ・JPEG 品質・補間を手で書き写しており、
    提出版（center 50 / quality 90 / lanczos / square）と
    診断版（center −50 / quality 92 / bilinear / L）が食い違っていた
    （レビュー指摘 P2-3）。診断が通っても提出前処理が正常である証拠にならない。
    """
    default = CtPrepSpec()
    return CtPrepSpec(
        num_slices=cfg.num_slices,
        window_center=default.window_center,
        window_width=default.window_width,
        image=type(default.image)(
            size=cfg.image_size,
            mode=default.image.mode,
            interpolation=default.image.interpolation,
            jpeg_quality=default.image.jpeg_quality,
            subsampling=default.image.subsampling,
        ),
    )


def spec_constants_source(spec: CtPrepSpec) -> str:
    """Notebook に埋める前処理定数のソース。`recipe_prep_spec` の値だけから作る。"""
    return "\n".join(
        [
            f"CT_PREP_SPEC_VERSION = {CT_PREP_SPEC_VERSION}",
            f"NUM_SLICES = {spec.num_slices}",
            f"IMAGE_SIZE = {spec.image.size}",
            f"WINDOW_CENTER = {spec.window_center}",
            f"WINDOW_WIDTH = {spec.window_width}",
            f"JPEG_QUALITY = {spec.image.jpeg_quality}",
            f"SUBSAMPLING = {spec.image.subsampling}",
            f"INTERPOLATION = {spec.image.interpolation!r}",
            f"IMAGE_MODE = {spec.image.mode!r}",
        ]
    )


def build_inference_source(
    *,
    cfg: RecipeConfig,
    mode: Mode,
    model_sha256s: dict[str, str],
    parity: list[ParityExpectation],
    prior: dict[str, float] | None = None,
    run_id: str | None = None,
) -> str:
    """Notebook のソースを組み立てる。推論コアは mode によらず同一。

    `prior` は補完に使う定数。既定は公式ラベルから計算する（`fallback_prior`）。
    CPU 回帰テストが公式データ無しで `run_submit` の本文を取り出せるよう、
    合成した定数を渡せるようにしてある（レビュー指摘 P1-2）。

    `run_id` は `--attempt` でレシピ名と食い違う場合（例: `E06-r2` と `E06`）に
    渡す。未指定なら `cfg.recipe` を使う。
    """
    target_run = cfg.recipe if run_id is None else run_id
    fallback_json = json.dumps(fallback_prior() if prior is None else prior, sort_keys=True)
    if sorted(model_sha256s) != [f"{target_run}_fold{f}.pt" for f in range(N_FOLDS)]:
        raise ValueError(f"モデルファイル集合が不正です: {sorted(model_sha256s)}")
    spec = recipe_prep_spec(cfg)
    spec_constants = spec_constants_source(spec)
    parity_json = json.dumps(
        [
            {
                "series_id": p.series_id,
                "patient_id": p.patient_id,
                "total_slices": p.total_slices,
                "sampled_indices": p.sampled_indices,
                "jpeg_digest": p.jpeg_digest,
            }
            for p in parity
        ],
        sort_keys=True,
    )
    return f'''from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MODE = {mode!r}
COMPETITION_SLUG = {COMPETITION_SLUG!r}
WEIGHTS_RUN = {target_run!r}
WEIGHTS_RECIPE = {cfg.recipe!r}
N_FOLDS = {N_FOLDS}
{spec_constants}
BACKBONE = {cfg.backbone!r}
POOL_MODE = {cfg.pool_mode!r}
PATIENT_POOL = {cfg.patient_pool!r}
TARGET_COLUMNS = {list(target_columns())!r}
ALL_GROUPS = {list(ALL_GROUPS)!r}
EXPECTED_WHEEL = json.loads({json.dumps(dict(PINNED_KUMITE_WHEEL), sort_keys=True)!r})
EXPECTED_MODELS = json.loads({json.dumps(dict(sorted(model_sha256s.items())), sort_keys=True)!r})
PARITY = json.loads({parity_json!r})
FALLBACK_PRIOR = json.loads({fallback_json!r})
# 失敗が大量に出たとき、ログで出力セルを埋め尽くさないための上限。
# 件数そのものは fallback_report.json に全部残す。
MAX_FAILURE_LOGS = 20

# フォールバックの許容上限。**Late スコアを見る前に決めた値である**
# （レビュー指摘 P1-2）。train 全 4,711 系列の診断で異常は 0 件だったので、
# 隠しテストでこれを超える失敗が出るなら前提そのものが崩れている。
# その場合は定数で埋めて提出するより、落ちて気づく方がよい。
MAX_FALLBACK_PATIENT_RATIO = 0.01  # 患者の 1%（約 1,100 人なら 11 人）
MAX_FALLBACK_SERIES_RATIO = 0.02  # 系列の 2%（推論失敗 + タグ解析で全行が落ちた系列）
# 1 系列の中でスライスがどこまで欠けてよいか。train の全 4,711 系列では
# タグ表と実ファイルの食い違いは 0 件だったので、半分欠けていたら
# その系列は「正常に推論できた」とは呼べない（レビュー指摘 P2-2）。
MAX_SERIES_MISSING_SLICE_RATIO = 0.5
# 欠落を抱えたまま推論した系列（一部欠落 + ディレクトリから拾い直し）の全体比。
MAX_DEGRADED_SERIES_RATIO = 0.05

T0 = time.time()


def log(message: str) -> None:
    print(f"{{time.time() - T0:7.1f}}s  {{message}}", flush=True)


# 段階ログ。**バッチ実行のログは完了時にしか保存されない**ので、
# 実行中に外から進捗を見る手段がない（version 6/7 が 2〜5 時間 RUNNING のまま
# 1 行も読めなかった）。せめて終了後に「どの段階で時間を使ったか」が
# 一目でわかるようにし、30 秒ごとのハートビートで停止箇所を残す。
# **段階と進捗は別物として持つ**（レビュー指摘 P2-5）。以前は推論ループが
# `_CURRENT["since"]` を系列ごとに書き換えていたので、`set_stage("assemble")` が
# 記録する `inference` の所要時間が「最後の 1 系列の開始からの時間」になっていた。
STAGES: list[dict[str, Any]] = []
_CURRENT_STAGE = {{"name": "boot", "since": T0}}
_PROGRESS: dict[str, Any] = {{"detail": "", "since": T0}}
_STAGE_LOCK = threading.Lock()


def set_stage(name: str) -> None:
    """いまの段階を閉じて次へ移る。`stage_log.json` は段階ごとに上書きする。"""
    now = time.time()
    with _STAGE_LOCK:
        done = {{
            "stage": _CURRENT_STAGE["name"],
            "elapsed_s": round(now - float(_CURRENT_STAGE["since"]), 2),
            "at_s": round(now - T0, 2),
        }}
        STAGES.append(done)
        _CURRENT_STAGE["name"] = name
        _CURRENT_STAGE["since"] = now
        _PROGRESS["detail"] = ""
        _PROGRESS["since"] = now
        snapshot = list(STAGES)
    Path("stage_log.json").write_text(
        json.dumps({{"stages": snapshot, "current": name}}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log(f"[stage] {{done['stage']}} {{done['elapsed_s']}}s → {{name}}")


def set_progress(detail: str) -> None:
    """段階の中の現在位置。段階の開始時刻には触らない。"""
    with _STAGE_LOCK:
        _PROGRESS["detail"] = detail
        _PROGRESS["since"] = time.time()


def _heartbeat() -> None:
    """30 秒ごとに現在の段階と進捗を出す。止まった場所をログに残すためだけの出力。"""
    while True:
        time.sleep(30)
        now = time.time()
        with _STAGE_LOCK:
            name = str(_CURRENT_STAGE["name"])
            stage_since = float(_CURRENT_STAGE["since"])
            detail = str(_PROGRESS["detail"])
            detail_since = float(_PROGRESS["since"])
        where = f"{{name}} ({{now - stage_since:.0f}}s)"
        if detail:
            where += f" / {{detail}} ({{now - detail_since:.0f}}s)"
        print(f"{{now - T0:7.1f}}s  heartbeat: {{where}}", flush=True)


threading.Thread(target=_heartbeat, daemon=True).start()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_wheel() -> Path:
    """固定した kumite wheel を 2 候補パスから探し、SHA-256 を照合する。"""
    name = EXPECTED_WHEEL["filename"]
    dataset = EXPECTED_WHEEL["dataset"]
    candidates = [
        Path("/kaggle/input") / dataset.split("/")[-1] / name,
        Path("/kaggle/input/datasets") / dataset / name,
    ]
    for path in candidates:
        if path.is_file():
            actual = sha256_file(path)
            if actual != EXPECTED_WHEEL["sha256"]:
                raise ValueError(f"wheel のハッシュが違います: {{actual}}")
            return path
    raise FileNotFoundError(f"wheel が見つかりません: {{[str(c) for c in candidates]}}")


set_stage("resolve_wheel")
wheel = resolve_wheel()
log(f"wheel ok: {{wheel}}")
set_stage("pip_install")
# インターネットは無効なので --no-index が要る（#065 と同じ）。
proc = subprocess.run(
    [sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", str(wheel)],
    capture_output=True,
    text=True,
    check=False,
)
if proc.returncode != 0:
    raise RuntimeError(f"pip install に失敗しました: {{proc.stdout}} {{proc.stderr}}")
log("kumite installed")

set_stage("import_pydicom")
import pydicom  # noqa: E402

set_stage("import_timm")
import timm  # noqa: E402

set_stage("import_torch")
import torch  # noqa: E402
from torch import Tensor, nn  # noqa: E402

set_stage("import_kumite")
from kumite.ct_volume import (  # noqa: E402
    apply_ct_window_to_u8,
    encode_gray_jpeg,
    sample_slice_indices,
)

set_stage("define")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageSpec:
    """`kumite.ct_volume` が受け取る画像仕様（wheel 側の dataclass と同じ属性を持つ）。"""

    size = IMAGE_SIZE
    mode = IMAGE_MODE
    interpolation = INTERPOLATION
    jpeg_quality = JPEG_QUALITY
    subsampling = SUBSAMPLING


class Spec:
    num_slices = NUM_SLICES
    window_center = WINDOW_CENTER
    window_width = WINDOW_WIDTH
    image = ImageSpec()


SPEC = Spec()


{CORE_BEGIN_MARKER}
{inference_core_source()}
{CORE_END_MARKER}


def decode_slices(raw_jpegs: list[bytes], size: int) -> np.ndarray:
    """JPEG 群を (slices, H, W) の uint8 配列にする（学習側 `dataset.py` と同じ）。"""
    from PIL import Image

    frames = []
    for raw in raw_jpegs:
        image = Image.open(io.BytesIO(raw))
        if image.mode != "L":
            image = image.convert("L")
        array = np.asarray(image, dtype=np.uint8)
        if array.shape != (size, size):
            raise ValueError(f"スライスの形状が仕様と違います: {{array.shape}}")
        frames.append(array)
    return np.stack(frames, axis=0)


def to_model_input(slices_u8: np.ndarray) -> Tensor:
    """(slices, H, W) uint8 → (slices, 3, H, W) float32（学習側 `dataset.py` と同じ）。"""
    if slices_u8.ndim != 3 or slices_u8.dtype != np.uint8:
        raise ValueError(f"(slices, H, W) uint8 が必要です: {{slices_u8.shape}}")
    tensor = torch.from_numpy(slices_u8).float().div_(255.0)
    tensor = tensor.unsqueeze(1).repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (tensor - mean) / std


def group_slices() -> tuple[tuple[int, int], ...]:
    """13 列を群ごとの (開始, 終了) に切る（学習側 `models.py` と同じ並び）。"""
    spans = []
    start = 0
    for group in ALL_GROUPS:
        width = sum(1 for col in TARGET_COLUMNS if col.startswith(f"{{group}}_"))
        spans.append((start, start + width))
        start += width
    if start != len(TARGET_COLUMNS):
        raise ValueError(f"群の幅の合計が 13 になりません: {{start}}")
    return tuple(spans)


class AttentionPool(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        weights = torch.softmax(self.score(features), dim=1)
        return (features * weights).sum(dim=1), weights


class TraumaModel(nn.Module):
    """学習側 `models.py` と同じ構造。重みをそのままロードできる必要がある。"""

    def __init__(self, *, backbone: str, pool_mode: str, pretrained: bool = False) -> None:
        super().__init__()
        self.pool_mode = pool_mode
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        dim = int(self.backbone.num_features)
        self.attention = AttentionPool(dim) if pool_mode == "attention" else None
        self.gru = (
            nn.GRU(dim, dim // 2, num_layers=1, batch_first=True, bidirectional=True)
            if pool_mode == "gru"
            else None
        )
        head_dim = dim if pool_mode != "gru" else (dim // 2) * 2
        self.head = nn.Linear(head_dim, len(TARGET_COLUMNS))

    def forward(self, images: Tensor) -> Tensor:
        batch, slices = images.shape[0], images.shape[1]
        flat = images.reshape(batch * slices, *images.shape[2:])
        features = self.backbone(flat).reshape(batch, slices, -1)
        if self.pool_mode == "max":
            pooled = features.amax(dim=1)
        elif self.pool_mode == "mean":
            pooled = features.mean(dim=1)
        elif self.pool_mode == "gru":
            assert self.gru is not None
            sequence, _ = self.gru(features)
            pooled = sequence.amax(dim=1)
        else:
            assert self.attention is not None
            pooled, _ = self.attention(features)
        return self.head(pooled)


def group_softmax(logits: Tensor) -> Tensor:
    """群ごとに softmax（学習側 `models.py` と同じ）。"""
    out = torch.empty_like(logits)
    for start, end in group_slices():
        out[:, start:end] = torch.softmax(logits[:, start:end], dim=1)
    return out


def resolve_competition_root() -> Path:
    """入力は /kaggle/input/competitions/<slug> にマウントされる（P0 の mount-probe で実測）。"""
    candidates = [
        Path("/kaggle/input/competitions") / COMPETITION_SLUG,
        Path("/kaggle/input") / COMPETITION_SLUG,
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(f"コンペ入力が見つかりません: {{[str(c) for c in candidates]}}")


def resolve_model_dir() -> Path:
    name = {MODEL_DATASET.split("/")[-1]!r}
    candidates = [
        Path("/kaggle/input") / name,
        Path("/kaggle/input/datasets") / {MODEL_DATASET!r},
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(f"モデルが見つかりません: {{[str(c) for c in candidates]}}")


def load_fold_models(device: torch.device) -> list[TraumaModel]:
    """5 fold のチェックポイントを、SHA-256 を照合してからロードする。"""
    set_stage("resolve_model_dir")
    model_dir = resolve_model_dir()
    models: list[TraumaModel] = []
    for fold in range(N_FOLDS):
        set_stage(f"load_fold{{fold}}")
        name = f"{{WEIGHTS_RUN}}_fold{{fold}}.pt"
        path = model_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"チェックポイントがありません: {{path}}")
        actual = sha256_file(path)
        if actual != EXPECTED_MODELS[name]:
            raise ValueError(f"{{name}} のハッシュが違います: {{actual}}")
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        # ローカル再推論・export・Notebook で同じ検証規則（check_checkpoint_payload）を使う
        # （レビュー指摘 P2-1）。新形式（run_id 付き 4 項目）と旧形式（3 項目）を区別して照合する。
        check_checkpoint_payload(
            state,
            label=name,
            fold=fold,
            run_id=WEIGHTS_RUN,
            recipe_name=WEIGHTS_RECIPE,
            expected={{
                "backbone": BACKBONE,
                "pool_mode": POOL_MODE,
                "num_slices": NUM_SLICES,
                "image_size": IMAGE_SIZE,
            }},
        )
        model = TraumaModel(backbone=BACKBONE, pool_mode=POOL_MODE, pretrained=False)
        result = model.load_state_dict(state["state_dict"], strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise ValueError(f"重みの過不足があります: {{result}}")
        for tensor in model.state_dict().values():
            if not torch.isfinite(tensor.float()).all():
                raise ValueError(f"{{name}} に非有限な重みがあります")
        models.append(model.to(device).eval())
    log(f"loaded {{len(models)}} fold models")
    return models


def read_tags(root: Path, split: str) -> pd.DataFrame:
    """`<split>_dicom_tags.parquet` から並び順に必要な列だけ読む。"""
    columns = ["SeriesInstanceUID", "ImagePositionPatient", "InstanceNumber", "PatientID"]
    frame = pd.read_parquet(root / f"{{split}}_dicom_tags.parquet", columns=columns)
    log(f"read {{split}}_dicom_tags.parquet: {{len(frame)}} rows")
    return frame


def run_parity(root: Path) -> None:
    """train の数系列を推論経路で処理し、派生キャッシュの JPEG と突き合わせる。"""
    order = series_order_from_tags(read_tags(root, "train"), strict=True)
    images_root = root / "train_images"
    for item in PARITY:
        series_id = int(item["series_id"])
        paths = slice_paths_for_series(order, series_id, images_root, item["patient_id"])
        if len(paths) != item["total_slices"]:
            raise ValueError(
                f"系列 {{series_id}} のスライス数が違います: "
                f"{{len(paths)}} != {{item['total_slices']}}"
            )
        jpegs, meta = prepare_series_jpegs(
            paths, SPEC, read_dicom=pydicom.dcmread, num_slices=NUM_SLICES
        )
        if meta["sampled_indices"] != item["sampled_indices"]:
            raise ValueError(f"系列 {{series_id}} の抽出位置が違います: {{meta['sampled_indices']}}")
        digest = hashlib.sha256()
        for raw in jpegs:
            digest.update(raw)
        actual = digest.hexdigest()
        status = "MATCH" if actual == item["jpeg_digest"] else "MISMATCH"
        log(f"series {{series_id}}: {{status}} ({{actual[:16]}} vs {{item['jpeg_digest'][:16]}})")
        if status == "MISMATCH":
            raise ValueError(f"系列 {{series_id}} の画素が学習データと一致しません")
    log("parity ok: 推論経路は学習データと同じ画素を出す")


def run_submit(root: Path) -> None:
    """隠しテストに対して 5 fold のアンサンブル推論を行う。"""
    set_stage("cuda_probe")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device: {{device}} (cuda available: {{torch.cuda.is_available()}})")
    models = load_fold_models(device)
    set_stage("read_tags")
    # 提出では strict=False。1 行の形式違いで全患者を失わないようにする。
    # 落とした行は必ず数えてログと fallback_report.json に残す。
    order, tag_report = parse_tag_table(read_tags(root, "test"), strict=False)
    log(f"tag parse: {{json.dumps(tag_report, ensure_ascii=False)}}")
    if tag_report["dropped"]:
        log(f"**タグ表の {{tag_report['dropped']}} 行を落とした。** 内訳は上記")
    set_stage("patient_series_map")
    mapping = patient_series_map(order)
    images_root = root / "test_images"
    log(f"patients: {{len(mapping)}}")
    # 患者ごとに一度だけ切り分ける。系列ごとに order 全体を走査すると、
    # 隠しテストの行数 × 系列数の比較になって時間を食う。
    by_patient = {{int(pid): block for pid, block in order.groupby("PatientID")}}

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    series_failures: list[dict[str, Any]] = []
    series_counts = {{
        "complete": 0,
        "partial_slices": 0,
        "recovered_from_directory": 0,
        "failed": 0,
        "dropped_at_tag_parse": int(tag_report["series_dropped"]),
    }}
    partial_examples: list[dict[str, Any]] = []
    set_stage("inference")
    t_infer = time.time()
    for count, (patient_id, series_ids) in enumerate(sorted(mapping.items()), start=1):
        series_probs: list[np.ndarray] = []
        for series_id in series_ids:
            set_progress(f"infer p{{patient_id}} s{{series_id}} ({{count}}/{{len(mapping)}})")
            t_series = time.time()
            # --- データ段階。ここだけが系列単位のフォールバックを許される ---
            # **モデル呼び出しをこの try に入れない**（レビュー指摘 P1-1）。
            # 以前は softmax までを 1 つの try で囲み、`is_recoverable()` が
            # メッセージのキーワードで分類していたので、モデル側の AttributeError が
            # 系列失敗として握り潰され、1% 上限にも触れずに提出が通った。
            try:
                paths, slice_report = resolve_series_slices(
                    by_patient[int(patient_id)],
                    series_id,
                    images_root,
                    patient_id,
                    require_existing=True,
                    read_dicom=pydicom.dcmread,
                    max_missing_ratio=MAX_SERIES_MISSING_SLICE_RATIO,
                )
                jpegs, _ = prepare_series_jpegs(
                    paths, SPEC, read_dicom=pydicom.dcmread, num_slices=NUM_SLICES
                )
            except SeriesDataError as error:
                series_counts["failed"] += 1
                series_failures.append(
                    {{
                        "patient_id": int(patient_id),
                        "series_id": int(series_id),
                        "error": f"{{type(error).__name__}}: {{error}}",
                    }}
                )
                if len(series_failures) <= MAX_FAILURE_LOGS:
                    log(f"  series {{series_id}} failed: {{error}}")
                elif len(series_failures) == MAX_FAILURE_LOGS + 1:
                    log("  （系列の失敗ログはここまで。件数は fallback_report.json に残す）")
                continue

            # 欠落の内訳を数える。「99/100 枚欠けていても成功」を正常系列に混ぜない
            # （レビュー指摘 P2-2）。
            if slice_report["source"] == "directory_scan":
                series_counts["recovered_from_directory"] += 1
            elif slice_report["missing_slices"]:
                series_counts["partial_slices"] += 1
            else:
                series_counts["complete"] += 1
            if slice_report["missing_slices"] and len(partial_examples) < 50:
                partial_examples.append(
                    {{"patient_id": int(patient_id), "series_id": int(series_id), **slice_report}}
                )

            # --- 実装段階。例外は捕まえずに伝播させる ---
            tensor = to_model_input(decode_slices(jpegs, IMAGE_SIZE)).unsqueeze(0).to(device)
            with torch.no_grad():
                fold_probs = []
                for model in models:
                    logits = model(tensor)
                    if not torch.isfinite(logits).all():
                        raise ValueError(f"系列 {{series_id}} の logit が非有限です")
                    fold_probs.append(group_softmax(logits).cpu().numpy()[0])
            series_probs.append(np.mean(fold_probs, axis=0))
            if count <= 3:
                log(
                    f"  series {{series_id}}: {{len(paths)}} slices, "
                    f"{{time.time() - t_series:.1f}}s"
                )

        row: dict[str, Any] = {{"patient_id": int(patient_id)}}
        if series_probs:
            probs = aggregate_series_to_patient(np.stack(series_probs, axis=0), PATIENT_POOL)
            offset = 0
            for start, end in group_slices():
                block = normalize_group_block(probs[start:end].reshape(1, -1))[0]
                for i, value in enumerate(block):
                    row[TARGET_COLUMNS[start + i]] = float(value)
                offset = end
            if offset != len(TARGET_COLUMNS):
                raise ValueError("群の割り当てが 13 列になりません")
        else:
            # この患者は 1 系列も推論できなかった。学習データの加重出現割合で埋める。
            for column, value in FALLBACK_PRIOR.items():
                row[column] = float(value)
            failures.append(
                {{"patient_id": int(patient_id), "reason": "全系列の推論に失敗"}}
            )
            if len(failures) <= MAX_FAILURE_LOGS:
                log(f"  patient {{patient_id}}: 全 {{len(series_ids)}} 系列が失敗 → 事前分布で補完")
        rows.append(row)
        if count <= 3 or count % 25 == 0 or count == len(mapping):
            log(f"predicted {{count}}/{{len(mapping)}} patients")

    log(f"inference total: {{time.time() - t_infer:.1f}}s for {{len(mapping)}} patients")
    set_stage("assemble")
    frame = pd.DataFrame(rows, columns=["patient_id", *TARGET_COLUMNS])
    sample = pd.read_csv(root / "sample_submission.csv")
    log(f"sample_submission: {{len(sample)}} rows")

    # タグ表に出てこなかった患者を、事前分布で足す。形式エラーで 0 点になるより良い。
    known = set(int(p) for p in frame["patient_id"])
    absent = [int(p) for p in sample["patient_id"] if int(p) not in known]
    if absent:
        log(f"タグ表に無い患者 {{len(absent)}} 人を事前分布で補完します: {{absent[:10]}}")
        extra = pd.DataFrame(
            [{{"patient_id": pid, **FALLBACK_PRIOR}} for pid in absent],
            columns=["patient_id", *TARGET_COLUMNS],
        )
        frame = pd.concat([frame, extra], ignore_index=True)
        failures.extend({{"patient_id": pid, "reason": "タグ表に無い"}} for pid in absent)

    frame = align_to_sample_submission(frame, sample, TARGET_COLUMNS)
    groups = {{
        group: [TARGET_COLUMNS[i] for i in range(start, end)]
        for group, (start, end) in zip(ALL_GROUPS, group_slices(), strict=True)
    }}
    stats = check_submission_frame(frame, TARGET_COLUMNS, groups=groups)
    log(f"submission checked: {{stats}}")

    # 許容上限の検査。**定数で埋めた提出を採点させない**ための歯止めで、
    # 上限は Late スコアを見る前に決めてある。
    patients_total = int(len(frame))
    # **分母はタグ解析で消えた系列も含める**（レビュー指摘 P2-2）。全行が落ちた系列は
    # `mapping` に出てこないので、以前は分子からも分母からも消えていた。
    series_total = int(sum(len(v) for v in mapping.values())) + series_counts[
        "dropped_at_tag_parse"
    ]
    series_unusable = len(series_failures) + series_counts["dropped_at_tag_parse"]
    series_degraded = series_counts["partial_slices"] + series_counts["recovered_from_directory"]
    patient_ratio = len(failures) / max(patients_total, 1)
    series_ratio = series_unusable / max(series_total, 1)
    degraded_ratio = series_degraded / max(series_total, 1)
    limits = {{
        "patients_total": patients_total,
        "series_total": series_total,
        "patients_filled": len(failures),
        "patient_ratio": patient_ratio,
        "patient_ratio_limit": MAX_FALLBACK_PATIENT_RATIO,
        "series_failed": len(series_failures),
        "series_dropped_at_tag_parse": series_counts["dropped_at_tag_parse"],
        "series_unusable": series_unusable,
        "series_ratio": series_ratio,
        "series_ratio_limit": MAX_FALLBACK_SERIES_RATIO,
        "series_degraded": series_degraded,
        "degraded_ratio": degraded_ratio,
        "degraded_ratio_limit": MAX_DEGRADED_SERIES_RATIO,
        "series_counts": series_counts,
    }}
    log(f"fallback limits: {{json.dumps(limits, ensure_ascii=False)}}")

    report = {{
        "patients_total": patients_total,
        "patients_filled_with_prior": len(failures),
        "series_failures": len(series_failures),
        "limits": limits,
        "tag_parse": tag_report,
        "failures": failures[:50],
        "series_failure_examples": series_failures[:50],
        "partial_series_examples": partial_examples,
        "limitation": (
            "隠しテストの実行ログは API から取得できない。この報告は Notebook の "
            "出力としてしか残らず、補完した人数を外部から独立に確認する手段はない"
        ),
    }}
    Path("fallback_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"fallback report: {{json.dumps({{k: v for k, v in report.items() if not isinstance(v, list)}}, ensure_ascii=False)}}")
    if failures:
        log(f"**{{len(failures)}} 人を事前分布で補完した。** 予測としては劣るので記録に残すこと")
    if patient_ratio > MAX_FALLBACK_PATIENT_RATIO:
        raise RuntimeError(
            f"事前分布で補完した患者が多すぎます: {{len(failures)}}/{{patients_total}} "
            f"({{patient_ratio:.4f}} > {{MAX_FALLBACK_PATIENT_RATIO}})。"
            "定数予測を E06 の結果として提出しないため停止します"
        )
    if series_ratio > MAX_FALLBACK_SERIES_RATIO:
        raise RuntimeError(
            f"使えなかった系列が多すぎます: {{series_unusable}}/{{series_total}} "
            f"({{series_ratio:.4f}} > {{MAX_FALLBACK_SERIES_RATIO}})"
            "（推論失敗 + タグ解析で全行が落ちた系列）"
        )
    if degraded_ratio > MAX_DEGRADED_SERIES_RATIO:
        raise RuntimeError(
            f"スライスが欠けた系列が多すぎます: {{series_degraded}}/{{series_total}} "
            f"({{degraded_ratio:.4f}} > {{MAX_DEGRADED_SERIES_RATIO}})。"
            "欠落したまま推論した系列が想定を超えています"
        )

    set_stage("write_submission")
    frame.to_csv("submission.csv", index=False)
    log("wrote submission.csv")


set_stage("resolve_root")
root = resolve_competition_root()
log(f"competition root: {{root}}")
if MODE == "parity":
    run_parity(root)
else:
    run_submit(root)
set_stage("done")
log("done")
'''


def write_model_dataset(
    output: Path, *, expected: dict[str, str], run_id: str, store: RunStore | None = None
) -> dict[str, str]:
    """チェックポイントを Kaggle Dataset 用ディレクトリへ複製し、ハッシュを照合する。

    Dataset 側のファイル名は保存場所によらず `<run_id>_fold<N>.pt` に揃える
    （`checkpoint_dataset_name`）。新規 run では RunStore の封印済みファイルを
    正本として複製する（レビュー指摘 P2-1）。
    """
    output.mkdir(parents=True, exist_ok=True)
    shas: dict[str, str] = {}
    for path in checkpoint_paths(run_id, store=store):
        name = checkpoint_dataset_name(run_id, path)
        shutil.copy2(path, output / name)
        actual = file_sha256(output / name)
        if actual != expected[name]:
            raise ValueError(f"複製が監査記録と一致しません: {name}")
        shas[name] = actual
    write_dataset_metadata(
        output,
        DatasetSpec(
            MODEL_DATASET,
            f"Kumite RSNA Abdomen 066 Models {run_id}",
            ("unknown",),
        ),
    )
    return shas


def verify_checkpoints_load_locally(
    cfg: RecipeConfig, *, run_id: str | None = None, store: RunStore | None = None
) -> dict[str, Any]:
    """Notebook へ投げる前に、ローカルで同じ構造へロードできることを確かめる。

    **これを怠って Kaggle で 1 回落とした。** チェックポイントは辞書なのに、
    その全体を `load_state_dict` へ渡す Notebook を生成していた。ローカルで
    1 回試せば push の前に気づけた。

    検証規則は Notebook・再推論と共通の `check_checkpoint_payload` を使う
    （レビュー指摘 P2-1）。
    """
    import torch
    from models import TraumaModel

    target_run = cfg.recipe if run_id is None else run_id
    checked: list[str] = []
    formats: list[str] = []
    for fold, path in enumerate(checkpoint_paths(target_run, store=store)):
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        form = check_checkpoint_payload(
            state,
            label=path.name,
            fold=fold,
            run_id=target_run,
            recipe_name=cfg.recipe,
            expected={
                "backbone": cfg.backbone,
                "pool_mode": cfg.pool_mode,
                "num_slices": cfg.num_slices,
                "image_size": cfg.image_size,
            },
        )
        model = TraumaModel(backbone=cfg.backbone, pool_mode=cfg.pool_mode, pretrained=False)
        result = model.load_state_dict(state["state_dict"], strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise ValueError(f"{path.name} で重みの過不足があります: {result}")
        for tensor in model.state_dict().values():
            if not torch.isfinite(tensor.float()).all():
                raise ValueError(f"{path.name} に非有限な重みがあります")
        checked.append(path.name)
        formats.append(form)
    return {"checked": checked, "formats": formats, "n_folds": len(checked)}


def notebook_spec(mode: Mode, *, enable_gpu: bool) -> NotebookSpec:
    """Notebook の仕様。GPU の有無は呼び出し側が決める。

    submit を GPU ありで投げたとき 1 時間 20 分 RUNNING のまま進まなかったため
    （parity は GPU なしで 34 秒）、切り分けのために CPU でも投げられるようにしてある。
    """
    suffix = "parity" if mode == "parity" else "submit"
    return NotebookSpec(
        kernel_id=f"{OWNER}/kumite-rsna-abdomen-066-{suffix}",
        title=f"Kumite RSNA Abdomen 066 {suffix.capitalize()}",
        competition_sources=(COMPETITION_SLUG,),
        dataset_sources=(WHEEL_DATASET, MODEL_DATASET),
        enable_gpu=enable_gpu,
        enable_internet=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("parity", "submit"), required=True)
    parser.add_argument(
        "--recipe",
        default=None,
        help="既定は最終選定記録の勝者。明示したときは選定結果との一致を検査する",
    )
    parser.add_argument(
        "--gpu",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="GPU の有無。既定は submit なら有効、parity なら無効",
    )
    args = parser.parse_args()
    enable_gpu = (args.mode == "submit") if args.gpu is None else bool(args.gpu)

    weights_run = resolve_weights_run() if args.recipe is None else str(args.recipe)
    binding = verify_selection_binding(weights_run)
    print(f"selection binding ok: {json.dumps(binding, ensure_ascii=False)}")

    cfg = RECIPES[resolve_recipe_name(weights_run)]
    spec = recipe_prep_spec(cfg)
    expected = load_expected(weights_run)
    load_report = verify_checkpoints_load_locally(cfg, run_id=weights_run)
    print(f"checkpoint load ok: {load_report['n_folds']} folds")

    dataset_dir = COMPETITION_DIR / "outputs" / "model_dataset"
    shas = write_model_dataset(dataset_dir, expected=expected, run_id=weights_run)

    source = build_inference_source(
        cfg=cfg,
        mode=args.mode,
        model_sha256s=shas,
        parity=parity_expectations(spec),
        run_id=weights_run,
    )
    spec_nb = notebook_spec(args.mode, enable_gpu=enable_gpu)
    out_dir = COMPETITION_DIR / "notebooks" / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    write_notebook(out_dir, source, spec_nb)
    print(f"notebook: {out_dir}")
    print(f"model dataset: {dataset_dir}")
    print(f"gpu: {enable_gpu}")


if __name__ == "__main__":
    main()
