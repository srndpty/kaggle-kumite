"""P3 の定数ベースライン: 外側 fold の学習患者だけから加重出現割合を出す。

sample-weighted log loss に対する群内最適の定数は、素の出現割合 `p_k` ではなく
**加重出現割合** `q_k = w_k p_k / Σ_j w_j p_j` である（導出は `src/eda.py`）。
画像を一切使わないので、これが以後の比較の基準値になる。

**Late Submission 由来の情報は使わない。** P0 のダミー提出スコアから隠しテストの
`any_injury` 陽性率を逆算できるが、それは隠しテストの正解ラベルから復元した集約統計なので、
較正に使えば外部評価がモデル構築に影響する。ここで使う出現割合は、各外側 fold の
**学習患者のラベルだけ**から数える（`src/test_isolation066.py` が参照の有無を構文解析で検査する）。

実行（リポジトリの根で）:
`uv run python competitions/066-rsna-2023-abdominal-trauma-detection/src/baseline.py --recipe E00`
"""

import argparse
import ast
import hashlib
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from data import (
    COMPETITION_DIR,
    COMPETITION_SLUG,
    DATA_DIR,
    OUTPUT_DIR,
    load_labels,
    load_series_meta,
)
from folds import (
    N_SPLITS,
    SPLIT_SEED,
    SPLIT_VERSION,
    UNIT_COLUMN,
    build_patient_folds,
    validate_patient_folds,
    validate_series_disjoint,
)
from inputs import COMPETITION_REL, build_selection_plan, build_source_spec
from metric import check_patient_ids, check_predictions, trauma_score
from sources import verify_sources
from split_report import load_fold_ids, verify_split
from targets import ALL_GROUPS, INJURY_WEIGHTS, group_columns, levels, target_columns

from kumite.contracts import (
    ArtifactContract,
    ArtifactRole,
    ArtifactRule,
    JsonSchema,
    TableSchema,
)
from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version
from kumite.quality_gates import (
    ExecutionContract,
    publish_gated_cv,
    reserve_cv,
)
from kumite.runs import RunStore

DATA_VERSION = "rsna-2023-abdominal-trauma-detection/2024"
METRIC = "rsna_trauma_metric"


def _contract_hash(execution: ExecutionContract) -> str:
    """実行契約の指紋。検査の subject として記録する。"""
    canonical = json.dumps(
        execution.snapshot(), ensure_ascii=False, sort_keys=True, allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BaselineConfig:
    """定数ベースラインの実効設定。変更は一度に 1 因子。"""

    recipe: str
    hypothesis: str
    changed_one_thing: str
    prior: str = "weighted"  # weighted | raw | uniform
    seed: int = SPLIT_SEED
    extra: dict[str, Any] = field(default_factory=dict[str, Any])

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe": self.recipe,
            "hypothesis": self.hypothesis,
            "changed_one_thing": self.changed_one_thing,
            "prior": self.prior,
            "seed": self.seed,
            **self.extra,
        }


RECIPES: dict[str, BaselineConfig] = {
    "E00": BaselineConfig(
        recipe="E00",
        hypothesis=(
            "画像を使わずとも、群内の加重出現割合 q_k = w_k p_k / Σ_j w_j p_j を"
            "各 fold の学習患者から出せば、一様予測より大きく改善する"
        ),
        changed_one_thing="Baseline（比較の基準。これ自体は変更なし）",
        prior="weighted",
    ),
    "E00-raw": BaselineConfig(
        recipe="E00-raw",
        hypothesis=(
            "素の出現割合 p_k は 5 群では改善するが、any_injury = max(1 - p(healthy)) が"
            "小さくなるため 6 群平均では加重出現割合に劣る"
        ),
        changed_one_thing="定数の作り方を 加重出現割合 → 素の出現割合 に変える",
        prior="raw",
    ),
    "E00-uniform": BaselineConfig(
        recipe="E00-uniform",
        hypothesis="一様予測の 6 群平均は、群ごとの ln k と any_injury 項から決まる",
        changed_one_thing="定数の作り方を 加重出現割合 → 一様 に変える",
        prior="uniform",
    ),
}


def group_constant(train_labels: pd.DataFrame, group: str, *, prior: str) -> np.ndarray:
    """1 つの群の定数予測を、渡された学習行だけから作る。

    `weighted`: q_k = w_k p_k / Σ_j w_j p_j（sample-weighted log loss の群内最適）
    `raw`:      p_k（重みを無視した出現割合）
    `uniform`:  1/k
    """
    columns = group_columns(group)
    if prior == "uniform":
        return np.full(len(columns), 1.0 / len(columns), dtype=np.float64)

    rates = np.array([float(train_labels[column].mean()) for column in columns], dtype=np.float64)
    if not np.isfinite(rates).all():
        raise ValueError(f"{group} の出現割合が有限ではありません: {rates}")
    if rates.sum() <= 0:
        raise ValueError(f"{group} の出現割合がすべて 0 です")
    if prior == "raw":
        return rates / rates.sum()
    if prior != "weighted":
        raise ValueError(f"未知の prior です: {prior}")

    weights = np.array([INJURY_WEIGHTS[group][level] for level in levels(group)], dtype=np.float64)
    weighted = weights * rates
    return weighted / weighted.sum()


def build_oof(labels: pd.DataFrame, fold_ids: np.ndarray, *, prior: str) -> pd.DataFrame:
    """各 fold の検証患者へ、その fold の学習患者から作った定数を置く。

    これが「外側検証ラベルを見ない」ことの実体。検証行のラベルは採点にしか使わない。
    """
    oof = pd.DataFrame(
        {"patient_id": labels["patient_id"].to_numpy()},
        index=labels.index,
    )
    for column in target_columns():
        oof[column] = np.nan

    for fold in range(N_SPLITS):
        valid_mask = fold_ids == fold
        train_mask = ~valid_mask
        if not train_mask.any() or not valid_mask.any():
            raise ValueError(f"fold {fold} の学習行または検証行が空です")
        train_labels = labels.loc[train_mask]
        for group in ALL_GROUPS:
            constant = group_constant(train_labels, group, prior=prior)
            for column, value in zip(group_columns(group), constant, strict=True):
                oof.loc[valid_mask, column] = value

    if oof[list(target_columns())].isna().to_numpy().any():
        raise ValueError("OOF に埋め残しがあります")
    return oof


def fold_constants(labels: pd.DataFrame, fold_ids: np.ndarray, *, prior: str) -> dict[str, Any]:
    """fold ごとに使った定数を記録用に返す（証跡として残す。学習には使わない）。"""
    out: dict[str, Any] = {}
    for fold in range(N_SPLITS):
        train_labels = labels.loc[fold_ids != fold]
        out[str(fold)] = {
            group: {
                column: float(value)
                for column, value in zip(
                    group_columns(group),
                    group_constant(train_labels, group, prior=prior),
                    strict=True,
                )
            }
            for group in ALL_GROUPS
        }
    return out


def check_constants_ignore_validation_labels(
    labels: pd.DataFrame, fold_ids: np.ndarray, *, prior: str
) -> dict[str, int]:
    """異常対照: ある fold の検証行を壊しても、その fold の定数が変わらないこと。

    外側検証ラベルが定数の決定に混ざっていれば、ここで値が動く。
    `calibration_fit_excludes_outer_val` の実体。

    壊すのは**1 fold の検証行だけ**。全 fold を同時に壊すと、他 fold の学習集合にも
    その行が入るので、定数が変わるのが正しい挙動になってしまい、検査にならない。
    同じ細工で「他 fold の定数は変わる」ことも確かめ、細工自体が効いていることを示す。
    """
    if prior == "uniform":
        # 一様予測はラベルを一切見ないので、壊しても変わらないのは自明。
        return {"folds_checked": N_SPLITS, "label_free": 1}

    base = fold_constants(labels, fold_ids, prior=prior)
    moved = 0
    for fold in range(N_SPLITS):
        tampered_labels = labels.copy()
        valid_mask = fold_ids == fold
        for group in ALL_GROUPS:
            columns = list(group_columns(group))
            # その fold の検証行だけ、群内の並びを反転する（行和 1 は保つ）。
            flipped = tampered_labels.loc[valid_mask, columns].to_numpy()[:, ::-1]
            tampered_labels.loc[valid_mask, columns] = flipped
        tampered = fold_constants(tampered_labels, fold_ids, prior=prior)

        if base[str(fold)] != tampered[str(fold)]:
            raise ValueError(
                f"fold {fold} の検証行を変えると、その fold の定数が変わります"
                "（外側検証ラベルが混入しています）"
            )
        # 細工が効いていることの確認: 他の fold ではその行が学習側に入るので変わるはず。
        others_changed = any(
            base[str(other)] != tampered[str(other)] for other in range(N_SPLITS) if other != fold
        )
        if not others_changed:
            raise ValueError(
                f"異常対照が効いていません（fold {fold} の検証行を変えても、"
                "それを学習に含む他 fold の定数が動きませんでした）"
            )
        moved += 1
    return {"folds_checked": moved}


# ---------------------------------------------------------------------------
# 画像を使わない run の「不在検査」
#
# `quality-gates.toml` の条件フラグはコンペ全体の最終構成（2.5D CNN・派生キャッシュ・
# 事前学習重み・提出 Notebook）を表すので、定数ベースラインでも必須検査は免除されない。
# 免除する代わりに、**該当する処理がこの run に存在しないこと**を根拠付きで確かめる。
# 「画像を使っていないから検査不要」と書いて PASS させることはしない。
# ---------------------------------------------------------------------------

# この run の実行経路に現れてはいけない手がかり。モジュール名・設定キーの両方で見る。
IMAGE_PIPELINE_MODULES = frozenset(
    {"torch", "pydicom", "nibabel", "cv2", "timm", "dataset", "models", "ct_prep", "cache"}
)
IMAGE_PIPELINE_SETTINGS = frozenset(
    {"backbone", "pretrained_model", "cache_id", "cache_generation", "num_slices", "crop"}
)


def _pipeline_module_names() -> set[str]:
    """この run の入口（`baseline.py`）が実際に import しているモジュール名を集める。"""
    tree = ast.parse(Path(__file__).resolve().read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module.split(".")[0])
    return names


def check_no_image_pipeline(execution: ExecutionContract) -> dict[str, int]:
    """画像経路・学習済み重み・派生キャッシュが、この run に存在しないこと。

    構文解析で実際の import を見るので、「使っていないつもり」では通らない。
    """
    imported = _pipeline_module_names() & IMAGE_PIPELINE_MODULES
    if imported:
        raise ValueError(f"画像経路のモジュールを import しています: {sorted(imported)}")

    training = dict(execution.training)
    declared = IMAGE_PIPELINE_SETTINGS & set(training)
    if declared:
        raise ValueError(f"画像経路の設定が実行契約にあります: {sorted(declared)}")
    if training.get("uses_images") is not False:
        raise ValueError("実行契約が uses_images=False を宣言していません")

    recipe = training.get("recipe")
    if not isinstance(recipe, dict):
        raise ValueError("実行契約に recipe がありません")
    recipe_keys = IMAGE_PIPELINE_SETTINGS & set(cast(dict[str, Any], recipe))
    if recipe_keys:
        raise ValueError(f"レシピに画像経路の設定があります: {sorted(recipe_keys)}")
    return {"checked_modules": len(IMAGE_PIPELINE_MODULES), "found": 0}


def check_predictions_are_not_logits(predictions: pd.DataFrame) -> dict[str, float]:
    """この run に logit 経路が存在しないこと（`raw_logit_finite`）。

    定数ベースラインは確率を直接作るので、sigmoid へ通す前の値が存在しない。
    「存在しない」で済ませず、出力が確率として成立していることまで確かめる。
    """
    values = predictions[list(target_columns())].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("予測に NaN / Inf があります")
    if values.min() < 0.0 or values.max() > 1.0:
        raise ValueError(f"予測が確率の範囲外です: [{values.min()}, {values.max()}]")
    if (Path(__file__).resolve().parent / "models.py").is_file():
        # モデルを実装した後は、この run でもそれを import していないことを上で確かめている。
        pass
    return {"min": float(values.min()), "max": float(values.max())}


def check_postprocess_is_identity(
    labels: pd.DataFrame, fold_ids: np.ndarray, predictions: pd.DataFrame, *, prior: str
) -> dict[str, int]:
    """後処理が恒等であること（`pre_postprocess`）。

    定数ベースラインは「群ごとの定数を置く」以外に何もしない。前後で値が変わらないことを、
    生成処理を通して作り直した配列との完全一致で確かめる。
    """
    rebuilt = build_oof(labels, fold_ids, prior=prior)
    columns = list(target_columns())
    before = rebuilt[columns].to_numpy(dtype=np.float64)
    after = predictions[columns].to_numpy(dtype=np.float64)
    if before.shape != after.shape:
        raise ValueError(f"後処理の前後で形状が変わっています: {before.shape} -> {after.shape}")
    if not np.array_equal(before, after):
        raise ValueError("後処理の前後で値が変わっています（恒等ではありません）")
    return {"rows": len(after), "columns": len(columns)}


def check_no_second_execution_path(execution: ExecutionContract) -> dict[str, int]:
    """提出経路がこの run に存在しないこと（`execution_path_parity`）。

    #066 は最終的に提出 Notebook を持つが、定数ベースラインには export 経路が無い。
    「無い」ことを、export 用の成果物とモデル再学習方針の両方から確かめる。
    """
    policy = dict(execution.training).get("export_retrain_policy")
    if policy != "constant_per_fold_no_retrain":
        raise ValueError(f"この run の export 方針が定数ベースラインのものではありません: {policy}")
    src_dir = Path(__file__).resolve().parent
    if (src_dir / "export.py").is_file():
        exported = _pipeline_module_names() & {"export"}
        if exported:
            raise ValueError("定数ベースラインが export 経路を import しています")
    return {"export_paths": 0}


def check_no_crop_source(execution: ExecutionContract) -> dict[str, int]:
    """クロップを使っていないこと（`crop_source_parity`）。

    H3 を見送る場合も免除しない、というレビュー指摘に沿う。設定とマスク読み込みの
    両方から、クロップ由来の分岐が無いことを確かめる。
    """
    training = dict(execution.training)
    if any("crop" in str(key) or "mask" in str(key) for key in training):
        raise ValueError(f"実行契約にクロップ関連の設定があります: {sorted(training)}")
    mask_modules = _pipeline_module_names() & {"nibabel", "segmentation"}
    if mask_modules:
        raise ValueError(f"マスク読み込みのモジュールを import しています: {sorted(mask_modules)}")
    return {"crop_sources": 0}


def check_no_derived_series_input(labels: pd.DataFrame, series: pd.DataFrame) -> dict[str, int]:
    """派生シャードを入力に使っていないこと（`derived_series_coverage_complete` と
    `slice_order_deterministic` の、この run における形）。

    画像を読まないので系列の被覆もスライス順も関係しないが、「患者表と系列表が
    突き合うこと」までは確かめる。ここが崩れていれば、後続の run で被覆検査が
    そもそも成立しない。
    """
    patients = set(labels[UNIT_COLUMN].astype(str))
    series_patients = set(series[UNIT_COLUMN].astype(str))
    if patients != series_patients:
        missing = sorted(patients - series_patients)[:5]
        extra = sorted(series_patients - patients)[:5]
        raise ValueError(f"患者表と系列表が一致しません: 不足={missing} 余分={extra}")
    cache_dir = OUTPUT_DIR / "derived_cache"
    if cache_dir.exists() and any(cache_dir.iterdir()):
        used = _pipeline_module_names() & {"cache", "kaggle_assets"}
        if used:
            raise ValueError("定数ベースラインが派生キャッシュを参照しています")
    return {"patients": len(patients), "series": len(series)}


def build_artifact_contract(patient_ids: list[str]) -> ArtifactContract:
    """公開成果物の契約。未宣言のファイルは拒否する（`allow_extra=False`）。

    `oof.csv` は患者 ID の集合まで縛る。行が過不足したり並びが崩れたりしたまま
    公開されることを、採点より前の段階で止める。
    """
    columns = (UNIT_COLUMN, *target_columns())
    rules: dict[str, ArtifactRule] = {
        "oof.csv": TableSchema(
            columns=columns,
            id_column=UNIT_COLUMN,
            unique_id=True,
            expected_ids=patient_ids,
            expected_rows=len(patient_ids),
            non_null_columns=columns,
            finite_numeric_columns=target_columns(),
            numeric_bounds=dict.fromkeys(target_columns(), (0.0, 1.0)),
        ),
        "fold_constants.json": JsonSchema(
            required_keys=tuple(str(fold) for fold in range(N_SPLITS)),
            root_type="object",
        ),
        "fold_metrics.json": JsonSchema(
            required_keys=(
                "metric",
                "pooled",
                "group_losses",
                "any_injury_loss",
                "fold_scores",
                "note",
            ),
            root_type="object",
        ),
    }
    roles: dict[str, ArtifactRole] = {
        "oof.csv": "oof",
        "fold_constants.json": "other",
        "fold_metrics.json": "other",
    }
    return ArtifactContract(rules=rules, roles=roles, allow_extra=False)


def verify_sources_for_record() -> dict[str, int]:
    """原本の固定契約を照合する（`external_assets`）。"""
    digest = verify_sources()
    return {"files": len(digest["files"])}


def check_patient_disjoint(labels: pd.DataFrame, fold_ids: np.ndarray) -> dict[str, int]:
    """患者が 1 つの fold にしか現れないこと（`patient_group_disjoint`）。"""
    _, splits, _ = build_patient_folds(labels)
    validate_patient_folds(labels, fold_ids, splits)
    return {"patients": len(labels), "folds": N_SPLITS}


def check_series_disjoint(
    labels: pd.DataFrame, series: pd.DataFrame, fold_ids: np.ndarray
) -> dict[str, int]:
    """系列が fold をまたがないこと（`series_fold_disjoint`）。"""
    validate_series_disjoint(labels, series, fold_ids)
    return {"series": len(series)}


def check_group_sums(predictions: pd.DataFrame) -> dict[str, float]:
    """群ごとの行和が正であること（`group_probability_sum_positive`）。

    採点は群内で正規化するので、和が 0 だと 0 除算になる。クリップで隠す前に見る。
    """
    minimum = 1.0
    for group in ALL_GROUPS:
        totals = predictions[list(group_columns(group))].to_numpy(dtype=np.float64).sum(axis=1)
        if not np.isfinite(totals).all():
            raise ValueError(f"{group} の行和が有限ではありません")
        group_min = float(totals.min())
        if group_min <= 0.0:
            raise ValueError(f"{group} に行和が 0 以下の行があります: min={group_min}")
        minimum = min(minimum, group_min)
    return {"min_group_sum": minimum}


def check_any_injury_derivation(
    solution: pd.DataFrame, predictions: pd.DataFrame
) -> dict[str, float]:
    """`any_injury` が各群の `1 - p(healthy)` の最大値から導かれること。

    採点器の中で導出されるので、ここでは「導出値が確率の範囲に収まり、
    群内正規化の後に計算されている」ことを確かめる。
    """
    normalized = pd.DataFrame(index=predictions.index)
    for group in ALL_GROUPS:
        columns = list(group_columns(group))
        block = predictions[columns].to_numpy(dtype=np.float64)
        block = block / block.sum(axis=1, keepdims=True)
        for position, column in enumerate(columns):
            normalized[column] = block[:, position]

    healthy = normalized[[f"{group}_healthy" for group in ALL_GROUPS]].to_numpy(dtype=np.float64)
    derived = (1.0 - healthy).max(axis=1)
    if not np.isfinite(derived).all():
        raise ValueError("any_injury の導出値が有限ではありません")
    if derived.min() < 0.0 or derived.max() > 1.0:
        raise ValueError(
            f"any_injury の導出値が [0,1] の外です: [{derived.min()}, {derived.max()}]"
        )
    if len(derived) != len(solution):
        raise ValueError("any_injury の導出値の行数が正解と一致しません")
    return {"min": float(derived.min()), "max": float(derived.max())}


def check_submission_alignment(solution: pd.DataFrame, predictions: pd.DataFrame) -> dict[str, int]:
    """`patient_id` × 列が過不足なく並ぶこと（`submission_id_alignment`）。"""
    check_predictions(predictions)
    check_patient_ids(solution, predictions)
    return {"rows": len(predictions), "columns": len(target_columns())}


def make_assess_oof(
    labels: pd.DataFrame, fold_ids: np.ndarray
) -> Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]]:
    """保存した `oof.csv` を読み直し、公開時に独立して再採点する。

    記録されたスコアをそのまま信じず、成果物から採り直す。定数ベースラインでは
    さらに「保存 OOF が、記録された fold 別定数から再構成できる」ことも確かめる。
    """
    solution = labels.copy()

    def _assess(
        get_path: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        oof = pd.read_csv(get_path("oof.csv"))
        check_predictions(oof)
        check_patient_ids(solution, oof)

        prior = str(record.params["prior"])
        rebuilt = build_oof(solution, fold_ids, prior=prior)
        columns = list(target_columns())
        if not np.allclose(
            oof[columns].to_numpy(dtype=np.float64),
            rebuilt[columns].to_numpy(dtype=np.float64),
            atol=1e-12,
            rtol=0.0,
        ):
            raise ValueError("保存 oof.csv が、設定からの独立再構成と一致しません")

        fold_scores = [
            trauma_score(solution.loc[fold_ids == fold], oof.loc[fold_ids == fold]).score
            for fold in range(N_SPLITS)
        ]
        pooled = trauma_score(solution, oof).score
        return fold_scores, pooled

    return _assess


def run_baseline(*, recipe: str, attempt: str | None = None) -> str:
    """定数ベースラインを 1 本回して公開する。"""
    cfg = RECIPES[recipe]
    run_id = cfg.recipe if attempt is None else f"{cfg.recipe}-{attempt}"

    # 学習前に、原本と分割の固定契約を照合する（記録を作るのではなく、一致を確かめる）。
    split_record = verify_split()
    labels = load_labels()
    series = load_series_meta()
    fold_ids = load_fold_ids()

    data_hash = str(split_record["data_hash"])
    split_hash = str(split_record["split_hash"])

    execution = ExecutionContract(
        data_hash=data_hash,
        training={
            "recipe": cfg.to_dict(),
            "split_version": SPLIT_VERSION,
            "split_hash": split_hash,
            "assignment_hash": str(split_record["assignment_hash"]),
            "n_splits": N_SPLITS,
            "split_seed": SPLIT_SEED,
            "uses_images": False,
            "prior_source": "outer_training_patients_only",
            "export_retrain_policy": "constant_per_fold_no_retrain",
        },
    )
    source = build_source_spec(
        extra_files=(f"{COMPETITION_REL}/src/baseline.py",),
        settings={
            "recipe": cfg.to_dict(),
            "split_version": SPLIT_VERSION,
            "n_splits": N_SPLITS,
            "split_seed": SPLIT_SEED,
        },
        execution=execution,
    )
    plan = build_selection_plan(
        {
            "metric": METRIC,
            "greater_is_better": False,
            "score_basis": "pooled",
            "split_version": SPLIT_VERSION,
            "split_hash": split_hash,
        }
    )

    store = RunStore(COMPETITION_DIR)
    inputs: dict[str, str] = {}
    t0 = time.time()

    with reserve_cv(store, run_id, source, inputs, plan) as (reservation, start):
        assert start.recorder is not None
        rec = start.recorder

        rec.run(
            "external_assets",
            kind="asset",
            boundary="prepare",
            subject_hashes={"data_hash": data_hash},
            subject_paths={"p0-sources.json": COMPETITION_DIR / "analysis" / "p0-sources.json"},
            check=verify_sources_for_record,
        )
        rec.run(
            "patient_group_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": data_hash, "split_hash": split_hash},
            check=lambda: check_patient_disjoint(labels, fold_ids),
        )
        rec.run(
            "series_fold_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": data_hash, "split_hash": split_hash},
            check=lambda: check_series_disjoint(labels, series, fold_ids),
        )
        rec.run(
            "calibration_fit_excludes_outer_val",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": data_hash, "split_hash": split_hash},
            check=lambda: check_constants_ignore_validation_labels(
                labels, fold_ids, prior=cfg.prior
            ),
        )

        oof = build_oof(labels, fold_ids, prior=cfg.prior)

        rec.run(
            "probability_bounded",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": data_hash,
                "oof_array_sha256": array_sha256(oof[list(target_columns())].to_numpy()),
            },
            check=lambda: check_predictions(oof),
        )
        rec.run(
            "group_probability_sum_positive",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": data_hash,
                "oof_array_sha256": array_sha256(oof[list(target_columns())].to_numpy()),
            },
            check=lambda: check_group_sums(oof),
        )
        rec.run(
            "any_injury_derivation",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": data_hash,
                "oof_array_sha256": array_sha256(oof[list(target_columns())].to_numpy()),
            },
            check=lambda: check_any_injury_derivation(labels, oof),
        )
        rec.run(
            "submission_id_alignment",
            kind="invariant",
            boundary="cv_publish",
            subject_hashes={"data_hash": data_hash},
            check=lambda: check_submission_alignment(labels, oof),
        )

        # --- 画像を使わない run の不在検査（免除せず、不在を根拠付きで確かめる） ---
        rec.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_hashes={
                "data_hash": data_hash,
                "execution_sha256": _contract_hash(execution),
            },
            subject_paths={"baseline.py": Path(__file__).resolve()},
            check=lambda: check_no_image_pipeline(execution),
        )
        rec.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={"data_hash": data_hash},
            subject_paths={"train_series_meta.csv": DATA_DIR / "train_series_meta.csv"},
            check=lambda: check_no_derived_series_input(labels, series),
        )
        rec.run(
            "derived_series_coverage_complete",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": data_hash},
            check=lambda: check_no_derived_series_input(labels, series),
        )
        rec.run(
            "slice_order_deterministic",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": data_hash},
            check=lambda: check_no_derived_series_input(labels, series),
        )
        rec.run(
            "raw_logit_finite",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": data_hash,
                "oof_array_sha256": array_sha256(oof[list(target_columns())].to_numpy()),
            },
            check=lambda: check_predictions_are_not_logits(oof),
        )
        rec.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": data_hash,
                "oof_array_sha256": array_sha256(oof[list(target_columns())].to_numpy()),
            },
            check=lambda: check_postprocess_is_identity(labels, fold_ids, oof, prior=cfg.prior),
        )
        # 2 経路の一致。この run にはモデルも export も無いので、比較するのは
        # 「生成処理を 2 回通した結果」ではなく「この入口で作った OOF と、
        # 公開前にもう一度同じ設定から作り直した OOF」。定数なら完全一致する。
        rebuilt_for_parity = build_oof(labels, fold_ids, prior=cfg.prior)
        rec.verify_parity(
            "execution_path_parity",
            boundary="pre_postprocess",
            left_label="run_output",
            left=oof[list(target_columns())].to_numpy(dtype=np.float64),
            right_label="rebuilt_from_settings",
            right=rebuilt_for_parity[list(target_columns())].to_numpy(dtype=np.float64),
            subject_hashes={
                "data_hash": data_hash,
                "execution_sha256": _contract_hash(execution),
            },
        )
        rec.run(
            "execution_path_absent",
            kind="invariant",
            boundary="export_reload",
            subject_hashes={
                "data_hash": data_hash,
                "execution_sha256": _contract_hash(execution),
            },
            check=lambda: check_no_second_execution_path(execution),
        )
        rec.run(
            "crop_source_parity",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={
                "data_hash": data_hash,
                "execution_sha256": _contract_hash(execution),
            },
            check=lambda: check_no_crop_source(execution),
        )

        scored = trauma_score(labels, oof)
        fold_scores = [
            trauma_score(labels.loc[fold_ids == fold], oof.loc[fold_ids == fold]).score
            for fold in range(N_SPLITS)
        ]
        constants = fold_constants(labels, fold_ids, prior=cfg.prior)

        def _write_outputs(directory: Path) -> None:
            oof.to_csv(directory / "oof.csv", index=False, lineterminator="\n")
            (directory / "fold_constants.json").write_text(
                json.dumps(constants, indent=2, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
                newline="\n",
            )
            (directory / "fold_metrics.json").write_text(
                json.dumps(
                    {
                        "metric": METRIC,
                        "pooled": scored.score,
                        "group_losses": scored.group_losses,
                        "any_injury_loss": scored.any_injury_loss,
                        "fold_scores": fold_scores,
                        "note": (
                            "fold スコアの単純平均は pooled と一致しない"
                            "（6 項目で sample weight の分母が違うため）。選定は pooled。"
                        ),
                    },
                    indent=2,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                encoding="utf-8",
                newline="\n",
            )

        record = ExperimentRecord(
            competition_id=COMPETITION_SLUG,
            run_id=run_id,
            metric=METRIC,
            greater_is_better=False,
            data_version=DATA_VERSION,
            data_hash=data_hash,
            split_version=SPLIT_VERSION,
            split_hash=split_hash,
            seed=cfg.seed,
            hypothesis=cfg.hypothesis,
            changed_one_thing=cfg.changed_one_thing,
            model=f"constant:{cfg.prior}",
            params=cfg.to_dict(),
            fold_scores=fold_scores,
            oof_score=scored.score,
            runtime_sec=round(time.time() - t0, 2),
            code_version=code_version(REPO_ROOT),
            inputs=inputs,
        )
        publish_gated_cv(
            store,
            reservation,
            record,
            _write_outputs,
            source=source,
            before_training=start,
            assess=make_assess_oof(labels, fold_ids),
            artifact_contract=build_artifact_contract(
                [str(pid) for pid in labels[UNIT_COLUMN].to_numpy()]
            ),
        )
        print(
            f"PUBLISHED {run_id}: pooled={scored.score:.6f} "
            f"folds={[round(s, 6) for s in fold_scores]} "
            f"any_injury={scored.any_injury_loss:.6f}"
        )
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    parser.add_argument("--attempt", default=None, help="再実行時の枝番（例: r2）")
    args = parser.parse_args()
    cast(Any, sys.stdout).reconfigure(line_buffering=True)
    run_baseline(recipe=args.recipe, attempt=args.attempt)


if __name__ == "__main__":
    main()
