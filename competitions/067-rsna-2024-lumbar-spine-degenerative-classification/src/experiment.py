"""#067 の CV 実行、OOF 再採点、E03 のベース選定と最終選定の入口。

uv run python experiment.py cv --recipe E00 [--attempt r2]
uv run python experiment.py base          # E00〜E02 から E03・E04 のベースを決めて記録する
uv run python experiment.py select [--phase p6]  # 事前計画の全候補から勝者を選んで記録する
"""

import argparse
import hashlib
import json
import tomllib
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from artifacts import MODELS, OOF, RAW, contract
from cache import Volumes, load
from cv import Ablation, Recipe, Result, check_validation, gt_spinal_world, run_crop, run_whole
from folds import N_FOLDS, SPLIT_VERSION, check_study_disjoint
from inputs import Inputs, audit_input
from labels import Labels
from metric import score, validate_predictions
from nets import WEIGHTS_NAME, WEIGHTS_SHA
from pipeline import (
    CROP_TRAINING,
    LOCALIZER_TRAINING,
    SEED,
    WHOLE_DEPTH,
    WHOLE_TRAINING,
    Tracking,
    finalize,
)

from kumite.experiments import ExperimentRecord
from kumite.provenance import code_version, file_sha256
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
METRIC = "RSNA 2024 weighted log loss"
WEIGHTS = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS_NAME
BASE_FILE = ROOT / "base-selection.json"
BASE_CANDIDATES = ("E00", "E01", "E02")
BASE_TOLERANCE = 0.003
PLANS = {
    "p4": ("selection.toml", "selection.json"),
    "p6": ("selection-p6.toml", "selection-p6.json"),
}
SOURCES = (
    "artifacts", "cache", "cv", "dicom_io", "experiment", "folds", "inputs",
    "labels", "metric", "nets", "pipeline", "routing",
)  # fmt: skip
WHOLE_RECIPES = {
    "E00": Recipe("whole", "routed", weighted_loss=False, reweight=False),
    "E01": Recipe("whole", "routed", weighted_loss=False, reweight=True, parent="E00"),
    "E02": Recipe("whole", "routed", weighted_loss=True, reweight=False),
}
HYPOTHESES = {
    "E00": "条件群ごとの対応シリーズ全体を 2.5D CNN に入れ、交差エントロピーで学習する",
    "E01": "E00 と同じ予測に、指標の重みによる補正 p ∝ w·q をかけると OOF が下がる",
    "E02": "重み付き交差エントロピーで学習すると、補正なしで E00 より OOF が下がる",
    "E03": "脊柱管の局所化器で椎間レベル周辺を切り出して分類すると、シリーズ全体を見るより良い",
    "E04": "E03 の切り出しを 3 種別すべてから取って入力すると、対応する種別だけより良くはならない",
    "S00": "E03 を同じコードで再実行し、同じ設定での実行間の揺れを測る",
    "S01": "foraminal・subarticular の分類器を左右で共有すると（3 位の Split LR）、S00 より良い",
    "S02": "脊柱管 severe の最大値を 1.25 倍すると（2 位の後処理）、any_severe_spinal が下がり S00 より良い",
}
P6 = {
    "S00": (Ablation(), ""),
    "S01": (Ablation(share_sides=True), ""),
    "S02": (Ablation(spinal_boost=1.25), "S00"),
}
CHANGED = {
    "E00": "Baseline",
    "E01": "推論後に p ∝ w·q の重み補正を加える（E00 の重みを再利用）",
    "E02": "損失を重み付き交差エントロピーにする",
    "E03": "入力をシリーズ全体から、局所化した椎間レベル周辺の切り出しにする",
    "E04": "切り出しの入力を対応する種別から 3 種別すべてにする",
    "S00": "E03 の再実行（P6 の対照）",
    "S01": "foraminal・subarticular の分類器を左右共有にし、右側は入力を反転する",
    "S02": "S00 の重みで再推論し、脊柱管 severe の最大値を 1.25 倍する後処理を加える",
}


# ---------------------------------------------------------------- 計画・ソース


def phase_of(name: str) -> str:
    return "p6" if name in P6 else "p4"


def selection_plan(phase: str) -> SelectionPlan:
    plan = tomllib.loads((ROOT / PLANS[phase][0]).read_text(encoding="utf-8"))
    configuration: dict[str, object] = {"metric": METRIC, "split": SPLIT_VERSION, "seed": SEED}
    if phase == "p6":
        configuration["p4_winner"] = p4_winner()
    return SelectionPlan(
        tuple(plan["candidates"]), float(plan["tolerance"]), configuration=configuration
    )


def receipt_file(phase: str) -> Path:
    return ROOT / PLANS[phase][1]


def p4_winner() -> str:
    """P6 計画（selection-p6.toml）に書いた親 run。"""
    return str(tomllib.loads((ROOT / PLANS["p6"][0]).read_text(encoding="utf-8"))["p4_winner"])


def ablation_for(name: str) -> Ablation:
    return P6[name][0] if name in P6 else Ablation()


def base_choice() -> tuple[str, str]:
    """記録済みのベース選定（E03・E04 の学習設定の出所）と、その記録の SHA-256（同じバイト列から）。"""
    data = BASE_FILE.read_bytes()
    return json.loads(data.decode("utf-8"))["choice"], hashlib.sha256(data).hexdigest()


def needs_base(name: str) -> bool:
    return name in ("E03", "E04") or name in P6


BASE_RULE = (
    f"OOF 最小値から {BASE_TOLERANCE} 以内の候補のうち {list(BASE_CANDIDATES)} の順で最初のもの"
)


def decide_base(scores: dict[str, float]) -> str:
    best = min(scores.values())
    return next(r for r in BASE_CANDIDATES if scores[r] <= best + BASE_TOLERANCE)


def check_base_document(
    document: dict[str, object], scores: dict[str, float], evidence: dict[str, str]
) -> str:
    """ベース選定の記録を、再採点した scores と現在の CV 証跡ハッシュ evidence から意味で検証する。"""
    if set(document) != {"rule", "scores", "choice", "cv_evidence_sha256"}:
        raise ValueError(f"ベース選定の記録の項目が違います: {sorted(document)}")
    if document["rule"] != BASE_RULE:
        raise ValueError("ベース選定の規則が計画と違います")
    recorded = document["scores"]
    if not isinstance(recorded, dict) or set(recorded) != set(BASE_CANDIDATES):
        raise ValueError("ベース選定の候補が計画と違います")
    for run_id in BASE_CANDIDATES:
        if abs(float(recorded[run_id]) - scores[run_id]) > 1e-12:
            raise ValueError(f"{run_id} の記録値が保存 OOF の再採点と一致しません")
    if document["cv_evidence_sha256"] != evidence:
        raise ValueError("ベース候補の CV 証跡ハッシュが記録と一致しません")
    choice = decide_base(scores)
    if document["choice"] != choice:
        raise ValueError(f"記録された choice {document['choice']} が規則の勝者 {choice} と違います")
    return choice


def base_scores(inputs: Inputs, store: RunStore) -> dict[str, float]:
    """E00〜E02 を保存 OOF から再採点する（実験記録の値とも照合する）。"""
    assess = assessor(inputs)
    scores = {}
    for run_id in BASE_CANDIDATES:
        record = store.record(run_id)
        _, overall = assess(lambda name, r=run_id: store.artifact_path(r, name), record)
        if abs(overall - record.oof_score) > 1e-12:
            raise ValueError(f"{run_id} の再採点値が記録と一致しません")
        scores[run_id] = overall
    return scores


def base_evidence(store: RunStore) -> dict[str, str]:
    return {r: file_sha256(store.artifact_path(r, "cv_evidence.json")) for r in BASE_CANDIDATES}


def verify_base(inputs: Inputs, store: RunStore) -> tuple[str, str]:
    """ベース選定の記録を再採点から検証し、(勝者, 記録の SHA-256) を返す。"""
    data = BASE_FILE.read_bytes()
    choice = check_base_document(
        json.loads(data.decode("utf-8")), base_scores(inputs, store), base_evidence(store)
    )
    return choice, hashlib.sha256(data).hexdigest()


def recipe_for(name: str) -> Recipe:
    if name in WHOLE_RECIPES:
        return WHOLE_RECIPES[name]
    if name in P6:
        return replace(recipe_for(p4_winner()), parent=P6[name][1])
    base, _ = base_choice()
    parent = WHOLE_RECIPES[base]
    return Recipe(
        "crop", "crop" if name == "E03" else "crop_all", parent.weighted_loss, parent.reweight
    )


def settings_for(name: str, inputs: Inputs) -> dict[str, object]:
    recipe = recipe_for(name)
    settings: dict[str, object] = {
        "recipe": asdict(recipe),
        "seed": SEED,
        "weights_sha256": WEIGHTS_SHA,
        "split_sha256": inputs.split_hash,
        "whole_depth": WHOLE_DEPTH,
        "training": {
            "whole": asdict(WHOLE_TRAINING),
            "crop": asdict(CROP_TRAINING),
            "localizer": asdict(LOCALIZER_TRAINING),
        },
    }
    if needs_base(name):
        base, digest = base_choice()
        settings["base"] = {"run": base, "selection_sha256": digest}
    if name in P6:
        settings["ablation"] = asdict(ablation_for(name))
        settings["p4_winner"] = {
            "run": p4_winner(),
            "selection_sha256": file_sha256(receipt_file("p4")),
        }
    return settings


def source_spec(name: str, inputs: Inputs) -> SourceSpec:
    relative = ROOT.relative_to(REPO).as_posix()
    files = [
        "uv.lock",
        f"{relative}/quality-gates.toml",
        f"{relative}/selection.toml",
        f"{relative}/p2-audit.json",
    ]
    if needs_base(name):
        files.append(f"{relative}/{BASE_FILE.name}")
    if name in P6:
        files.extend(f"{relative}/{f}" for f in ("selection-p6.toml", receipt_file("p4").name))
    files.extend(f"{relative}/src/{module}.py" for module in SOURCES)
    files.extend(p.relative_to(REPO).as_posix() for p in (REPO / "src/kumite").glob("*.py"))
    settings = settings_for(name, inputs)
    return SourceSpec(
        REPO,
        tuple(sorted(files)),
        settings,
        import_roots=("src", f"{relative}/src"),
        execution=ExecutionContract(inputs.data_hash, settings),
    )


# ---------------------------------------------------------------- 採点


def score_oof(labels: Labels, folds: np.ndarray, probs: np.ndarray) -> tuple[list[float], float]:
    validate_predictions(probs, len(labels.study_ids))
    fold_scores = [
        score(labels.grades[folds == f], probs[folds == f]).overall for f in range(N_FOLDS)
    ]
    return fold_scores, score(labels.grades, probs).overall


def assessor(
    inputs: Inputs,
) -> Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]]:
    def assess(
        artifact: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        if (record.data_hash, record.split_hash) != (inputs.data_hash, inputs.split_hash):
            raise ValueError("正本の入力または分割が実験記録と一致しません")
        probs = np.load(artifact(OOF), allow_pickle=False)
        return score_oof(inputs.labels, inputs.folds, probs)

    return assess


# ---------------------------------------------------------------- 実行


def slice_counts(inputs: Inputs) -> dict[tuple[int, int], int]:
    return {key: len(v) for key, v in inputs.instances.items()}


def geometry_index(volumes: Volumes) -> dict[tuple[int, int], np.ndarray]:
    return {key: volumes.series(*key)[1] for key in volumes.index}


def model_names(recipe: Recipe) -> list[str]:
    groups = ("spinal", "foraminal", "subarticular")
    names = [f"f{f}/{g}" for f in range(N_FOLDS) for g in groups]
    if recipe.mode == "crop":
        names.extend(f"f{f}/localizer" for f in range(N_FOLDS))
    return names


def train(name: str, inputs: Inputs, volumes: Volumes, store: RunStore) -> tuple[Result, Tracking]:
    recipe = recipe_for(name)
    studies = list(inputs.labels.study_ids)
    track = Tracking(volumes)
    common = (
        inputs.labels.grades,
        inputs.folds,
        studies,
        inputs.series,
        slice_counts(inputs),
        track,
    )
    if recipe.parent:
        states = torch.load(
            store.artifact_path(recipe.parent, MODELS), map_location="cpu", weights_only=True
        )
        if recipe.mode == "whole":
            result = run_whole(recipe, *common, None, states=states)
        else:
            gt_world = gt_spinal_world(studies, inputs.coordinates, geometry_index(volumes))
            result = run_crop(recipe, *common, None, gt_world, ablation_for(name), states=states)
        parent_raw = np.load(store.artifact_path(recipe.parent, RAW), allow_pickle=False)
        result.diagnostics["parent_max_abs_diff"] = float(np.abs(result.raw - parent_raw).max())
        return result, track
    if recipe.mode == "whole":
        return run_whole(recipe, *common, WEIGHTS), track
    gt_world = gt_spinal_world(studies, inputs.coordinates, geometry_index(volumes))
    return run_crop(recipe, *common, WEIGHTS, gt_world, ablation_for(name)), track


PARENT_TOLERANCE = 1e-5


def raw_report(raw: np.ndarray, n_studies: int) -> dict[str, object]:
    """補正前の確率を、形状・有限性・値域・行和で検査する（クリップや補正で隠れる前の境界）。"""
    validate_predictions(raw, n_studies)
    return {"shape": list(raw.shape), "min": float(raw.min()), "max": float(raw.max())}


def run(name: str, attempt: str) -> Path:
    begun = perf_counter()
    run_id = name if not attempt else f"{name}-{attempt}"
    inputs = audit_input()
    recipe = recipe_for(name)
    source = source_spec(name, inputs)
    store = RunStore(ROOT)
    phase = phase_of(name)
    plan = selection_plan(phase)
    if needs_base(name):
        choice, digest = verify_base(inputs, store)
        if source.settings["base"] != {"run": choice, "selection_sha256": digest}:
            raise ValueError("学習設定のベースが検証したベース選定と一致しません")
    if phase == "p6":
        winner = verify_selection(store, selection_plan("p4"), receipt_file("p4"), assessor(inputs))
        if winner.winner != p4_winner():
            raise ValueError("P6 計画の親と P4 の選定記録の勝者が一致しません")
    inputs_hashes: dict[str, str] = {}
    parents: dict[str, ExecutionContract] = {}
    if recipe.parent:
        inputs_hashes = store.input_hashes(recipe.parent, MODELS, RAW)
        parent_execution = source_spec(recipe.parent, inputs).execution
        assert parent_execution is not None
        parents[recipe.parent] = parent_execution
    with reserve_cv(store, run_id, source, inputs_hashes, plan, dependency_contracts=parents) as (
        reservation,
        start,
    ):
        recorder = start.recorder
        assert recorder is not None
        recorder.run(
            "split_study_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": inputs.data_hash, "split_sha256": inputs.split_hash},
            check=lambda: check_study_disjoint(inputs.labels.study_ids, inputs.folds),
        )
        volumes = load(inputs, recorder)
        recorder.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={"cache_manifest_sha256": str(volumes.receipt["manifest_sha256"])},
            check=lambda: {
                "series": len(volumes.index),
                "cache_hit": bool(volumes.receipt.get("cache_hit", False)),
            },
        )
        if file_sha256(WEIGHTS) != WEIGHTS_SHA:
            raise ValueError("ImageNet 初期重みの SHA-256 が一致しません")
        recorder.register_asset_hashes({"resnet18_imagenet": WEIGHTS_SHA})
        result, track = train(name, inputs, volumes, store)

        def loaded() -> dict[str, object]:
            if recipe.parent:
                diff = result.diagnostics["parent_max_abs_diff"]
                assert isinstance(diff, float)
                if diff > PARENT_TOLERANCE:
                    raise ValueError(
                        f"親 run の重みで再推論した確率が保存値と一致しません（最大差 {diff:.2e}）"
                    )
                return {
                    "parent": recipe.parent,
                    "max_abs_diff": diff,
                    "strict_loads": len(result.states),
                }
            bad = [
                r
                for r in result.load_reports
                if r["missing"] or r["unexpected"] or not r["tensors"]
            ]
            if bad:
                raise ValueError(f"事前学習重みの読み込みに過不足があります: {bad[:3]}")
            return {"loads": len(result.load_reports), "tensors": result.load_reports[0]["tensors"]}

        recorder.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_hashes={"weights_sha256": WEIGHTS_SHA, "split_sha256": inputs.split_hash},
            check=loaded,
        )
        recorder.run(
            "series_routing",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": inputs.data_hash},
            check=lambda: check_validation(
                result,
                recipe.policy,
                inputs.series,
                slice_counts(inputs),
                list(inputs.labels.study_ids),
                inputs.folds,
                track,
            ),
        )
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": inputs.data_hash, "split_sha256": inputs.split_hash},
            check=lambda: raw_report(result.raw, len(inputs.labels.study_ids)),
        )
        final = finalize(result.raw, recipe.reweight, ablation_for(name).spinal_boost)
        fold_scores, overall = score_oof(inputs.labels, inputs.folds, final)
        groups = score(inputs.labels.grades, final).groups
        print(
            json.dumps(
                {
                    "run": run_id,
                    "oof": overall,
                    "folds": fold_scores,
                    "groups": groups,
                    **result.diagnostics,
                },
                indent=2,
            )
        )
        record = ExperimentRecord(
            competition_id="067",
            run_id=run_id,
            metric=METRIC,
            greater_is_better=False,
            data_version="dicom384-v1",
            data_hash=inputs.data_hash,
            split_version=SPLIT_VERSION,
            split_hash=inputs.split_hash,
            seed=SEED,
            hypothesis=HYPOTHESES[name],
            changed_one_thing=CHANGED[name],
            model="ResNet-18 (ImageNet)",
            params={**source.settings, "groups": groups, "diagnostics": result.diagnostics},
            inputs=inputs_hashes,
            fold_scores=fold_scores,
            oof_score=overall,
            runtime_sec=perf_counter() - begun,
            code_version=code_version(REPO),
        )

        def write(path: Path) -> None:
            np.save(path / OOF, final)
            np.save(path / RAW, result.raw)
            torch.save(result.states, path / MODELS)

        return publish_gated_cv(
            store,
            reservation,
            record,
            write,
            source=source,
            before_training=start,
            assess=assessor(inputs),
            artifact_contract=contract(len(inputs.labels.study_ids), model_names(recipe)),
        )


# ---------------------------------------------------------------- 選定


def choose_base(inputs: Inputs) -> None:
    """E00〜E02 を保存 OOF から再採点し、最小値から許容差以内で優先順が最も高いものを E03・E04 のベースにする。"""
    store = RunStore(ROOT)
    scores = base_scores(inputs, store)
    document = {
        "rule": BASE_RULE,
        "scores": scores,
        "choice": decide_base(scores),
        "cv_evidence_sha256": base_evidence(store),
    }
    if BASE_FILE.exists():
        raise FileExistsError(f"ベース選定は記録済みです: {BASE_FILE}")
    # 改行は LF に固定する（Windows のテキストモードの CRLF は checkout 後にハッシュが変わる）
    BASE_FILE.write_bytes((json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode())
    print(json.dumps(document, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("cv", "base", "select"))
    parser.add_argument("--recipe", choices=tuple(HYPOTHESES), default="E00")
    parser.add_argument("--attempt", default="")
    parser.add_argument("--phase", choices=tuple(PLANS), default="p4")
    args = parser.parse_args()
    if args.command == "cv":
        print(run(args.recipe, args.attempt))
        return
    inputs = audit_input()
    if args.command == "base":
        choose_base(inputs)
        return
    plan = selection_plan(args.phase)
    receipt = receipt_file(args.phase)
    write_selection(receipt, select_runs(RunStore(ROOT), plan, assessor(inputs)))
    print(verify_selection(RunStore(ROOT), plan, receipt, assessor(inputs)).winner)


if __name__ == "__main__":
    main()
