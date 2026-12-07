import json
from pathlib import Path

import numpy as np

from kumite.crossfit import CrossFitResult, Split
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.runs import RunStore


def _mae(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.abs(y - pred).mean())


EVALUATION = Evaluation(
    competition_id="019",
    metric="mae",
    greater_is_better=False,
    score=_mae,
    data_hash="d" * 64,
    split_version="ts2",
    split_hash="s" * 64,
    seed=42,
)
TRIAL = Trial(hypothesis="基準", changed_one_thing="なし", model="median", data_version="raw")
Y = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
# 行 0・1 は検証されない（OOF は NaN）。
SPLITS: list[Split] = [
    (np.array([0, 1]), np.array([2, 3])),
    (np.array([0, 1, 2, 3]), np.array([4, 5])),
]
RESULT = CrossFitResult(
    oof=np.array([np.nan, np.nan, 11.0, 11.0, 13.0, 13.0]),
    query=np.array([12.0]),
    infos=[{"n": 2}, {"n": 4}],
)


def _write_submission(out_dir: Path) -> None:
    (out_dir / "submission.csv").write_text("Id,Sales\n1,12.0\n", encoding="utf-8")


def test_publish_cv_run_scores_validated_rows_only(tmp_path: Path) -> None:
    store = RunStore(tmp_path)

    with store.reserve("E00") as reservation:
        final = publish_cv_run(
            store, reservation, EVALUATION, TRIAL, Y, SPLITS, RESULT, 1.5, _write_submission
        )

    record = store.record("E00")
    assert record.fold_scores == [1.0, 3.0]
    assert record.oof_score == 2.0  # NaN の行（未検証）は含めない
    assert record.competition_id == "019"
    assert record.split_version == "ts2"
    assert record.runtime_sec == 1.5
    assert set(record.artifacts) == {"oof.npy", "test.npy", "fold_info.json", "submission.csv"}
    np.testing.assert_array_equal(store.load_array("E00", "oof.npy"), RESULT.oof)
    assert json.loads((final / "fold_info.json").read_text(encoding="utf-8")) == RESULT.infos


def test_publish_cv_run_v3_dense_oof_and_masked_oof_valid_masks(tmp_path: Path) -> None:
    """v3 ArtifactContract で finite='all' のときは不要な valid_masks を注入せず、finite='masked' では自動注入する。"""
    from kumite.contracts import ArraySchema, ArtifactContract, JsonSchema, TableSchema
    from kumite.crossfit import split_roles
    from kumite.provenance import array_sha256
    from kumite.quality_gates import (
        ExecutionContract,
        SelectionPlan,
        SourceSpec,
        dense_oof,
        reserve_cv,
        verify_cv_run,
    )

    toml_v3 = 'version = 3\n\n[v3]\nexternal_evaluation = "kaggle_late"\nrequired_invariants = []\n'

    exec_contract = ExecutionContract(
        data_hash=EVALUATION.data_hash,
        training={"split_version": EVALUATION.split_version, "seed": EVALUATION.seed},
    )

    # 1. Dense OOF (finite="all"): verify_cv_run に valid_masks を渡さずに再検証 PASS できる
    dense_dir = tmp_path / "dense"
    dense_dir.mkdir()
    (dense_dir / "quality-gates.toml").write_text(toml_v3, encoding="utf-8")
    (dense_dir / "train.py").write_text("# dummy\n", encoding="utf-8")
    dense_spec = SourceSpec(
        dense_dir, ("train.py", "quality-gates.toml"), {"mode": "dense"}, execution=exec_contract
    )
    dense_store = RunStore(dense_dir)
    dense_plan = SelectionPlan(
        candidates=("E01",),
        tolerance=0.0,
        configuration={"mode": "dense"},
    )
    dense_splits: list[Split] = [
        (np.array([0, 1, 2]), np.array([3, 4, 5])),
        (np.array([3, 4, 5]), np.array([0, 1, 2])),
    ]
    dense_result = CrossFitResult(
        oof=np.array([11.0, 11.0, 11.0, 12.0, 12.0, 12.0]),
        query=np.array([11.5]),
        infos=[{"n": 3}, {"n": 3}],
    )
    dense_contract = ArtifactContract(
        rules={
            "oof.npy": ArraySchema(dtype="float64", shape=(6,), finite="all"),
            "test.npy": ArraySchema(dtype="float64", shape=(1,), finite="all"),
            "fold_info.json": JsonSchema(root_type="array"),
            "submission.csv": TableSchema(columns=("Id", "Sales"), expected_rows=1),
        },
        allow_extra=False,
    )
    dense_eval = Evaluation(
        competition_id="019",
        metric="mae",
        greater_is_better=False,
        score=_mae,
        data_hash="d" * 64,
        split_version="ts2",
        split_hash=array_sha256(split_roles(len(Y), dense_splits)),
        seed=42,
    )
    with reserve_cv(dense_store, "E01", dense_spec, {}, dense_plan) as (res, start):
        publish_cv_run(
            dense_store,
            res,
            dense_eval,
            TRIAL,
            Y,
            dense_splits,
            dense_result,
            0.5,
            _write_submission,
            gate=(dense_spec, start, (6,)),
            artifact_contract=dense_contract,
        )
    v_dense = verify_cv_run(
        dense_store,
        "E01",
        dense_oof(Y, dense_splits, _mae, expected_shape=(6,), data_hash="d" * 64),
        artifact_contract=dense_contract,
        require_level="semantic_reverified",
    )
    assert v_dense.run_id == "E01"

    # 2. Masked OOF (finite="masked"): valid_masks["oof.npy"] が自動注入され、同じ mask で再検証 PASS する
    masked_dir = tmp_path / "masked"
    masked_dir.mkdir()
    (masked_dir / "quality-gates.toml").write_text(toml_v3, encoding="utf-8")
    (masked_dir / "train.py").write_text("# dummy\n", encoding="utf-8")
    masked_spec = SourceSpec(
        masked_dir, ("train.py", "quality-gates.toml"), {"mode": "masked"}, execution=exec_contract
    )
    masked_store = RunStore(masked_dir)
    masked_plan = SelectionPlan(
        candidates=("E02",),
        tolerance=0.0,
        configuration={"mode": "masked"},
    )
    masked_contract = ArtifactContract(
        rules={
            "oof.npy": ArraySchema(dtype="float64", shape=(6,), finite="masked"),
            "test.npy": ArraySchema(dtype="float64", shape=(1,), finite="all"),
            "fold_info.json": JsonSchema(root_type="array"),
            "submission.csv": TableSchema(columns=("Id", "Sales"), expected_rows=1),
        },
        allow_extra=False,
    )
    masked_eval = Evaluation(
        competition_id="019",
        metric="mae",
        greater_is_better=False,
        score=_mae,
        data_hash="d" * 64,
        split_version="ts2",
        split_hash=array_sha256(split_roles(len(Y), SPLITS)),
        seed=42,
    )
    with reserve_cv(masked_store, "E02", masked_spec, {}, masked_plan) as (res, start):
        publish_cv_run(
            masked_store,
            res,
            masked_eval,
            TRIAL,
            Y,
            SPLITS,
            RESULT,
            0.5,
            _write_submission,
            gate=(masked_spec, start, (6,)),
            artifact_contract=masked_contract,
        )
    expected_mask = np.array([False, False, True, True, True, True], dtype=bool)
    v_masked = verify_cv_run(
        masked_store,
        "E02",
        dense_oof(Y, SPLITS, _mae, expected_shape=(6,), data_hash="d" * 64),
        artifact_contract=masked_contract,
        valid_masks={"oof.npy": expected_mask},
        require_level="semantic_reverified",
    )
    assert v_masked.run_id == "E02"
