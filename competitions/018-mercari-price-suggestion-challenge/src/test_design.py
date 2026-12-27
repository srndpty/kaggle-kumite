"""学習なしで P2 の分割と採点境界を検証する。"""

import json
from pathlib import Path

import design
import numpy as np
import pandas as pd
import pytest
from design import (
    AUDIT,
    CONFIG,
    PLAN,
    ROOT,
    check_sample,
    identity,
    make_folds,
    rmsle,
    source_spec,
    split_hash,
    title_groups,
    to_price,
    validate_folds,
    verify_train,
)

from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import load_gate_policy
from kumite.runs import RunStore


def listings() -> pd.DataFrame:
    names = ["ＡBC-Bag", " abc_BAG ", "ABC  bag", "a", "b", "c", "d", "e", "f", "g"]
    return pd.DataFrame(
        {
            "train_id": range(10),
            "name": names,
            "item_condition_id": 1,
            "category_name": "c",
            "brand_name": "b",
            "price": np.arange(10.0),
            "shipping": 0,
            "item_description": "foo",
        }
    )


def test_schema_before_identity() -> None:
    rows = listings()
    folds = make_folds(title_groups(rows))
    for wrong in (
        rows.rename(columns={"price": "shipping", "shipping": "price"}),
        rows.rename(columns={"brand_name": "category_name", "category_name": "brand_name"}),
        rows.iloc[:, ::-1],
        rows.assign(extra=1),
        rows.drop(columns=["name"]),
        rows.astype({"price": "float32"}),
    ):
        with pytest.raises(ValueError, match="学習列"):
            verify_train(wrong, folds, {})


def test_split_is_label_blind_and_keeps_titles_together() -> None:
    rows = listings()
    groups = title_groups(rows)
    folds = make_folds(groups)
    assert len(set(folds[:3])) == 1
    assert len(np.unique(groups)) == 8
    rows["price"] = rows["price"][::-1].to_numpy()
    np.testing.assert_array_equal(make_folds(title_groups(rows)), folds)
    splits = validate_folds(groups, folds)
    assert len(splits) == 5
    for train, valid in splits:
        assert not set(groups[train]).intersection(groups[valid])
    np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in splits])), np.arange(10))
    folds[0] = (folds[0] + 1) % 5
    with pytest.raises(ValueError, match="商品名"):
        validate_folds(groups, folds)


def test_identity_within_group_and_fold_permutation() -> None:
    rows = listings()
    groups = title_groups(rows)
    folds = make_folds(groups)
    expected: dict[str, object] = {
        "train_identity": identity(rows),
        "groups_sha256": array_sha256(groups),
        "split_sha256": split_hash(groups, folds),
    }
    verify_train(rows, folds, expected)
    with pytest.raises(ValueError, match="分割"):
        verify_train(rows, (folds + 1) % 5, expected)
    for key in ("price", "train_id", "name"):
        wrong = rows.copy()
        wrong.loc[[0, 1], key] = rows.loc[[1, 0], key].to_numpy()
        with pytest.raises(ValueError, match="原順"):
            verify_train(wrong, folds, expected)


def test_submission_identity() -> None:
    ids = np.array([3, 1])
    sample = pd.DataFrame({"test_id": ids, "price": [0, 0]})
    check_sample(ids, sample)
    for wrong in (sample.iloc[::-1], sample.iloc[:1], sample[["price", "test_id"]]):
        with pytest.raises(ValueError):
            check_sample(ids, wrong)


def test_metric_and_inverse() -> None:
    np.testing.assert_allclose(to_price(np.array([-1.0, 0.0, np.log(4)])), [0, 0, 3])
    assert rmsle(np.array([0, 3]), np.array([0, 1])) == pytest.approx(np.log(2) / np.sqrt(2))
    with pytest.raises(FloatingPointError):
        to_price(np.array([1000.0]))
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            to_price(np.array([bad]))
    for invalid in (np.array([-1]), np.array([np.inf]), np.array([[0]]), np.array([1, 2])):
        with pytest.raises(ValueError):
            rmsle(np.array([0]), invalid)


def test_contract_and_audit() -> None:
    policy = load_gate_policy(RunStore(ROOT))
    assert policy is not None and policy.version == 3
    assert PLAN.candidates == ("E00", "E01", "E02", "E03")
    assert PLAN.tolerance == 0.0001 and PLAN.score_basis == "pooled"
    recipes = CONFIG["configuration"]["features"]["recipes"]
    assert [recipes[k] for k in PLAN.candidates] == [
        [n, s] for n in (2**16, 2**20) for s in (False, True)
    ]
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    assert sum(f["valid"] for f in audit["folds"]) == audit["train"]["rows"] == 1482535
    assert sum(f["groups"] for f in audit["folds"]) == audit["groups"]
    assert sum(f["zero"] for f in audit["folds"]) == audit["zero_price"] == 874
    assert source_spec().snapshot()


def test_originals_are_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audit = tmp_path / "audit.json"
    monkeypatch.setattr(design, "DATA", tmp_path)
    monkeypatch.setattr(design, "AUDIT", audit)
    files: dict[str, str] = {}
    for name in design.INPUTS:
        path = tmp_path / name
        path.write_bytes(name.encode())
        files[name] = file_sha256(path)
    audit.write_text(json.dumps({"files": files}), encoding="utf-8")
    design.verify_files()
    (tmp_path / "train.tsv").write_bytes(b"changed")
    with pytest.raises(ValueError, match=r"train\.tsv"):
        design.verify_files()
    del files["train.tsv"]
    audit.write_text(json.dumps({"files": files}), encoding="utf-8")
    with pytest.raises(ValueError, match="原本一覧"):
        design.verify_files()
