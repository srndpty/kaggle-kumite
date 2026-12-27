"""本番入口の異常対照。公式データは読まない。"""

import json
from pathlib import Path

import bridge
import experiment
import finalize
import numpy as np
import pandas as pd
import portable
import pytest
from diagnostics import build
from experiment import effective, fold_predict, independence, inspect_matrix
from portable import documents, hashed, tokens, unit
from reproduce import EXTENSION, presence
from sklearn.utils import murmurhash3_32
from test_design import listings

from kumite.contracts import CheckRecorder


def test_sign_and_collision_math() -> None:
    cfg = effective("E01")
    assert tokens(("Ｂ a A", "", "a/b", "", 2, 0)) == [
        "name=a",
        "name=b",
        "item_description:empty",
        "category_name=a/b",
        "brand_name:empty",
        "item_condition_id=2",
        "shipping=0",
    ]
    seen: dict[int, tuple[int, str]] = {}
    for n in range(10000):
        token = "name=" + str(n)
        h = int(murmurhash3_32(token))
        key = abs(h) % 65536
        if key in seen and h * seen[key][0] < 0:
            break
        seen[key] = (h, token)
    else:
        pytest.fail("異符号衝突を作れない")
    pair = [seen[key][1], token]
    assert hashed([pair], cfg)[0, key] == 0
    assert hashed([pair], effective("E00"))[0, key] == 2
    rows = listings()
    rows.loc[0, "name"] = " ".join(p.split("=")[1] for p in pair)
    x, diag = build(rows, np.arange(len(rows)) % 5, cfg)
    assert diag["cancelled_tokens"] >= 2 and diag["collision_rows"] >= 1
    np.testing.assert_allclose(np.asarray(x.multiply(x).sum(axis=1)).ravel(), 1, atol=1e-6)
    with pytest.raises(ValueError, match="対応"):
        inspect_matrix(CheckRecorder(), x[::-1], rows, cfg)


def test_perturbation_detects_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = listings()
    cfg = effective("E00")
    x = unit(hashed(documents(rows), cfg))
    args = x, rows.price.to_numpy(), np.arange(7), np.arange(7, 10), cfg
    independence(*args)

    def leaking(*params):
        p, it = fold_predict(*params)
        return p + params[1][params[3]], it

    monkeypatch.setattr(experiment, "fold_predict", leaking)
    with pytest.raises(AssertionError):
        independence(*args)


def test_no_legacy_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "test.tsv").write_text("test_id\n0\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        portable.stage_ids(tmp_path, {})
    monkeypatch.setattr(portable, "SIZE", 2)
    pd.DataFrame({"test_id": [9, 5], "price": [0, 0]}).to_csv(
        tmp_path / portable.SAMPLE, index=False
    )
    pd.DataFrame({"test_id": [5, 9]}).to_csv(tmp_path / portable.STAGE, index=False, sep="\t")
    hashes = {k: portable.checksum(tmp_path / k) for k in (portable.SAMPLE, portable.STAGE)}
    ids = portable.stage_ids(tmp_path, hashes)
    with pytest.raises(ValueError, match="順序"):
        portable.check_ids(np.array([5, 9]), ids)
    monkeypatch.setattr(portable, "SIZE", 1)
    with pytest.raises(ValueError, match="提出見本"):
        portable.stage_ids(tmp_path, hashes)
    with pytest.raises(ValueError, match="原本"):
        portable.stage_ids(tmp_path, {portable.STAGE: "changed"})


def test_notebook_parity_mutation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "fixture.json"
    monkeypatch.setattr(bridge, "PARITY", path)
    monkeypatch.chdir(tmp_path)
    # ファイルへ出力する実際の生成スクリプトを実行し、経路片側だけを破壊する。
    import runpy

    script = tmp_path / "fixture.py"
    script.write_text(bridge.parity_script(), encoding="utf-8")
    runpy.run_path(str(script))
    cfg = effective("E01")
    bridge.compare(CheckRecorder(), cfg)
    for key in ("tokens", "signed", "indices", "unit", "order", "prediction"):
        data = json.loads(path.read_text(encoding="utf-8"))
        original = path.read_bytes()
        if key == "tokens":
            data["E01"][key] = "0" * 64
        else:
            data["E01"][key][0] += 1
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            bridge.compare(CheckRecorder(), cfg)
        path.write_bytes(original)


def test_stage_submission_and_chunk_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = listings()
    cfg = effective("E02")
    x = unit(hashed(documents(rows), cfg))
    model = portable.fit(x, rows.price.to_numpy(), np.arange(len(rows)), cfg)
    ids = rows.train_id.to_numpy()
    rows.rename(columns={"train_id": "test_id"}).to_csv(
        tmp_path / portable.STAGE, sep="\t", index=False
    )
    monkeypatch.setattr(portable, "SIZE", len(ids))
    monkeypatch.setattr(finalize, "SIZE", len(ids))
    monkeypatch.setattr(portable, "CHUNK", 3)
    raw = portable.infer(tmp_path, ids, model, cfg)
    np.testing.assert_array_equal(raw, portable.raw_predict(model, x))
    with pytest.raises(ValueError, match="順序"):
        portable.infer(tmp_path, ids[::-1], model, cfg)
    path = tmp_path / "remote.csv"
    frame = pd.DataFrame({"test_id": ids, "price": portable.prices(raw)})
    frame.to_csv(path, index=False)
    np.testing.assert_allclose(finalize.read_csv(path, ids), frame.price)
    for bad in (
        frame.iloc[::-1],
        frame.iloc[:-1],
        frame.assign(price=np.inf),
        frame.assign(price=-1),
    ):
        bad.to_csv(path, index=False)
        with pytest.raises(ValueError):
            finalize.read_csv(path, ids)


def test_presence_only_changes_colliding_rows() -> None:
    rows = listings()
    rows.loc[0, "name"] = " ".join(str(k) for k in range(3000))
    folds = np.arange(len(rows)) % 5
    cfg = effective("E00")
    base = unit(hashed(documents(rows), cfg))
    x, _ = presence(rows, folds, {**cfg, "extension": EXTENSION})
    np.testing.assert_array_equal(x.indices, base.indices)
    np.testing.assert_allclose(x[1:].data, base[1:].data)
    assert len(np.unique(base[0].data)) > 1
    assert len(np.unique(x[0].data)) == 1
