"""#066 の監査記録（原本・分割）の照合経路。

「記録を作る」ことと「記録と一致することを確かめる」ことを分けてあるか、
既存の記録を黙って上書きしないか、不一致で止まるかを検査する。
実データには触らず、一時ディレクトリに作った記録で確かめる。
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sources
import split_report


def _write_record(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def test_verify_sources_rejects_a_changed_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """原本の SHA-256 が記録と違えば止まる。"""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "a.csv").write_text("patient_id\n1\n", encoding="utf-8", newline="\n")
    monkeypatch.setattr(sources, "DATA_DIR", data_dir)
    monkeypatch.setattr(sources, "LOCAL_FILES", ("a.csv",))

    record = tmp_path / "p0-sources.json"
    _write_record(record, sources.source_digest())
    assert sources.verify_sources(record)["files"]["a.csv"]["bytes"] == 13

    (data_dir / "a.csv").write_text("patient_id\n2\n", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="SHA-256 が違う"):
        sources.verify_sources(record)


def test_verify_sources_rejects_added_and_removed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "a.csv").write_text("x\n", encoding="utf-8")
    (data_dir / "b.csv").write_text("y\n", encoding="utf-8")
    monkeypatch.setattr(sources, "DATA_DIR", data_dir)
    monkeypatch.setattr(sources, "LOCAL_FILES", ("a.csv", "b.csv"))
    record = tmp_path / "p0-sources.json"
    _write_record(record, sources.source_digest())

    monkeypatch.setattr(sources, "LOCAL_FILES", ("a.csv",))
    with pytest.raises(ValueError, match="記録にあるファイルが手元に無い"):
        sources.verify_sources(record)


def test_verify_sources_requires_an_existing_record(tmp_path: Path) -> None:
    """記録が無いときに黙って通さない。"""
    with pytest.raises(FileNotFoundError, match="原本の記録がありません"):
        sources.verify_sources(tmp_path / "missing.json")


def test_missing_source_file_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sources, "DATA_DIR", tmp_path)
    monkeypatch.setattr(sources, "LOCAL_FILES", ("gone.csv",))
    with pytest.raises(FileNotFoundError, match="原本がありません"):
        sources.observe()


def test_verify_split_requires_an_existing_record(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="分割の記録がありません"):
        split_report.verify_split(tmp_path / "missing.json")


def test_verify_split_rejects_every_fixed_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """固定項目のどれが食い違っても止まることを、再構築をすり替えて確かめる。"""
    rebuilt = _fake_rebuilt()
    monkeypatch.setattr(split_report, "verify_sources", lambda: None)
    monkeypatch.setattr(split_report, "load_labels", lambda: None)
    monkeypatch.setattr(split_report, "load_series_meta", lambda: None)
    monkeypatch.setattr(split_report, "load_image_level_labels", lambda: None)
    monkeypatch.setattr(
        split_report, "build_report", lambda labels, series, image_labels: (None, rebuilt)
    )

    record = tmp_path / "p2-split.json"
    _write_record(record, rebuilt)
    assert split_report.verify_split(record)["split_hash"] == "a" * 64

    for key in split_report.FIXED_KEYS:
        broken = dict(rebuilt)
        broken[key] = "x" * 64 if isinstance(rebuilt[key], str) else 999
        _write_record(record, broken)
        with pytest.raises(ValueError, match=f"{key}:"):
            split_report.verify_split(record)

    # 記録を消した場合も、値が違う場合と同じように止まること。
    for key in split_report.FIXED_KEYS:
        missing = {k: v for k, v in rebuilt.items() if k != key}
        _write_record(record, missing)
        with pytest.raises(ValueError, match=f"{key}:"):
            split_report.verify_split(record)


def test_assignment_hash_is_order_independent_but_binds_the_pairs() -> None:
    """患者 ID と fold の対応を固定する。行順を変えても同じ、対応を変えれば違う。"""
    import numpy as np

    ids = np.array([3, 1, 2], dtype=np.int64)
    folds = np.array([0, 1, 2], dtype=np.int64)

    base = split_report._assignment_hash(ids, folds)  # pyright: ignore[reportPrivateUsage]
    order = np.array([1, 2, 0])
    reordered = split_report._assignment_hash(  # pyright: ignore[reportPrivateUsage]
        ids[order], folds[order]
    )
    swapped = split_report._assignment_hash(  # pyright: ignore[reportPrivateUsage]
        ids, np.array([1, 0, 2], dtype=np.int64)
    )

    assert base == reordered
    assert base != swapped


def test_validate_fold_array_rejects_non_integer_folds() -> None:
    """小数の fold は、整数へ丸められてハッシュが衝突する前に弾かれること。

    0.9 を int64 へ落とすと 0 になり、正しい配列と同じ assignment_hash になる（実測で確認した）。
    だから変換の前に型で止める。
    """
    valid = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    sneaky = np.array([0.9, 1.9, 2.9, 3.9, 4.9])

    # 変換してしまえば同じ値になる、という前提そのものを確かめる。
    assert np.array_equal(sneaky.astype(np.int64), np.array([0, 1, 2, 3, 4]))

    split_report.validate_fold_array(valid, 5)
    with pytest.raises(ValueError, match="整数型"):
        split_report.validate_fold_array(sneaky, 5)
    with pytest.raises(ValueError, match="整数型"):
        split_report._assignment_hash(np.arange(5), sneaky)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("fold_ids", "n_patients", "message"),
    [
        (np.zeros((5, 1), dtype=np.int64), 5, "1 次元"),
        (np.array([0, 1, 2, 3], dtype=np.int64), 5, "長さが患者数と違います"),
        (np.array([0, 1, 2, 3, 5], dtype=np.int64), 5, "値域"),
        (np.array([0, 1, 2, 3, -1], dtype=np.int64), 5, "値域"),
        (np.array([0, 1, 2, 3, 3], dtype=np.int64), 5, "fold が欠けています"),
    ],
)
def test_validate_fold_array_rejects_malformed_arrays(
    fold_ids: np.ndarray, n_patients: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        split_report.validate_fold_array(fold_ids, n_patients)


def _fake_rebuilt() -> dict[str, Any]:
    """`build_report` が返す形の、検査用のダミー記録。"""
    return {
        "split_version": "v1",
        "split_hash": "a" * 64,
        "assignment_hash": "b" * 64,
        "code_hash": "c" * 64,
        "data_hash": "d" * 64,
        "code_files": ["folds.py"],
        "data_files": ["train_2024.csv"],
        "n_splits": 5,
        "seed": 42,
        "unit": "patient_id",
        "n_patients": 10,
        "n_series": 12,
        "folds": [{"fold": 0, "n_patients": 2}],
        "leak_checks": ["series_fold_disjoint"],
    }


def test_verify_split_rejects_an_unexpected_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """記録に覚えのない項目が足されたら止まること（例: 後から足した閾値）。"""
    rebuilt = _fake_rebuilt()
    monkeypatch.setattr(split_report, "verify_sources", lambda: None)
    monkeypatch.setattr(split_report, "load_labels", lambda: None)
    monkeypatch.setattr(split_report, "load_series_meta", lambda: None)
    monkeypatch.setattr(split_report, "load_image_level_labels", lambda: None)
    monkeypatch.setattr(
        split_report, "build_report", lambda labels, series, image_labels: (None, rebuilt)
    )

    record = dict(rebuilt)
    record["tuned_threshold"] = 0.42
    path = tmp_path / "p2-split.json"
    _write_record(path, record)
    with pytest.raises(ValueError, match="覚えのない項目"):
        split_report.verify_split(path)


def test_verify_record_rejects_every_field(tmp_path: Path) -> None:
    """P0 の提出記録は、スコア以外を書き換えても止まること。"""
    import p0_submission

    eda = json.loads((split_report.ANALYSIS_DIR / "p1-eda.json").read_text(encoding="utf-8"))
    record = p0_submission.build_record(eda["labels"]["any_injury"]["rate"])

    path = tmp_path / "p0-submission.json"
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    assert p0_submission.verify_record(record, path) == record

    for key, value in [
        ("submission_ref", 1),
        ("kernel_version", 99),
        ("theoretical_score_range", {"min": 0.0, "max": 1.0}),
        ("scores", {"public": 0.5, "private": 0.5}),
        ("notebook", {}),
    ]:
        tampered = dict(record)
        tampered[key] = value
        tampered_path = tmp_path / f"tampered-{key}.json"
        tampered_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(ValueError, match="一致しません"):
            p0_submission.verify_record(record, tampered_path)

    # 逆算した陽性率を書き換えた場合も落ちること。
    tampered = json.loads(json.dumps(record))
    tampered["derived_any_injury"]["private_rate"] = 0.5
    tampered_path = tmp_path / "tampered-rate.json"
    tampered_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="一致しません"):
        p0_submission.verify_record(record, tampered_path)


def test_notebook_fingerprint_detects_a_submission_that_is_not_uniform() -> None:
    """一様でない提出コードを、passthrough 判定が見抜くこと。

    逆算は「提出が公式 sample そのまま」を前提にするので、この判定が効いていないと
    前提が崩れたまま陽性率を信じることになる。
    """
    import p0_submission

    genuine = "import pandas as pd\nsample = pd.read_csv(p)\nsample.to_csv('submission.csv')\n"
    assert p0_submission.writes_sample_unchanged(genuine)

    overwritten = genuine.replace("sample.to_csv", "sample['bowel_injury'] = 0.1\nsample.to_csv", 1)
    assert not p0_submission.writes_sample_unchanged(overwritten)

    modelled = "import pandas as pd\nsample = predict(model)\nsample.to_csv('submission.csv')\n"
    assert not p0_submission.writes_sample_unchanged(modelled)

    reassigned = genuine.replace("sample.to_csv", "sample = sample * 2\nsample.to_csv", 1)
    assert not p0_submission.writes_sample_unchanged(reassigned)

    assert not p0_submission.writes_sample_unchanged("print('nothing is written')\n")
