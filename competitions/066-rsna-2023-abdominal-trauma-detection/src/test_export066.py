"""推論経路と提出 Notebook の生成を検査する。

異常対照は、本番入口が呼ぶ形のまま検査関数を呼び、違反した入力で落ちることを確かめる。
生成側と同じ誤りを共有しないよう、期待値はこのテストの中で独立に組み立てる。
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from inference_core import (
    SeriesDataError,
    aggregate_series_to_patient,
    align_to_sample_submission,
    check_submission_frame,
    normalize_group_block,
    order_paths_by_position,
    parse_tag_table,
    patient_series_map,
    resolve_series_slices,
    series_order_from_tags,
    slice_paths_for_series,
)
from targets import ALL_GROUPS, group_columns, target_columns


def _tags() -> pd.DataFrame:
    """2 患者・3 系列ぶんの最小のタグ表。Z は意図的に昇順で入れる。"""
    rows = [
        # 患者 1 / 系列 10: z = 5.0, 10.0, 7.5（並べ替えが要る）
        ("1.2.3.10", "[0.0, 0.0, 5.0]", 1, 1),
        ("1.2.3.10", "[0.0, 0.0, 10.0]", 2, 1),
        ("1.2.3.10", "[0.0, 0.0, 7.5]", 3, 1),
        # 患者 1 / 系列 11: 同じ z が 2 枚（InstanceNumber で決める）
        ("1.2.3.11", "[0.0, 0.0, 2.0]", 5, 1),
        ("1.2.3.11", "[0.0, 0.0, 2.0]", 4, 1),
        # 患者 2 / 系列 20
        ("1.2.3.20", "[0.0, 0.0, 1.0]", 1, 2),
    ]
    return pd.DataFrame(
        rows, columns=["SeriesInstanceUID", "ImagePositionPatient", "InstanceNumber", "PatientID"]
    )


def test_series_order_sorts_by_z_descending() -> None:
    """頭側 → 尾側（Z 降順）に並ぶ。学習側の派生データと同じ規則。"""
    order = series_order_from_tags(_tags())
    s10 = order.loc[order["series_id"] == 10]
    assert list(s10["z"]) == [10.0, 7.5, 5.0]
    assert list(s10["InstanceNumber"]) == [2, 3, 1]


def test_series_order_breaks_z_ties_by_instance_number() -> None:
    """同じ Z は InstanceNumber 昇順。並びが実行ごとに変わらないために要る。"""
    order = series_order_from_tags(_tags())
    s11 = order.loc[order["series_id"] == 11]
    assert list(s11["InstanceNumber"]) == [4, 5]


def test_series_id_comes_from_uid_tail() -> None:
    order = series_order_from_tags(_tags())
    assert sorted(set(order["series_id"])) == [10, 11, 20]


def test_series_order_rejects_non_finite_z() -> None:
    """異常対照: strict なら Z が非有限で落ちる（黙って 0 扱いしない）。"""
    tags = _tags()
    tags.loc[0, "ImagePositionPatient"] = "[0.0, 0.0, nan]"
    with pytest.raises(ValueError, match="壊れた行"):
        series_order_from_tags(tags)


def test_parse_tag_table_reports_what_it_dropped() -> None:
    """strict=False は壊れた行を落として続け、内訳を返すこと。

    **黙って落とさない**ことが要点。提出 Notebook はこの内訳をログに出す。
    """
    tags = _tags()
    tags.loc[0, "ImagePositionPatient"] = "[0.0, 0.0, nan]"
    tags.loc[1, "SeriesInstanceUID"] = "1.2.3.abc"
    tags.loc[2, "ImagePositionPatient"] = "[0.0, 0.0]"
    order, report = parse_tag_table(tags, strict=False)
    assert report["rows"] == len(tags)
    assert report["dropped"] == 3
    assert report["dropped_z_not_finite"] == 1
    assert report["dropped_uid_tail"] == 1
    assert report["dropped_ipp_arity"] == 1
    assert report["kept"] == len(tags) - 3
    assert len(order) == report["kept"]


def test_parse_tag_table_refuses_when_everything_is_broken() -> None:
    """異常対照: 全行が壊れていれば、落として続けるのではなく落ちる。"""
    tags = _tags()
    tags["ImagePositionPatient"] = "[0.0, 0.0, nan]"
    with pytest.raises(ValueError, match="全行が壊れています"):
        parse_tag_table(tags, strict=False)


def test_patient_series_map_groups_and_sorts() -> None:
    mapping = patient_series_map(series_order_from_tags(_tags()))
    assert mapping == {1: [10, 11], 2: [20]}


def test_slice_paths_follow_the_decided_order(tmp_path: object) -> None:
    """パスの並びが Z 降順のままであること。ファイル名は InstanceNumber.dcm。"""
    from pathlib import Path

    root = Path(str(tmp_path))
    order = series_order_from_tags(_tags())
    paths = slice_paths_for_series(order, 10, root, 1)
    assert [p.name for p in paths] == ["2.dcm", "3.dcm", "1.dcm"]
    assert paths[0].parent == root / "1" / "10"


def test_slice_paths_rejects_unknown_series(tmp_path: object) -> None:
    from pathlib import Path

    order = series_order_from_tags(_tags())
    with pytest.raises(ValueError, match="タグ表にありません"):
        slice_paths_for_series(order, 999, Path(str(tmp_path)), 1)


def test_normalize_group_block_makes_rows_sum_to_one() -> None:
    block = np.array([[1.0, 3.0], [2.0, 2.0]])
    out = normalize_group_block(block)
    assert np.allclose(out.sum(axis=1), 1.0)
    assert np.allclose(out[0], [0.25, 0.75])


def test_normalize_group_block_rejects_zero_sum() -> None:
    """異常対照: 行和 0 は公式 metric が拒否するので、正規化の側で弾く。"""
    with pytest.raises(ValueError, match="確率和が正ではありません"):
        normalize_group_block(np.array([[0.0, 0.0]]))


def test_aggregate_series_to_patient_max_and_mean() -> None:
    probs = np.array([[0.1, 0.9], [0.4, 0.6]])
    assert np.allclose(aggregate_series_to_patient(probs, "max"), [0.4, 0.9])
    assert np.allclose(aggregate_series_to_patient(probs, "mean"), [0.25, 0.75])


def test_aggregate_series_to_patient_rejects_unknown_pool() -> None:
    with pytest.raises(ValueError, match="未知の患者集約"):
        aggregate_series_to_patient(np.array([[0.5, 0.5]]), "median")


def _submission(cols: list[str]) -> pd.DataFrame:
    data: dict[str, list[float]] = {"patient_id": [1.0, 2.0]}
    for i, col in enumerate(cols):
        data[col] = [0.3 + 0.01 * i, 0.7 - 0.01 * i]
    frame = pd.DataFrame(data)
    frame["patient_id"] = frame["patient_id"].astype("int64")
    return frame


def test_check_submission_frame_accepts_valid_frame() -> None:
    cols = ["a", "b"]
    out = check_submission_frame(_submission(cols), cols)
    assert out["rows"] == 2
    assert 0.0 <= out["min"] <= out["max"] <= 1.0


def test_check_submission_frame_rejects_nan() -> None:
    cols = ["a", "b"]
    frame = _submission(cols)
    frame.loc[0, "a"] = float("nan")
    with pytest.raises(ValueError, match="NaN/Inf"):
        check_submission_frame(frame, cols)


def test_check_submission_frame_rejects_out_of_range() -> None:
    cols = ["a", "b"]
    frame = _submission(cols)
    frame.loc[0, "b"] = 1.5
    with pytest.raises(ValueError, match=r"\[0, 1\] の外"):
        check_submission_frame(frame, cols)


def test_check_submission_frame_rejects_duplicate_patients() -> None:
    cols = ["a", "b"]
    frame = _submission(cols)
    frame.loc[1, "patient_id"] = 1
    with pytest.raises(ValueError, match="重複"):
        check_submission_frame(frame, cols)


def test_check_submission_frame_rejects_wrong_columns() -> None:
    cols = ["a", "b"]
    frame = _submission(cols).rename(columns={"b": "c"})
    with pytest.raises(ValueError, match="提出の列が不正"):
        check_submission_frame(frame, cols)


def test_inference_core_source_is_extracted_between_markers() -> None:
    """推論コアの切り出しが、マーカーの中身だけを返すこと。"""
    from export import CORE_BEGIN_MARKER, CORE_END_MARKER, inference_core_source

    core = inference_core_source()
    assert CORE_BEGIN_MARKER not in core
    assert CORE_END_MARKER not in core
    assert "def series_order_from_tags(" in core
    assert "def check_submission_frame(" in core
    # docstring の説明文（マーカーの外）は入らない
    assert "2 つのモード" not in core


def test_generated_notebooks_share_the_same_inference_core() -> None:
    """parity と submit の Notebook が、同じ推論コアを同じ文字列で含むこと。

    これが `execution_path_parity` の静的な側の保証にあたる
    （画素が実際に一致することは Kaggle 上の parity 実行で確かめる）。
    """

    from data import COMPETITION_DIR
    from export import CORE_BEGIN_MARKER, CORE_END_MARKER, inference_core_source

    core = inference_core_source()
    seen: list[str] = []
    for mode in ("parity", "submit"):
        path = COMPETITION_DIR / "notebooks" / mode / "submit.ipynb"
        if not path.is_file():
            pytest.skip(f"{mode} の Notebook が未生成です")
        nb = json.loads(path.read_text(encoding="utf-8"))
        cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(cells) == 1
        raw = cells[0]["source"]
        src = "".join(raw) if isinstance(raw, list) else str(raw)
        ast.parse(src)
        embedded = src.split(CORE_BEGIN_MARKER, 1)[1].split(CORE_END_MARKER, 1)[0].strip("\n")
        assert embedded == core, f"{mode} の推論コアが inference_core.py と違います"
        seen.append(mode)
    assert seen, "Notebook を 1 つも検査していません"


def test_checkpoint_structure_matches_what_the_notebook_expects() -> None:
    """保存形式が `{"state_dict", "recipe", "fold"}` であること。

    **この検査がなかったために Kaggle で 1 回落ちた。** 生成した Notebook が
    辞書全体を `load_state_dict` に渡していた。保存側（`experiment.py`）と
    読み込み側（`export.py` が生成する Notebook）の食い違いを、ここで捕まえる。
    """
    import torch
    from checkpoint_audit import checkpoint_paths
    from export import resolve_weights_run

    try:
        run_id = resolve_weights_run()
        paths = checkpoint_paths(run_id)
    except FileNotFoundError:
        pytest.skip("選定記録またはチェックポイントが手元にありません")

    for fold, path in enumerate(paths):
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        assert sorted(state) == ["fold", "recipe", "state_dict"]
        assert int(state["fold"]) == fold
        assert state["recipe"]["recipe"] == run_id
        # 辞書全体ではなく state_dict の中にパラメータが入っている
        assert any(k.startswith("backbone.") for k in state["state_dict"])


def test_verify_checkpoints_load_locally_rejects_wrong_recipe() -> None:
    """異常対照: チェックポイントの recipe が設定と食い違うと落ちる。"""
    from dataclasses import replace as dc_replace

    from checkpoint_audit import checkpoint_paths
    from experiment import RECIPES
    from export import resolve_weights_run, verify_checkpoints_load_locally

    try:
        run_id = resolve_weights_run()
        checkpoint_paths(run_id)
    except FileNotFoundError:
        pytest.skip("選定記録またはチェックポイントが手元にありません")

    # 正常系は通る
    assert verify_checkpoints_load_locally(RECIPES[run_id])["n_folds"] == 5
    # pool_mode を変えると、チェックポイントの recipe と食い違って落ちる
    wrong = dc_replace(RECIPES[run_id], pool_mode="gru")
    with pytest.raises(ValueError, match="pool_mode が設定と違います"):
        verify_checkpoints_load_locally(wrong)


def _sample_frame(patient_ids: list[int], columns: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame({"patient_id": patient_ids})
    for column in columns:
        frame[column] = 0.5
    return frame


def _prediction_frame(patient_ids: list[int], columns: list[str]) -> pd.DataFrame:
    """群ごとに行和 1 になる予測を作る。"""
    frame = pd.DataFrame({"patient_id": patient_ids})
    for group in ALL_GROUPS:
        names = [c for c in columns if c.startswith(f"{group}_")]
        for column in names:
            frame[column] = 1.0 / len(names)
        # 端数を healthy 列で吸収して、行和をちょうど 1 にする
        rest = frame[names[1:]].to_numpy(dtype=float).sum(axis=1)
        frame[names[0]] = 1.0 - rest
    return frame[["patient_id", *columns]]


def test_align_to_sample_submission_reorders_to_the_sample_order() -> None:
    """正常対照: 順序が違っても sample の順に並べ替えられる。"""
    columns = list(target_columns())
    sample = _sample_frame([30, 10, 20], columns)
    prediction = _prediction_frame([10, 20, 30], columns)
    aligned = align_to_sample_submission(prediction, sample, columns)
    assert aligned["patient_id"].tolist() == [30, 10, 20]


def test_align_rejects_a_missing_patient() -> None:
    """異常対照: タグ表から患者が欠けていると落ちる。

    **これが今回の指摘の核心。** 公開テストは 3 患者しかないので、
    Notebook が COMPLETE したことは隠しテストの網羅性を保証しない。
    """
    columns = list(target_columns())
    sample = _sample_frame([10, 20, 30], columns)
    prediction = _prediction_frame([10, 20], columns)
    with pytest.raises(ValueError, match="予測に無い患者がいます"):
        align_to_sample_submission(prediction, sample, columns)


def test_align_rejects_an_unknown_patient() -> None:
    """異常対照: sample に無い患者を予測していると落ちる。"""
    columns = list(target_columns())
    sample = _sample_frame([10, 20], columns)
    prediction = _prediction_frame([10, 20, 99], columns)
    with pytest.raises(ValueError, match="sample に無い患者"):
        align_to_sample_submission(prediction, sample, columns)


def test_align_rejects_duplicated_patients() -> None:
    """異常対照: 予測側に重複があると落ちる。"""
    columns = list(target_columns())
    sample = _sample_frame([10, 20], columns)
    prediction = _prediction_frame([10, 10], columns)
    with pytest.raises(ValueError, match="予測の patient_id が重複"):
        align_to_sample_submission(prediction, sample, columns)


def test_check_submission_frame_rejects_group_sums_off_one() -> None:
    """異常対照: 群の行和が 1 から外れていると落ちる（以前は検査していなかった）。"""
    columns = list(target_columns())
    frame = _prediction_frame([10, 20], columns)
    groups = {group: [c for c in columns if c.startswith(f"{group}_")] for group in ALL_GROUPS}
    # 正常対照
    report = check_submission_frame(frame, columns, groups=groups)
    assert report["max_group_sum_deviation"] < 1e-9
    # spleen の行和を崩す
    broken = frame.copy()
    broken["spleen_healthy"] = broken["spleen_healthy"] * 0.5
    with pytest.raises(ValueError, match="spleen の行和"):
        check_submission_frame(broken, columns, groups=groups)


def test_slice_paths_require_the_matching_patient() -> None:
    """異常対照: 系列 ID が合っていても患者が違えば落ちる。

    以前は系列 ID だけで絞っていたので、別患者の系列を引き当てられた。
    """
    tags = pd.DataFrame(
        {
            "SeriesInstanceUID": ["1.2.3.100", "1.2.3.100"],
            "ImagePositionPatient": ["[0.0, 0.0, 10.0]", "[0.0, 0.0, 5.0]"],
            "InstanceNumber": [1, 2],
            "PatientID": [7, 7],
        }
    )
    order = series_order_from_tags(tags)
    assert slice_paths_for_series(order, 100, Path("/images"), 7)
    with pytest.raises(ValueError, match="患者 8 の系列 100"):
        slice_paths_for_series(order, 100, Path("/images"), 8)


def test_slice_paths_keeps_only_existing_files(tmp_path: Path) -> None:
    """実在するスライスだけを返すこと（タグ表に載っていても無ければ飛ばす）。"""
    tags = pd.DataFrame(
        {
            "SeriesInstanceUID": ["1.2.3.100"] * 3,
            "ImagePositionPatient": ["[0,0,30.0]", "[0,0,20.0]", "[0,0,10.0]"],
            "InstanceNumber": [1, 2, 3],
            "PatientID": [7, 7, 7],
        }
    )
    order = series_order_from_tags(tags)
    base = tmp_path / "7" / "100"
    base.mkdir(parents=True)
    (base / "1.dcm").write_bytes(b"x")
    (base / "3.dcm").write_bytes(b"x")
    paths = slice_paths_for_series(order, 100, tmp_path, 7, require_existing=True)
    assert [p.name for p in paths] == ["1.dcm", "3.dcm"]


def test_slice_paths_falls_back_to_the_directory_listing(tmp_path: Path) -> None:
    """ファイル名の規則が違っても、ディレクトリの中身から拾うこと。

    隠しテストで `InstanceNumber`.dcm の規則から外れる系列があっても、
    その 1 系列で全患者を失わないようにするため。
    """
    tags = pd.DataFrame(
        {
            "SeriesInstanceUID": ["1.2.3.100"] * 2,
            "ImagePositionPatient": ["[0,0,20.0]", "[0,0,10.0]"],
            "InstanceNumber": [1, 2],
            "PatientID": [7, 7],
        }
    )
    order = series_order_from_tags(tags)
    base = tmp_path / "7" / "100"
    base.mkdir(parents=True)
    z_of = {"00010.dcm": 10.0, "00002.dcm": 20.0}
    for name in z_of:
        (base / name).write_bytes(b"x")

    class Header:
        def __init__(self, z: float) -> None:
            self.ImagePositionPatient = [0.0, 0.0, z]

    paths = slice_paths_for_series(
        order,
        100,
        tmp_path,
        7,
        require_existing=True,
        read_dicom=lambda s: Header(z_of[Path(s).name]),
    )
    # Z 降順なので 00002(20.0) → 00010(10.0)
    assert [p.name for p in paths] == ["00002.dcm", "00010.dcm"]


def test_slice_paths_raise_when_the_directory_is_empty(tmp_path: Path) -> None:
    """異常対照: 1 枚も無ければ落ちる（空の予測を作らない）。"""
    tags = pd.DataFrame(
        {
            "SeriesInstanceUID": ["1.2.3.100"],
            "ImagePositionPatient": ["[0,0,10.0]"],
            "InstanceNumber": [1],
            "PatientID": [7],
        }
    )
    order = series_order_from_tags(tags)
    (tmp_path / "7" / "100").mkdir(parents=True)
    with pytest.raises(SeriesDataError, match="DICOM がありません"):
        slice_paths_for_series(order, 100, tmp_path, 7, require_existing=True)


def test_fallback_prior_is_the_weighted_occurrence_constant() -> None:
    """補完に使う定数が、E00 と同じ加重出現割合であること。

    一様やゼロで埋めると損失が跳ね上がる。**CV で 0.626998 を出した定数**と
    同じ計算規則であることを、独立に組み立てた期待値で確かめる。

    **合成ラベルで検査する**（レビュー指摘 P1-2）。以前は `load_labels()` を
    呼んでいたので、公式データを置いていない環境ではこの検査が動かなかった。
    """
    from baseline import group_constant
    from export import fallback_prior

    labels = _synthetic_labels()
    prior = fallback_prior(labels)
    for group in ALL_GROUPS:
        expected = group_constant(labels, group, prior="weighted")
        for column, value in zip(group_columns(group), expected, strict=True):
            assert prior[column] == pytest.approx(float(value), abs=1e-12)
        # 群ごとに行和 1
        total = sum(prior[c] for c in group_columns(group))
        assert total == pytest.approx(1.0, abs=1e-9)


def test_group_sum_tolerance_accepts_float32_rounding() -> None:
    """float32 の群内正規化による丸め（約 1.3e-07）を通すこと。

    **許容差を 1e-9 にしたら公開テストで実際に落ちた**
    （`bowel の行和が 1 から離れています: 最大ずれ 5.96e-08`）。
    モデルの出力は float32 なので、正規化の直後でも行和はこの程度ずれる。
    採点側が拒否するのは行和 0 のような壊れ方なので、丸めは通す。
    """
    cols = ["g_a", "g_b", "g_c"]
    values = np.array([0.6825787425041199, 0.26042768359184265, 0.05699370428919792])
    frame = pd.DataFrame({"patient_id": [1]})
    for position, column in enumerate(cols):
        frame[column] = [values[position]]
    groups = {"g": cols}
    deviation = abs(float(values.sum()) - 1.0)
    assert deviation > 1e-8, "この値は丸めずれを含んでいる必要がある"

    report = check_submission_frame(frame, cols, groups=groups)
    assert report["max_group_sum_deviation"] == pytest.approx(deviation, abs=1e-12)

    # 異常対照: 本当に壊れた行和は、許容差を広げても落ちる
    broken = frame.copy()
    broken["g_a"] = 0.1
    with pytest.raises(ValueError, match="g の行和"):
        check_submission_frame(broken, cols, groups=groups)


def test_parse_tag_table_drops_broken_patient_ids() -> None:
    """異常対照: 患者 ID が欠損した行を落とすこと。

    **落とさないと patient_series_map の astype("int64") が IntCastingNaNError で
    落ち、系列単位の例外処理より前なので Notebook 全体が止まる**
    （レビュー指摘 P2-2 の反例を再現してから直した）。
    """
    tags = pd.DataFrame(
        {
            "SeriesInstanceUID": ["1.2.3.10", "1.2.3.11", "1.2.3.12"],
            "ImagePositionPatient": ["[0,0,10.0]", "[0,0,20.0]", "[0,0,30.0]"],
            "InstanceNumber": [1, 2, np.nan],
            "PatientID": [7, np.nan, 8],
        }
    )
    order, report = parse_tag_table(tags, strict=False)
    assert report["dropped_patient_id"] == 1
    assert report["dropped_instance_number"] == 1
    assert report["dropped"] == 2
    # ここが通ることがこのテストの主眼
    assert patient_series_map(order) == {7: [10]}


def test_parse_tag_table_counts_duplicate_instance_numbers() -> None:
    """同じ患者・系列に同じ InstanceNumber が 2 行あれば数えて 1 行にすること。"""
    tags = pd.DataFrame(
        {
            "SeriesInstanceUID": ["1.2.3.10"] * 3,
            "ImagePositionPatient": ["[0,0,30.0]", "[0,0,20.0]", "[0,0,10.0]"],
            "InstanceNumber": [1, 1, 2],
            "PatientID": [7, 7, 7],
        }
    )
    order, report = parse_tag_table(tags, strict=False)
    assert report["duplicate_instance_numbers"] == 1
    assert len(order) == 2


def test_order_paths_by_position_uses_z_not_filenames() -> None:
    """ディレクトリから拾い直すとき、名前順ではなく Z 降順に並べること。

    学習時の並びは Z 降順（頭側 → 尾側）なので、名前の昇順では一致しない
    （レビュー指摘 P2-2）。名前順と Z 順が食い違う値で確かめる。
    """

    class Header:
        def __init__(self, z: float) -> None:
            self.ImagePositionPatient = [0.0, 0.0, z]

    # 名前の昇順は 00002, 00005, 00010。Z 降順は 00010(30), 00002(20), 00005(10)。
    z_of = {"00010.dcm": 30.0, "00002.dcm": 20.0, "00005.dcm": 10.0}
    paths = [Path(name) for name in z_of]
    ordered = order_paths_by_position(paths, read_dicom=lambda s: Header(z_of[Path(s).name]))
    assert [p.name for p in ordered] == ["00010.dcm", "00002.dcm", "00005.dcm"]
    assert [p.name for p in ordered] != sorted(z_of)


def test_order_paths_refuses_when_z_is_unavailable() -> None:
    """異常対照: Z を読めなければ落ちる（名前順で代用しない）。

    読み取り境界なので `SeriesDataError`。この 1 系列だけを飛ばしてよい。
    """
    with pytest.raises(SeriesDataError, match="ImagePositionPatient"):
        order_paths_by_position([Path("1.dcm")], read_dicom=lambda s: object())


def test_order_paths_refuses_without_a_reader() -> None:
    """異常対照: read_dicom が無ければ落ちる。"""
    with pytest.raises(ValueError, match="read_dicom"):
        order_paths_by_position([Path("1.dcm")])


# --- 合成証跡と、本番 run_submit() の抽出 ---------------------------------
# **公式データ・GPU・実験成果物を使わずに本番の判定を通す**（レビュー指摘 P1-2）。


def _synthetic_labels(rows: int = 200) -> pd.DataFrame:
    """公式ラベルの代わりに使う合成ラベル。群ごとに水準が 1 つだけ立つ。"""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"patient_id": list(range(rows))})
    for group in ALL_GROUPS:
        names = list(group_columns(group))
        pick = rng.integers(0, len(names), size=rows)
        for index, column in enumerate(names):
            frame[column] = (pick == index).astype("int64")
    return frame


def _synthetic_prior() -> dict[str, float]:
    """群ごとに行和 1 の定数。`fallback_prior` の計算規則は別のテストで見る。"""
    prior: dict[str, float] = {}
    for group in ALL_GROUPS:
        names = group_columns(group)
        for column in names:
            prior[column] = 1.0 / len(names)
    return prior


def _is_constant_assignment(node: ast.stmt) -> bool:
    """全て大文字の名前への代入か（Notebook の定数だけを拾うため）。"""
    if isinstance(node, ast.Assign):
        targets: list[ast.expr] = list(node.targets)
    elif isinstance(node, ast.AnnAssign):
        targets = [node.target]
    else:
        return False
    names = [t.id for t in targets if isinstance(t, ast.Name)]
    return bool(names) and all(name.upper() == name for name in names)


def _submit_namespace() -> dict[str, object]:
    """生成した提出 Notebook から `run_submit()` を**そのまま**取り出す。

    トップレベルの副作用（wheel の照合、pip install、root の解決、推論の実行）は
    読み込まず、関数・クラス・定数だけを名前空間に入れる。`run_submit` の本文は
    本番 Notebook と同一のソースなので、ここでの異常対照は本番経路の検査になる。
    """
    from experiment import RECIPES
    from export import build_inference_source

    recipe = sorted(RECIPES)[0]
    cfg = RECIPES[recipe]
    source = build_inference_source(
        cfg=cfg,
        mode="submit",
        model_sha256s={f"{recipe}_fold{fold}.pt": "0" * 64 for fold in range(5)},
        parity=[],
        prior=_synthetic_prior(),
    )
    tree = ast.parse(source)
    kept = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))
        or _is_constant_assignment(node)
    ]
    module = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, object] = {"__name__": "submit_under_test"}
    exec(compile(module, "<submit>", "exec"), namespace)
    assert "run_submit" in namespace
    return namespace


def _probe_tags(patients: int) -> pd.DataFrame:
    """患者 1 人 1 系列・1 スライスのタグ表。"""
    return pd.DataFrame(
        {
            "SeriesInstanceUID": [f"1.2.3.{100 + i}" for i in range(patients)],
            "ImagePositionPatient": ["[0.0, 0.0, 1.0]"] * patients,
            "InstanceNumber": [1] * patients,
            "PatientID": list(range(1, patients + 1)),
        }
    )


def _prepare_submit_namespace(
    namespace: dict[str, object],
    root: Path,
    *,
    patients: int,
    model: object,
    slice_report: dict[str, object] | None = None,
    failing_patients: set[int] | None = None,
) -> None:
    """データ段階を差し替え、モデルだけを注入点として残す。"""
    import torch

    columns = list(namespace["TARGET_COLUMNS"])  # type: ignore[call-overload]
    sample = pd.DataFrame({"patient_id": list(range(1, patients + 1))})
    for column in columns:
        sample[column] = 0.0
    sample.to_csv(root / "sample_submission.csv", index=False)

    report = slice_report or {
        "expected_slices": 1,
        "present_slices": 1,
        "missing_slices": 0,
        "missing_ratio": 0.0,
        "source": "tag_table",
    }
    failing = failing_patients or set()

    def _resolve(order: object, series_id: int, images_root: Path, patient_id: int, **_: object):
        if int(patient_id) in failing:
            raise namespace["SeriesDataError"](f"DICOM が壊れています: {series_id}")  # type: ignore[operator]
        return [Path("stub.dcm")], dict(report)

    namespace["load_fold_models"] = lambda _device: [model]
    namespace["read_tags"] = lambda _root, _split: _probe_tags(patients)
    namespace["resolve_series_slices"] = _resolve
    namespace["prepare_series_jpegs"] = lambda *_a, **_k: ([b""], {"sampled_indices": [0]})
    namespace["decode_slices"] = lambda *_a, **_k: np.zeros((1, 8, 8), dtype=np.uint8)
    namespace["to_model_input"] = lambda *_a, **_k: torch.zeros((1, 3, 8, 8))


class _FailingModel:
    """モデル側の実装例外を再現する（レビューが報告した異常対照そのもの）。"""

    def __call__(self, _tensor: object) -> object:
        raise AttributeError("model has no attribute head")


def _good_model(width: int) -> object:
    import torch

    class _Model:
        def __call__(self, _tensor: object) -> object:
            return torch.zeros((1, width))

    return _Model()


def test_submit_stops_when_the_model_itself_raises(tmp_path: Path, monkeypatch: object) -> None:
    """異常対照: モデルの実装例外は系列失敗に落とさず、提出を作らずに止まること。

    **レビューが本番 `run_submit()` で再現した問題そのもの**（指摘 P1-1）。
    以前は DICOM 読みからモデル推論・softmax までが 1 つの `try` に入り、
    `is_recoverable()` が `AttributeError` を「データ由来」と判定していたので、
    全患者でモデルが壊れていても 1%・2% の上限に触れず submission.csv が出来た。
    """
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # type: ignore[attr-defined]
    monkeypatch.chdir(tmp_path)  # type: ignore[attr-defined]
    namespace = _submit_namespace()
    _prepare_submit_namespace(namespace, tmp_path, patients=5, model=_FailingModel())

    with pytest.raises(AttributeError, match="head"):
        namespace["run_submit"](tmp_path)  # type: ignore[operator]
    assert not (tmp_path / "submission.csv").exists(), "壊れたモデルで提出が作られました"


def test_submit_fills_only_data_failures(tmp_path: Path, monkeypatch: object) -> None:
    """正常対照: データが読めない系列だけが補完され、提出が出来ること。"""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # type: ignore[attr-defined]
    monkeypatch.chdir(tmp_path)  # type: ignore[attr-defined]
    namespace = _submit_namespace()
    width = len(list(namespace["TARGET_COLUMNS"]))  # type: ignore[call-overload]
    _prepare_submit_namespace(
        namespace,
        tmp_path,
        patients=200,
        model=_good_model(width),
        failing_patients={7},
    )

    namespace["run_submit"](tmp_path)  # type: ignore[operator]
    frame = pd.read_csv(tmp_path / "submission.csv")
    assert len(frame) == 200
    report = json.loads((tmp_path / "fallback_report.json").read_text(encoding="utf-8"))
    assert report["patients_filled_with_prior"] == 1
    assert report["series_failures"] == 1
    assert report["limits"]["series_counts"]["complete"] == 199


def test_submit_refuses_when_too_many_patients_are_filled(
    tmp_path: Path, monkeypatch: object
) -> None:
    """異常対照: 補完した患者が 1% を超えたら、定数予測を提出せずに止まること。"""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # type: ignore[attr-defined]
    monkeypatch.chdir(tmp_path)  # type: ignore[attr-defined]
    namespace = _submit_namespace()
    width = len(list(namespace["TARGET_COLUMNS"]))  # type: ignore[call-overload]
    _prepare_submit_namespace(
        namespace,
        tmp_path,
        patients=200,
        model=_good_model(width),
        failing_patients=set(range(1, 11)),
    )

    with pytest.raises(RuntimeError, match="補完した患者が多すぎます"):
        namespace["run_submit"](tmp_path)  # type: ignore[operator]
    assert not (tmp_path / "submission.csv").exists()


def test_submit_refuses_when_slices_are_missing_everywhere(
    tmp_path: Path, monkeypatch: object
) -> None:
    """異常対照: スライスが欠けたまま推論した系列が多すぎれば止まること。

    以前は「99/100 枚欠けていても推論できれば正常系列」で、患者 1%・系列 2% の
    どちらの上限にも触れなかった（レビュー指摘 P2-2）。
    """
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # type: ignore[attr-defined]
    monkeypatch.chdir(tmp_path)  # type: ignore[attr-defined]
    namespace = _submit_namespace()
    width = len(list(namespace["TARGET_COLUMNS"]))  # type: ignore[call-overload]
    _prepare_submit_namespace(
        namespace,
        tmp_path,
        patients=200,
        model=_good_model(width),
        slice_report={
            "expected_slices": 100,
            "present_slices": 60,
            "missing_slices": 40,
            "missing_ratio": 0.4,
            "source": "tag_table_partial",
        },
    )

    with pytest.raises(RuntimeError, match="スライスが欠けた系列が多すぎます"):
        namespace["run_submit"](tmp_path)  # type: ignore[operator]
    assert not (tmp_path / "submission.csv").exists()


def test_resolve_series_slices_counts_missing_files(tmp_path: Path) -> None:
    """一部のスライスが無いとき、欠落の内訳を返すこと。"""
    tags = pd.DataFrame(
        {
            "SeriesInstanceUID": ["1.2.3.100"] * 4,
            "ImagePositionPatient": [f"[0,0,{z}.0]" for z in (4, 3, 2, 1)],
            "InstanceNumber": [1, 2, 3, 4],
            "PatientID": [7] * 4,
        }
    )
    order = series_order_from_tags(tags)
    base = tmp_path / "7" / "100"
    base.mkdir(parents=True)
    for name in ("1.dcm", "2.dcm", "3.dcm"):
        (base / name).write_bytes(b"x")

    paths, report = resolve_series_slices(order, 100, tmp_path, 7, require_existing=True)
    assert len(paths) == 3
    assert report["expected_slices"] == 4
    assert report["missing_slices"] == 1
    assert report["source"] == "tag_table_partial"


def test_resolve_series_slices_refuses_mostly_missing_series(tmp_path: Path) -> None:
    """異常対照: 大半が欠けた系列は、正常系列として通さないこと。"""
    tags = pd.DataFrame(
        {
            "SeriesInstanceUID": ["1.2.3.100"] * 10,
            "ImagePositionPatient": [f"[0,0,{z}.0]" for z in range(10, 0, -1)],
            "InstanceNumber": list(range(1, 11)),
            "PatientID": [7] * 10,
        }
    )
    order = series_order_from_tags(tags)
    base = tmp_path / "7" / "100"
    base.mkdir(parents=True)
    (base / "1.dcm").write_bytes(b"x")

    with pytest.raises(SeriesDataError, match="スライス欠落が多すぎます"):
        resolve_series_slices(order, 100, tmp_path, 7, require_existing=True, max_missing_ratio=0.5)


def test_parse_tag_table_counts_series_that_vanished(tmp_path: Path) -> None:
    """タグ解析で全行が落ちた系列を数えること。

    数えていないと、その系列は `mapping` にも失敗一覧にも現れず、
    系列失敗率の分母からも分子からも消える（レビュー指摘 P2-2）。
    """
    del tmp_path
    tags = pd.DataFrame(
        {
            "SeriesInstanceUID": ["1.2.3.10", "1.2.3.11", "1.2.3.11"],
            "ImagePositionPatient": ["[0,0,1.0]", "[0,0,x]", "[0,0,y]"],
            "InstanceNumber": [1, 1, 2],
            "PatientID": [1, 1, 1],
        }
    )
    _order, report = parse_tag_table(tags, strict=False)
    assert report["series_in_table"] == 2
    assert report["series_kept"] == 1
    assert report["series_dropped"] == 1


# --- P2-2 回帰テスト: タグ解析で部分的に消えたスライスの欠落計数 ---------------


def test_partial_tag_drop_of_99_of_100_slices_is_rejected(tmp_path: Path) -> None:
    """P2-2 異常対照（レビュー反例そのもの）: 100 スライス中 99 行の Z が非有限なら拒否する。

    以前は parse_tag_table で落ちた行を差し引いた後の 1 行を期待スライス数にしてしまい、
    「期待 1・実在 1・欠落 0%」の正常系列として通していた。
    """
    ipp = ["[0.0, 0.0, 100.0]"] + ["[0.0, 0.0, nan]"] * 99
    tags = pd.DataFrame(
        {
            "SeriesInstanceUID": ["1.2.3.100"] * 100,
            "ImagePositionPatient": ipp,
            "InstanceNumber": list(range(1, 101)),
            "PatientID": [7] * 100,
        }
    )
    order, tag_report = parse_tag_table(tags, strict=False)
    assert tag_report["rows"] == 100
    assert tag_report["dropped"] == 99
    assert tag_report["kept"] == 1
    assert tag_report["series_dropped"] == 0

    base = tmp_path / "7" / "100"
    base.mkdir(parents=True)
    (base / "1.dcm").write_bytes(b"x")

    # 上限なしなら内訳に 99/100 欠落（99%）が記録される
    paths, report = resolve_series_slices(order, 100, tmp_path, 7, require_existing=True)
    assert len(paths) == 1
    assert report["expected_slices"] == 100
    assert report["tag_dropped_slices"] == 99
    assert report["present_slices"] == 1
    assert report["missing_files"] == 0
    assert report["missing_slices"] == 99
    assert report["missing_ratio"] == pytest.approx(0.99, abs=1e-12)
    assert report["source"] == "tag_table_partial"

    # 本番の 50% 上限を掛けると SeriesDataError で拒否される
    with pytest.raises(SeriesDataError, match="スライス欠落が多すぎます"):
        resolve_series_slices(order, 100, tmp_path, 7, require_existing=True, max_missing_ratio=0.5)


def test_tag_drop_and_missing_files_combine_while_duplicates_stay_distinct(tmp_path: Path) -> None:
    """P2-2: タグ解析欠落と実ファイル欠落を合算し、重複 InstanceNumber は欠落から区別する。"""
    # 元表 12 行:
    # - InstanceNumber 1 が重複（2 行）→ 重複 1 行は期待数から除外（期待 11 スライス）
    # - InstanceNumber 10, 11 は Z が非有限でタグ解析から除外（タグ欠落 2）
    # - 残る 9 枚のうち、実ファイルは 7 枚だけ存在（ファイル欠落 2）
    # 合計欠落は 4 / 11。
    rows = [
        ("1.2.3.200", "[0,0,10.0]", 1, 7),
        ("1.2.3.200", "[0,0,9.5]", 1, 7),  # 重複
        *[("1.2.3.200", f"[0,0,{10 - i}.0]", i, 7) for i in range(2, 10)],
        ("1.2.3.200", "[0,0,nan]", 10, 7),  # タグ欠落
        ("1.2.3.200", "[0,0,inf]", 11, 7),  # タグ欠落
    ]
    tags = pd.DataFrame(
        rows, columns=["SeriesInstanceUID", "ImagePositionPatient", "InstanceNumber", "PatientID"]
    )
    order, tag_report = parse_tag_table(tags, strict=False)
    assert tag_report["duplicate_instance_numbers"] == 1
    assert tag_report["dropped"] == 2

    base = tmp_path / "7" / "200"
    base.mkdir(parents=True)
    for idx in range(1, 8):  # 8.dcm, 9.dcm は実ファイル欠落
        (base / f"{idx}.dcm").write_bytes(b"x")

    paths, report = resolve_series_slices(
        order, 200, tmp_path, 7, require_existing=True, max_missing_ratio=0.5
    )
    assert len(paths) == 7
    assert report["expected_slices"] == 11
    assert report["tag_dropped_slices"] == 2
    assert report["missing_files"] == 2
    assert report["missing_slices"] == 4
    assert report["missing_ratio"] == pytest.approx(4 / 11, abs=1e-12)
    assert report["source"] == "tag_table_partial"


# --- P2-3 回帰テスト: DICOM 読み取り境界の例外分類 ----------------------------


def test_dicom_read_boundary_propagates_memory_error_and_unexpected_errors(tmp_path: Path) -> None:
    """P2-3 異常対照: MemoryError や実装・依存例外は SeriesDataError に変換せず伝播させる。"""
    from ct_prep import CtPrepSpec
    from inference_core import prepare_series_jpegs

    dcm = tmp_path / "1.dcm"
    dcm.write_bytes(b"x")

    def _oom(_path: str) -> object:
        raise MemoryError("allocator failed")

    def _decoder_bug(_path: str) -> object:
        raise RuntimeError("gdcm backend crashed")

    with pytest.raises(MemoryError, match="allocator failed"):
        order_paths_by_position([dcm], read_dicom=_oom)
    with pytest.raises(MemoryError, match="allocator failed"):
        prepare_series_jpegs([dcm], CtPrepSpec(), read_dicom=_oom, num_slices=2)

    with pytest.raises(RuntimeError, match="gdcm backend crashed"):
        order_paths_by_position([dcm], read_dicom=_decoder_bug)
    with pytest.raises(RuntimeError, match="gdcm backend crashed"):
        prepare_series_jpegs([dcm], CtPrepSpec(), read_dicom=_decoder_bug, num_slices=2)


def test_dicom_read_boundary_converts_file_and_metadata_errors_to_series_data_error(
    tmp_path: Path,
) -> None:
    """P2-3 正常対照: ファイル欠落・InvalidDicomError・明示的メタデータ不正は SeriesDataError になる。"""
    from ct_prep import CtPrepSpec
    from inference_core import prepare_series_jpegs
    from pydicom.errors import InvalidDicomError

    dcm = tmp_path / "1.dcm"
    dcm.write_bytes(b"x")

    with pytest.raises(SeriesDataError, match="DICOM を読めません"):
        order_paths_by_position([dcm], read_dicom=lambda _p: (_ for _ in ()).throw(OSError("io")))
    with pytest.raises(SeriesDataError, match="DICOM を読めません"):
        order_paths_by_position(
            [dcm], read_dicom=lambda _p: (_ for _ in ()).throw(InvalidDicomError("bad magic"))
        )

    class _BadZ:
        ImagePositionPatient = (0.0, 0.0, "not-a-number")

    with pytest.raises(SeriesDataError, match="数値ではありません"):
        order_paths_by_position([dcm], read_dicom=lambda _p: _BadZ())

    class _NoPixel:
        pass

    with pytest.raises(SeriesDataError, match="PixelData がありません"):
        prepare_series_jpegs([dcm], CtPrepSpec(), read_dicom=lambda _p: _NoPixel(), num_slices=2)


def test_submit_stops_on_memory_error_inside_dicom_read(
    tmp_path: Path, monkeypatch: object
) -> None:
    """P2-3 本番経路の異常対照: `run_submit()` で DICOM 読み取りが MemoryError を出したら停止する。"""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # type: ignore[attr-defined]
    monkeypatch.chdir(tmp_path)  # type: ignore[attr-defined]
    namespace = _submit_namespace()
    width = len(list(namespace["TARGET_COLUMNS"]))  # type: ignore[call-overload]
    _prepare_submit_namespace(namespace, tmp_path, patients=5, model=_good_model(width))

    # prepare_series_jpegs はスタブせず、本番の prepare_series_jpegs + 異常な read_dicom を通す
    from ct_prep import CtPrepSpec
    from inference_core import prepare_series_jpegs

    dcm = tmp_path / "stub.dcm"
    dcm.write_bytes(b"x")

    def _oom(_path: str) -> object:
        raise MemoryError("allocator failed")

    namespace["resolve_series_slices"] = lambda *_a, **_k: (
        [dcm],
        {
            "expected_slices": 1,
            "present_slices": 1,
            "missing_slices": 0,
            "missing_ratio": 0.0,
            "source": "tag_table",
        },
    )
    namespace["prepare_series_jpegs"] = lambda paths, _spec, **_k: prepare_series_jpegs(
        paths, CtPrepSpec(), read_dicom=_oom, num_slices=2
    )

    with pytest.raises(MemoryError, match="allocator failed"):
        namespace["run_submit"](tmp_path)  # type: ignore[operator]
    assert not (tmp_path / "submission.csv").exists(), "MemoryError 後に提出が作られました"


def test_submit_notebook_load_fold_models_accepts_current_attempt_and_rejects_mismatch(
    tmp_path: Path, monkeypatch: object
) -> None:
    """P2-1 本番 Notebook の検証規則: 生成された `load_fold_models` が新形式と attempt を処理する。"""
    import hashlib

    import torch
    from experiment import RECIPES
    from export import build_inference_source
    from torch import nn

    cfg = RECIPES["E06"]
    run_id = "E06-r2"

    class _StubTraumaModel(nn.Module):
        def __init__(self, *, backbone: str, pool_mode: str, pretrained: bool = False) -> None:
            super().__init__()
            del backbone, pool_mode, pretrained
            self.head = nn.Linear(4, 13)

    state_dict = _StubTraumaModel(backbone="x", pool_mode="max").state_dict()
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    shas: dict[str, str] = {}
    for fold in range(5):
        name = f"{run_id}_fold{fold}.pt"
        path = model_dir / name
        torch.save(
            {"state_dict": state_dict, "recipe": cfg.to_dict(), "fold": fold, "run_id": run_id},
            path,
        )
        shas[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    source = build_inference_source(
        cfg=cfg,
        mode="submit",
        model_sha256s=shas,
        parity=[],
        prior=_synthetic_prior(),
        run_id=run_id,
    )
    tree = ast.parse(source)
    kept = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))
        or _is_constant_assignment(node)
    ]
    module = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, object] = {"__name__": "submit_load_test"}
    exec(compile(module, "<submit_load>", "exec"), namespace)
    namespace["resolve_model_dir"] = lambda: model_dir
    namespace["TraumaModel"] = _StubTraumaModel
    namespace["set_stage"] = lambda _name: None
    namespace["log"] = lambda _msg: None

    monkeypatch.chdir(tmp_path)  # type: ignore[attr-defined]
    loaded = namespace["load_fold_models"](torch.device("cpu"))  # type: ignore[operator]
    assert len(loaded) == 5

    # run_id が違うチェックポイントに差し替えてハッシュも合わせても、run_id 照合で落ちる
    bad_path = model_dir / f"{run_id}_fold0.pt"
    torch.save(
        {"state_dict": state_dict, "recipe": cfg.to_dict(), "fold": 0, "run_id": "E06-r9"},
        bad_path,
    )
    namespace["EXPECTED_MODELS"][f"{run_id}_fold0.pt"] = hashlib.sha256(  # type: ignore[index]
        bad_path.read_bytes()
    ).hexdigest()
    with pytest.raises(ValueError, match="run_id が違います"):
        namespace["load_fold_models"](torch.device("cpu"))  # type: ignore[operator]
