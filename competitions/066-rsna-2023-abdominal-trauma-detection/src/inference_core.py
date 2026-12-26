"""提出 Notebook とローカルで共有する推論経路。

`export.py` はこのモジュールの関数を `inspect.getsource` でそのまま Notebook へ埋め込む。
同じソース文字列を使うので、`execution_path_parity` は「埋め込まれたソースが
このファイルの現在のソースと一致すること」で担保できる。

**派生データ（学習側）との整合について。**
学習に使った縮小シャードは `preprocess_kernel.py` が `train_dicom_tags.parquet` から
Z 座標を取って並べた（`order_source = "train_dicom_tags.parquet"`）。
推論でも同じ経路を使うため、ここでは DICOM ヘッダを直接読まず
`test_dicom_tags.parquet` から並び順を決める。`ct_prep.prepare_series` は
ヘッダ経路なので、推論では使わない（2 つの経路が混ざらないようにする）。

両経路が同じ画素を出すことは、`export.py --mode parity` が生成する Notebook で
train の系列を実際に処理し、派生キャッシュの値と突き合わせて確かめる。
ローカルには生 DICOM を置かない方式なので、この照合は Kaggle 上でしかできない。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# --- BEGIN_INFERENCE_CORE ---


class SeriesDataError(Exception):
    """1 系列のデータそのものが読めないことを表す。

    **これだけがフォールバックを許される例外である。** DICOM の破損、デコード失敗、
    ファイルの欠落、Z を読み直せないことがここに入る。

    モデルの構造違い、チェックポイントの不一致、非有限 logit、CUDA の OOM や
    device 異常、そして想定していない実装例外は**ここに入れない**。
    それらを系列単位で握り潰すと、全患者に共通する実装バグが起きていても
    定数予測で提出が通ってしまい、**E06 の外部評価ではないものを
    E06 の結果として採点させてしまう**（レビュー指摘 P1-2）。

    **分類は例外の型ではなく境界で行う。** 以前は `is_recoverable()` が
    例外メッセージのキーワード（`cuda` / `state_dict` / `shape` …）で
    データ由来かどうかを推測していたが、`model.head` のような実装例外は
    `AttributeError` として素通りし、本番の `run_submit()` に
    「最初の患者だけモデル呼び出しで AttributeError」を注入した異常対照で
    **提出が通ってしまうことを再現した**（レビュー指摘 P1-1）。
    いまは DICOM の読み取り・デコードの直近だけがこの例外に変換され、
    それ以外は型に関わらず伝播する。
    """


CHECKPOINT_KEYS_LEGACY = ("fold", "recipe", "state_dict")
CHECKPOINT_KEYS_CURRENT = ("fold", "recipe", "run_id", "state_dict")
CHECKPOINT_RECIPE_KEYS = ("backbone", "pool_mode", "num_slices", "image_size")


def check_checkpoint_payload(
    state: dict[str, Any],
    *,
    label: str,
    fold: int,
    run_id: str,
    recipe_name: str,
    expected: dict[str, Any],
) -> str:
    """チェックポイントの保存形式と中身を照合する。戻り値は `"current"` / `"legacy"`。

    **新旧形式を明示的に区別する**（レビュー指摘 P2-1）。`experiment.py` は
    `run_id` を足した 4 項目で保存するようになったのに、読み込み側 3 箇所が
    3 項目との完全一致を要求していたので、**いまのコードで学習したチェックポイントを
    いまのコードで読めなかった**。

    - `current`: `{"fold", "recipe", "run_id", "state_dict"}`。`run_id` を照合する
    - `legacy`: `{"fold", "recipe", "state_dict"}`。既存 E06。`run_id` を持たないので
      レシピ名でしか照合できない

    `run_id` と `recipe_name` は `--attempt` で食い違う（`E06-r2` と `E06`）。
    それぞれ別の値として受け取り、別々に照合する。
    """
    keys = tuple(sorted(state))
    if keys == CHECKPOINT_KEYS_CURRENT:
        form = "current"
        if str(state["run_id"]) != run_id:
            raise ValueError(f"{label} の run_id が違います: {state['run_id']} != {run_id}")
    elif keys == CHECKPOINT_KEYS_LEGACY:
        form = "legacy"
    else:
        raise ValueError(f"{label} の保存形式が違います: {list(keys)}")

    if int(state["fold"]) != fold:
        raise ValueError(f"{label} の fold が違います: {state['fold']} != {fold}")

    recipe = state["recipe"]
    if not isinstance(recipe, dict):
        raise ValueError(f"{label} の recipe が辞書ではありません: {type(recipe).__name__}")
    if recipe.get("recipe") != recipe_name:
        raise ValueError(f"{label} の recipe が違います: {recipe.get('recipe')} != {recipe_name}")
    for key in CHECKPOINT_RECIPE_KEYS:
        if key in expected and recipe.get(key) != expected[key]:
            raise ValueError(
                f"{label} の {key} が設定と違います: {recipe.get(key)} != {expected[key]}"
            )

    weights = state["state_dict"]
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"{label} の state_dict が空です")
    return form


def recoverable_read_errors() -> tuple[type[BaseException], ...]:
    """読み取り境界で `SeriesDataError` に変換してよい例外の型。

    **境界の中で起きたことすべてがデータ破損とは限らない**（レビュー指摘 P2-3）。
    `read_dicom` に `MemoryError("allocator failed")` を注入したら、
    `SeriesDataError` に変換されてその系列だけ飛ばされてしまうことを再現した。
    メモリ不足・依存ライブラリの異常・分類できない実装例外は伝播させる。

    変換するのは、ファイルが読めないこと（`OSError`）と、
    pydicom が「DICOM ではない」と明示したこと（`InvalidDicomError`）だけ。
    メタデータの不正はこちらが明示的に `SeriesDataError` を投げる。
    """
    types: list[type[BaseException]] = [SeriesDataError, OSError]
    try:
        from pydicom.errors import InvalidDicomError
    except ImportError:
        pass
    else:
        types.append(InvalidDicomError)
    return tuple(types)


def _as_series_data_error(error: BaseException, message: str) -> BaseException:
    """データ読み取り境界の例外を、変換してよいものだけ `SeriesDataError` にする。

    変換の範囲がそのままフォールバックの範囲になるので、ここを広げると
    実装バグが系列単位で握り潰される。変換しない例外はそのまま返して伝播させる。
    """
    if not isinstance(error, recoverable_read_errors()):
        return error
    return SeriesDataError(f"{message}: {type(error).__name__}: {error}")


def series_order_from_tags(tags: pd.DataFrame, *, strict: bool = True) -> pd.DataFrame:
    """DICOM タグの表から、系列ごとのスライス並び順を決める。

    `preprocess_kernel.py` と同じ規則:
    - `series_id` は `SeriesInstanceUID` の末尾セグメント（P1 で 4,711 件すべて一致を確認済み）
    - Z は `ImagePositionPatient` の 3 要素目。parquet 上では文字列なので自分で切り出す
    - 並びは Z 降順（頭側 → 尾側）、同 Z は `InstanceNumber` 昇順で決定論的にする

    `strict=True`（既定）は 1 行でも壊れていれば落とす。学習側の前処理と
    照合するときはこちらを使う。`strict=False` は壊れた行を落として続ける
    （提出時に使う。内訳は `parse_tag_table` が返す）。
    """
    order, report = parse_tag_table(tags, strict=strict)
    del report
    return order


def parse_tag_table(
    tags: pd.DataFrame, *, strict: bool = True
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """タグ表を並び順つきに整え、落とした行の内訳も返す。

    **なぜ落として続ける道が要るのか。** 提出 60440990 は
    `Notebook Threw Exception` で落ちた。公開テストは 3 患者・各 1 スライスしかなく、
    そこを通ったことは隠しテスト（約 1,100 患者）で通る保証にならない。
    1 行の形式違いで全患者の予測を失うより、その行を落として残りを出す方がよい。

    **ただし黙って落とさない。** 何行をなぜ落としたかを返し、呼び出し側がログに出す。
    """
    out = tags.copy()
    total = len(out)
    report: dict[str, Any] = {"rows": int(total)}

    tail = out["SeriesInstanceUID"].astype(str).str.rsplit(".", n=1).str[-1]
    numeric_uid = tail.str.fullmatch(r"\d+").fillna(False)
    report["dropped_uid_tail"] = int((~numeric_uid).sum())

    text: pd.Series = out["ImagePositionPatient"].astype(str).str.strip("[]").str.split(",")
    arity = text.map(lambda parts: len(parts) if isinstance(parts, list) else 0)
    arity_ok = arity >= 3
    report["dropped_ipp_arity"] = int((~arity_ok).sum())
    third = text.map(
        lambda parts: parts[2] if isinstance(parts, list) and len(parts) >= 3 else None
    )
    z = pd.to_numeric(third, errors="coerce")
    finite_z = np.isfinite(z.to_numpy(dtype="float64", na_value=np.nan))
    report["dropped_z_not_finite"] = int((~finite_z & arity_ok.to_numpy()).sum())

    # 患者 ID。欠損や非整数があると patient_series_map の astype("int64") が
    # IntCastingNaNError で落ち、**系列単位の例外処理より前なので Notebook 全体が止まる**
    # （レビュー指摘 P2-2 の反例で再現した）。ここで落としておく。
    patient = pd.to_numeric(out["PatientID"], errors="coerce")
    patient_ok = np.isfinite(patient.to_numpy(dtype="float64", na_value=np.nan))
    patient_ok &= (patient.to_numpy(dtype="float64", na_value=np.nan) % 1.0) == 0.0
    report["dropped_patient_id"] = int((~patient_ok).sum())

    # InstanceNumber もファイル名に使うので同じ扱いが要る。
    instance = pd.to_numeric(out["InstanceNumber"], errors="coerce")
    instance_ok = np.isfinite(instance.to_numpy(dtype="float64", na_value=np.nan))
    instance_ok &= (instance.to_numpy(dtype="float64", na_value=np.nan) % 1.0) == 0.0
    report["dropped_instance_number"] = int((~instance_ok).sum())

    keep = numeric_uid.to_numpy() & arity_ok.to_numpy() & finite_z & patient_ok & instance_ok
    report["kept"] = int(keep.sum())
    report["dropped"] = int(total - keep.sum())

    # **行だけでなく系列も数える。** 系列の全行が落ちると、その系列は `mapping` に
    # 現れず、フォールバック上限の分母からも分子からも消えてしまう
    # （レビュー指摘 P2-2）。ここで「元の表にあった系列」と「残った系列」を数え、
    # 差を系列失敗として呼び出し側に渡す。
    patient_key = [
        str(int(val)) if ok else str(raw)
        for ok, val, raw in zip(patient_ok, patient, out["PatientID"], strict=True)
    ]
    series_key = tail.astype(str).tolist()
    pairs = pd.DataFrame({"patient": patient_key, "series": series_key})
    report["series_in_table"] = len(pairs.drop_duplicates())
    report["series_kept"] = len(pairs.loc[keep].drop_duplicates())
    report["series_dropped"] = int(report["series_in_table"] - report["series_kept"])
    raw_per_pair = pairs.value_counts()

    if strict and report["dropped"]:
        raise ValueError(
            f"タグ表に壊れた行があります: {report['dropped']} 行"
            f"（UID {report['dropped_uid_tail']} / 要素数 {report['dropped_ipp_arity']}"
            f" / Z {report['dropped_z_not_finite']}"
            f" / 患者 ID {report['dropped_patient_id']}"
            f" / InstanceNumber {report['dropped_instance_number']}）"
        )
    if not keep.any():
        raise ValueError("タグ表の全行が壊れています")

    out = out.loc[keep].copy()
    out["series_id"] = tail.loc[keep].astype("int64")
    out["z"] = z.loc[keep].astype("float64")
    out["PatientID"] = patient.loc[keep].astype("int64")
    out["InstanceNumber"] = instance.loc[keep].astype("int64")

    # 同じ患者・系列に同じ InstanceNumber が 2 行あると、同じファイルを 2 度読む。
    # 落とすのではなく数えて残す（どちらの Z が正しいか決められないため、
    # Z の並びで先に来る方を採る）。
    out = out.sort_values(["series_id", "z", "InstanceNumber"], ascending=[True, False, True])
    duplicated = out.duplicated(subset=["PatientID", "series_id", "InstanceNumber"], keep="first")
    report["duplicate_instance_numbers"] = int(duplicated.sum())
    duplicates_per_pair = out.loc[duplicated].groupby(["PatientID", "series_id"]).size()
    if duplicated.any():
        out = out.loc[~duplicated]

    # **タグ解析の前の患者・系列ごとの行数を持ち越す**（レビュー指摘 P2-2）。
    # これが無いと「100 行のうち 99 行の Z を壊し、正常な 1 枚だけ残す」入力が
    # 「期待 1 枚・実在 1 枚・欠落 0」の正常系列になる。実際の保持率は 1% である。
    # 重複した InstanceNumber は同じファイルを指すので、期待数から差し引く
    # （欠落とは別の事象として `duplicate_instance_numbers` に数えてある）。
    expected = [
        int(raw_per_pair.get((str(pid), str(sid)), 0))
        - int(duplicates_per_pair.get((int(pid), int(sid)), 0))
        for pid, sid in zip(
            out["PatientID"].astype("int64"), out["series_id"].astype("int64"), strict=True
        )
    ]
    out["expected_slices"] = expected
    return out.reset_index(drop=True), report


def patient_series_map(order: pd.DataFrame) -> dict[int, list[int]]:
    """患者 ID → その患者の系列 ID（昇順）。"""
    pairs = order[["PatientID", "series_id"]].drop_duplicates()
    mapping: dict[int, list[int]] = {}
    for patient_id, series_id in zip(
        pairs["PatientID"].astype("int64"), pairs["series_id"].astype("int64"), strict=True
    ):
        mapping.setdefault(int(patient_id), []).append(int(series_id))
    return {pid: sorted(sids) for pid, sids in mapping.items()}


def normalize_group_block(block: np.ndarray) -> np.ndarray:
    """1 群の確率を行和 1 に正規化する。行和 0 は公式 metric が拒否するので弾く。"""
    totals = block.sum(axis=1, keepdims=True)
    if not np.isfinite(totals).all() or (totals <= 0).any():
        raise ValueError("群の確率和が正ではありません")
    return block / totals


def aggregate_series_to_patient(series_probs: np.ndarray, pool: str) -> np.ndarray:
    """1 患者の複数系列の確率を 1 行にまとめる。学習時と同じ集約でなければならない。"""
    if series_probs.ndim != 2 or series_probs.shape[0] < 1:
        raise ValueError(f"(series, targets) が必要です: {series_probs.shape}")
    if pool == "max":
        return series_probs.max(axis=0)
    if pool == "mean":
        return series_probs.mean(axis=0)
    raise ValueError(f"未知の患者集約です: {pool}")


def resolve_series_slices(
    order: pd.DataFrame,
    series_id: int,
    images_root: Path,
    patient_id: int,
    *,
    require_existing: bool = False,
    read_dicom: Callable[[str], Any] | None = None,
    max_missing_ratio: float | None = None,
) -> tuple[list[Path], dict[str, Any]]:
    """1 系列のスライスを、決めた並び順のパス列と欠落の内訳にする。

    ファイル名は DICOM の `SOPInstanceUID` ではなく `InstanceNumber`.dcm である
    （学習側の派生データも同じ規則で読んでいる）。

    `require_existing=True` のときは実ファイルの有無を見る。欠けていれば実在する分だけ、
    1 枚も無ければディレクトリの中身から拾い、`read_dicom` で Z を読み直して
    学習時と同じ Z 降順に並べる。隠しテストでファイル名の規則が違う系列が
    あっても、その 1 系列で全患者を失わないようにするため（提出時のみ使う）。

    **欠落は必ず数えて返す。** 以前は「実在する分だけ返す」だけで、欠落数を
    呼び出し側が数える前提になっていたのに本番の `run_submit()` に計数が無く、
    100 枚のうち 99 枚が欠けていても推論成功として扱われていた
    （レビュー指摘 P2-2）。`max_missing_ratio` を渡すと、その割合を超える欠落は
    `SeriesDataError` にして**正常系列として数えない**。
    """
    rows = order.loc[
        (order["series_id"] == series_id) & (order["PatientID"].astype("int64") == patient_id)
    ]
    if rows.empty:
        raise ValueError(f"患者 {patient_id} の系列 {series_id} がタグ表にありません")
    base = images_root / str(patient_id) / str(series_id)
    paths = [base / f"{int(n)}.dcm" for n in rows["InstanceNumber"]]
    # タグ解析前の期待スライス数（重複 InstanceNumber を除いた元行数）を引き継ぐ。
    # これが無いと、タグ解析で 100 行中 99 行が落ちた系列が「期待 1・欠落 0」の
    # 正常系列になってしまう（レビュー指摘 P2-2）。
    if "expected_slices" in rows.columns:
        expected = max(int(rows["expected_slices"].iloc[0]), len(paths))
    else:
        expected = len(paths)
    tag_dropped = expected - len(paths)
    report: dict[str, Any] = {
        "expected_slices": expected,
        "tag_kept_slices": len(paths),
        "tag_dropped_slices": tag_dropped,
        "present_slices": len(paths),
        "missing_files": 0,
        "missing_slices": tag_dropped,
        "missing_ratio": tag_dropped / max(expected, 1),
        "source": "tag_table_partial" if tag_dropped else "tag_table",
    }
    if not require_existing:
        _reject_excessive_missing(series_id, report, max_missing_ratio)
        return paths, report

    present = [path for path in paths if path.is_file()]
    if not present:
        # 1 枚も無い。ファイル名の規則が違う可能性があるので、ディレクトリの中身から拾う。
        try:
            if not base.is_dir():
                raise FileNotFoundError(f"系列のディレクトリがありません: {base}")
            found = [path for path in base.iterdir() if path.suffix == ".dcm"]
        except OSError as error:
            raise _as_series_data_error(
                error, f"系列 {series_id} のディレクトリを読めません"
            ) from (error)
        if not found:
            raise SeriesDataError(f"系列に DICOM がありません: {base}")
        recovered = order_paths_by_position(found, read_dicom=read_dicom)
        report["present_slices"] = len(recovered)
        report["missing_files"] = len(paths)
        report["missing_slices"] = max(expected - len(recovered), 0)
        report["missing_ratio"] = report["missing_slices"] / max(expected, 1)
        report["source"] = "directory_scan"
        _reject_excessive_missing(series_id, report, max_missing_ratio)
        return recovered, report

    # タグ解析による欠落と実ファイルの欠落を両方計数する。
    missing_files = len(paths) - len(present)
    missing_slices = expected - len(present)
    report["present_slices"] = len(present)
    report["missing_files"] = missing_files
    report["missing_slices"] = missing_slices
    report["missing_ratio"] = missing_slices / max(expected, 1)
    if missing_slices:
        report["source"] = "tag_table_partial"
        _reject_excessive_missing(series_id, report, max_missing_ratio)
    return present, report


def _reject_excessive_missing(
    series_id: int, report: dict[str, Any], max_missing_ratio: float | None
) -> None:
    """欠落が許容割合を超えた系列を、正常系列として通さない。"""
    if max_missing_ratio is None:
        return
    if float(report["missing_ratio"]) > max_missing_ratio:
        raise SeriesDataError(
            f"系列 {series_id} のスライス欠落が多すぎます: "
            f"{report['missing_slices']}/{report['expected_slices']}"
            f"（{report['missing_ratio']:.4f} > {max_missing_ratio}）"
        )


def slice_paths_for_series(
    order: pd.DataFrame,
    series_id: int,
    images_root: Path,
    patient_id: int,
    *,
    require_existing: bool = False,
    read_dicom: Callable[[str], Any] | None = None,
) -> list[Path]:
    """`resolve_series_slices` のパスだけが要るとき（parity 経路とテスト）。"""
    paths, _ = resolve_series_slices(
        order,
        series_id,
        images_root,
        patient_id,
        require_existing=require_existing,
        read_dicom=read_dicom,
    )
    return paths


def order_paths_by_position(
    paths: Sequence[Path], *, read_dicom: Callable[[str], Any] | None = None
) -> list[Path]:
    """ファイル名ではなく `ImagePositionPatient[2]` の降順に並べる。

    **なぜファイル名順ではいけないか。** 学習時の並びは Z 降順（頭側 → 尾側）である。
    ディレクトリから拾い直すとき名前の昇順にすると、Z と無関係な順に並ぶおそれがある
    （レビュー指摘 P2-2）。ヘッダから Z を読み直せるなら、学習時と同じ基準で並べる。

    Z を読めないファイルが 1 枚でもあれば、Z 順は信用できないので
    `SeriesDataError` で上位に返す（**勝手に名前順で代用しない**）。
    `read_dicom` が渡されていないのは呼び出し側の誤りなので `ValueError`。
    """
    if read_dicom is None:
        raise ValueError("Z を読み直すには read_dicom が要ります")
    positions: list[tuple[float, int, Path]] = []
    for index, path in enumerate(sorted(paths, key=lambda item: item.name)):
        # ここが読み取り境界。DICOM が壊れていることだけを SeriesDataError にする。
        try:
            dataset = read_dicom(str(path))
            value = getattr(dataset, "ImagePositionPatient", None)
            if value is None or len(value) < 3:
                raise SeriesDataError(f"ImagePositionPatient を読めません: {path}")
            try:
                z = float(value[2])
            except (TypeError, ValueError) as error:
                raise SeriesDataError(
                    f"ImagePositionPatient[2] が数値ではありません: {path}"
                ) from error
        except SeriesDataError:
            raise
        except Exception as error:
            # 変換してよい型だけ SeriesDataError になる。MemoryError などは
            # そのまま伝播させる（レビュー指摘 P2-3）。
            converted = _as_series_data_error(error, f"DICOM を読めません: {path}")
            if converted is error:
                raise
            raise converted from error
        if not np.isfinite(z):
            raise SeriesDataError(f"ImagePositionPatient[2] が非有限です: {path}")
        positions.append((z, index, path))
    positions.sort(key=lambda item: (-item[0], item[1]))
    return [path for _, _, path in positions]


def prepare_series_jpegs(
    slice_paths: list[Path],
    spec: Any,
    *,
    read_dicom: Any,
    num_slices: int,
) -> tuple[list[bytes], dict[str, Any]]:
    """並び順の決まったスライスから、学習時と同じ JPEG 列を作る。

    **JPEG を経由することが重要。** 学習に使った縮小シャードは quality=90 の JPEG なので、
    推論で生画素をそのまま使うと画素値が変わる。同じ非可逆圧縮を通して初めて一致する。

    **例外の境界。** DICOM の読み取りと画素のデコードだけが `SeriesDataError` になる。
    ウィンドウ処理・JPEG 符号化・スライス抽出はこちらの実装なので、そこで落ちたら
    伝播させる（握り潰すと全系列で同じバグが起きていても提出が通る）。
    """
    from kumite.ct_volume import (
        apply_ct_window_to_u8,
        encode_gray_jpeg,
        sample_slice_indices,
    )

    indices = sample_slice_indices(len(slice_paths), num_slices)
    jpegs: list[bytes] = []
    for index in indices:
        path = slice_paths[index]
        try:
            dataset = read_dicom(str(path))
            if not hasattr(dataset, "PixelData"):
                # メタデータの不正はこちらが明示的に判定する（型による推測に頼らない）。
                raise SeriesDataError(f"PixelData がありません: {path}")
            pixels = dataset.pixel_array
            try:
                slope = float(getattr(dataset, "RescaleSlope", 1.0))
                intercept = float(getattr(dataset, "RescaleIntercept", 0.0))
            except (TypeError, ValueError) as error:
                raise SeriesDataError(
                    f"RescaleSlope/Intercept が数値ではありません: {path}"
                ) from error
            photometric = str(getattr(dataset, "PhotometricInterpretation", "MONOCHROME2"))
        except SeriesDataError:
            raise
        except Exception as error:
            converted = _as_series_data_error(error, f"DICOM をデコードできません: {path}")
            if converted is error:
                raise
            raise converted from error
        windowed = apply_ct_window_to_u8(
            pixels,
            rescale_slope=slope,
            rescale_intercept=intercept,
            window_center=spec.window_center,
            window_width=spec.window_width,
            photometric_interpretation=photometric,
        )
        jpegs.append(encode_gray_jpeg(windowed, spec.image))
    return jpegs, {"total_slices": len(slice_paths), "sampled_indices": indices}


def align_to_sample_submission(
    frame: pd.DataFrame, sample: pd.DataFrame, columns: list[str]
) -> pd.DataFrame:
    """提出を `sample_submission.csv` と完全照合し、sample の順序に並べ替える。

    **なぜ要るのか。** 予測は DICOM タグ表から作った患者一覧に対して生成するので、
    タグ表から患者が 1 人欠けていても、残りが正常なら形の検査は通ってしまう。
    公開テストは 3 患者しかないため、Notebook が COMPLETE したことは
    隠しテストでの患者網羅性の証拠にならない（レビュー指摘 P2-1）。

    照合するのは患者 ID の集合・件数・列構成で、1 つでも食い違えば落とす。
    """
    if list(sample.columns) != ["patient_id", *columns]:
        raise ValueError(f"sample_submission の列が想定と違います: {list(sample.columns)}")
    expected = sample["patient_id"].astype("int64").to_numpy()
    if pd.Series(expected).duplicated().any():
        raise ValueError("sample_submission の patient_id が重複しています")
    got = frame["patient_id"].astype("int64").to_numpy()
    if pd.Series(got).duplicated().any():
        raise ValueError("予測の patient_id が重複しています")

    expected_set = set(int(p) for p in expected)
    got_set = set(int(p) for p in got)
    missing = sorted(expected_set - got_set)
    unknown = sorted(got_set - expected_set)
    if missing:
        raise ValueError(f"予測に無い患者がいます ({len(missing)} 人): {missing[:10]}")
    if unknown:
        raise ValueError(f"sample に無い患者を予測しています ({len(unknown)} 人): {unknown[:10]}")
    if len(got) != len(expected):
        raise ValueError(f"行数が合いません: {len(got)} != {len(expected)}")

    ordered = frame.set_index("patient_id").reindex(expected).reset_index()
    if ordered[columns].isna().to_numpy().any():
        raise ValueError("並べ替えで欠損が生じました")
    return ordered


def check_submission_frame(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    groups: dict[str, list[str]] | None = None,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """提出直前の検査。形・NaN/Inf・確率の範囲・群ごとの行和を、保存の前に見る。

    `groups` は群名 → その群の列名。各群の行和が 1 であることまで見る
    （以前は docstring に書いてあるだけで実装になかった。レビュー指摘 P2-1）。
    本番の提出経路では必ず渡す。`None` は、群の構造を持たない列集合に対する
    形だけの検査（テストの最小ケース）に限る。

    許容差は 1e-6。モデルの出力は float32 なので、群内正規化の直後でも
    行和は 6e-08 ほどずれる（**1e-9 にしたら公開テストで実際に落ちた**）。
    採点側が拒否するのは行和 0 のような壊れ方なので、丸め誤差は通す。
    """
    if list(frame.columns) != ["patient_id", *columns]:
        raise ValueError(f"提出の列が不正です: {list(frame.columns)}")
    values = frame[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("提出に NaN/Inf があります")
    if values.min() < 0.0 or values.max() > 1.0:
        raise ValueError(f"確率が [0, 1] の外です: [{values.min()}, {values.max()}]")
    if frame["patient_id"].duplicated().any():
        raise ValueError("patient_id が重複しています")

    worst = 0.0
    for group, names in (groups or {}).items():
        block = frame[names].to_numpy(dtype=np.float64)
        sums = block.sum(axis=1)
        deviation = float(np.abs(sums - 1.0).max())
        if deviation > tolerance:
            raise ValueError(f"{group} の行和が 1 から離れています: 最大ずれ {deviation}")
        worst = max(worst, deviation)
    return {
        "rows": len(frame),
        "min": float(values.min()),
        "max": float(values.max()),
        "max_group_sum_deviation": worst,
    }


# --- END_INFERENCE_CORE ---
