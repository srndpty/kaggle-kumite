"""Quality Gate v3 の共通契約プリミティブ。

成果物スキーマ（G301）、証跡完全照合（G303）、意味的不変条件・パリティ検査と
検査対象の結合（G304 / G306）、外部・派生資産の隔離と原子的キャッシュ（G307）、
分析 provenance（G308）を標準ライブラリと NumPy のみで提供する。
"""

import csv
import hashlib
import inspect
import json
import linecache
import math
import os
import re
import shutil
import tempfile
import time
import tomllib
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from io import BytesIO, StringIO
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Protocol, TypedDict, cast

import numpy as np

from kumite.provenance import array_sha256, checked_bytes, file_sha256
from kumite.runs import CV_EVIDENCE, QUALITY_GATE_MARKER, RunStore, validate_run_id

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")

GateVersion = Literal[0, 1, 2, 3]
ArtifactRole = Literal[
    "oof",
    "model",
    "submission",
    "holdout_prediction",
    "holdout_evidence",
    "other",
]
_VALID_ARTIFACT_ROLES: frozenset[str] = frozenset(
    {"oof", "model", "submission", "holdout_prediction", "holdout_evidence", "other"}
)
STRUCTURAL_INTERNAL_CHECKS: frozenset[str] = frozenset(
    {
        "artifact_schema",
        "oof_schema",
        "dependency_contract",
        "evidence_reconciliation",
    }
)
STRUCTURAL_CHECKS: frozenset[str] = STRUCTURAL_INTERNAL_CHECKS | frozenset({"export_reload"})
_CONDITIONAL_FLAG_TO_CHECK: Mapping[str, str] = {
    "uses_external_assets": "external_assets",
    "uses_pretrained_model": "model_load",
    "uses_derived_cache": "derived_cache",
    "has_postprocessing": "pre_postprocess",
    "has_dual_execution_path": "execution_path_parity",
}
_CONDITIONAL_CHECK_TO_FLAG: Mapping[str, str] = {
    check: flag for flag, check in _CONDITIONAL_FLAG_TO_CHECK.items()
}
_KNOWN_V3_KEYS: frozenset[str] = frozenset(
    {
        "task_family",
        "uses_external_assets",
        "uses_pretrained_model",
        "uses_derived_cache",
        "has_postprocessing",
        "has_dual_execution_path",
        "uses_holdout",
        "external_evaluation",
        "external_evaluation_reason",
        "required_invariants",
        "not_applicable",
    }
)
_V3_BOOL_FLAGS: tuple[str, ...] = (
    "uses_external_assets",
    "uses_pretrained_model",
    "uses_derived_cache",
    "has_postprocessing",
    "has_dual_execution_path",
    "uses_holdout",
)
_CV_ASSURANCE_KEYS: frozenset[str] = frozenset(
    {
        "policy_hash",
        "external_evaluation",
        "dependency_contracts",
        "artifact_hashes",
        "artifact_contract_sha256",
        "valid_masks_sha256",
        "reconciled_artifacts",
        "reconciliation_contracts",
        "checks",
    }
)
_EXPORT_ASSURANCE_KEYS: frozenset[str] = frozenset(
    {
        "policy_hash",
        "external_evaluation",
        "winner_gate_version",
        "artifact_hashes",
        "artifact_contract_sha256",
        "valid_masks_sha256",
        "reconciled_artifacts",
        "reconciliation_contracts",
        "checks",
    }
)

CheckKind = Literal["invariant", "parity", "schema", "asset", "dependency", "evidence"]
Boundary = Literal[
    "prepare",
    "model_load",
    "feature_build",
    "pre_postprocess",
    "cv_publish",
    "export_reload",
    "analysis",
]
_ALL_BOUNDARIES: frozenset[Boundary] = frozenset(
    {
        "prepare",
        "model_load",
        "feature_build",
        "pre_postprocess",
        "cv_publish",
        "export_reload",
        "analysis",
    }
)
CheckExecutionMode = Literal["custom", "parity"]
RecorderScope = Literal["cv", "export", "standalone"]
HashOrigin = Literal["upstream_pinned", "local_observed"]
AnalysisVerificationLevel = Literal["analysis_identity", "analysis_reproduced"]


@dataclass(frozen=True)
class CheckRequirement:
    """必須検査の種類・境界・実行方式・資産結合の契約。"""

    name: str
    allowed_kinds: frozenset[CheckKind]
    allowed_boundaries: frozenset[Boundary]
    require_parity_method: bool = False
    require_asset_anchor: bool = False


_STANDARD_CHECK_SPECS: Mapping[str, CheckRequirement] = {
    "model_load": CheckRequirement(
        name="model_load",
        allowed_kinds=frozenset({"invariant"}),
        allowed_boundaries=frozenset({"model_load"}),
        require_asset_anchor=True,
    ),
    "pre_postprocess": CheckRequirement(
        name="pre_postprocess",
        allowed_kinds=frozenset({"invariant"}),
        allowed_boundaries=frozenset({"pre_postprocess"}),
    ),
    "execution_path_parity": CheckRequirement(
        name="execution_path_parity",
        allowed_kinds=frozenset({"parity"}),
        allowed_boundaries=frozenset(
            {"feature_build", "pre_postprocess", "cv_publish", "export_reload"}
        ),
        require_parity_method=True,
    ),
    "external_assets": CheckRequirement(
        name="external_assets",
        allowed_kinds=frozenset({"asset"}),
        allowed_boundaries=frozenset({"prepare", "model_load"}),
        require_asset_anchor=True,
    ),
    "derived_cache": CheckRequirement(
        name="derived_cache",
        allowed_kinds=frozenset({"asset"}),
        allowed_boundaries=frozenset({"prepare", "feature_build"}),
        require_asset_anchor=True,
    ),
    "export_reload": CheckRequirement(
        name="export_reload",
        allowed_kinds=frozenset({"parity"}),
        allowed_boundaries=frozenset({"export_reload"}),
        require_parity_method=True,
    ),
}


class GeneratorSpec(Protocol):
    """生成コードと設定の正規 JSON スナップショットを返す契約（`SourceSpec` が満たす）。"""

    def snapshot(self) -> str: ...


def canonical_json(value: object) -> str:
    """NaN/Inf を許さない正規 JSON 文字列を返す。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def canonical_sha256(value: object) -> str:
    """正規 JSON 表現の SHA-256 を返す。"""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def validate_sha256(value: object, label: str = "SHA-256") -> str:
    """64 桁小文字 16 進の SHA-256 文字列であることを検証する。"""
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} が 64 桁の 16 進 SHA-256 ではありません: {value!r}")
    return value


def validate_relative_posix_path(path_str: str, *, allow_nested: bool = True) -> Path:
    """ディレクトリ脱出や危険な文字を含まない相対 POSIX パスであることを検証する。"""
    if (
        not path_str
        or path_str.startswith("/")
        or path_str.endswith("/")
        or "\\" in path_str
        or ":" in path_str
        or "\x00" in path_str
    ):
        raise ValueError(f"危険または不正な相対パスです: {path_str!r}")
    parts = path_str.split("/")
    if not allow_nested and len(parts) > 1:
        raise ValueError(f"ネストされたパスは許可されていません: {path_str!r}")
    for part in parts:
        if part in {"", ".", ".."}:
            raise ValueError(f"危険または不正な相対パスです: {path_str!r}")
    return Path(*parts)


def _reject_non_finite_json(token: str) -> object:
    raise ValueError(f"JSON に非有限値が含まれています: {token}")


def _reject_non_finite_float(token: str) -> float:
    """`1e999` のように定数表記ではない数値も、オーバーフロー後の非有限値なら拒否する。"""
    try:
        value = float(token)
    except ValueError as exc:
        raise ValueError(f"JSON の数値が不正です: {token}") from exc
    if not math.isfinite(value):
        raise ValueError(f"JSON に非有限値が含まれています: {token}")
    return value


def _loads_strict_json(raw: bytes, label: str) -> object:
    try:
        return json.loads(
            raw.decode("utf-8"),
            parse_constant=_reject_non_finite_json,
            parse_float=_reject_non_finite_float,
        )
    except ValueError as exc:
        raise ValueError(f"{label} の JSON 解析に失敗しました: {exc}") from exc


def _write_atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _assert_finite_bound(value: float | None, label: str) -> None:
    if value is not None and not math.isfinite(value):
        raise ValueError(f"{label} には有限値が必要です: {value!r}")


def _snapshot_tracked_callable(
    fn: Callable[..., Any],
    source: GeneratorSpec,
    label: str,
) -> dict[str, object]:
    """正式契約に使用できるモジュールトップレベル関数を実ソース集合・デフォルト引数と結合して指紋化する。

    対象は `inspect.isfunction` を満たすクロージャなしトップレベル関数に限定し、
    定義ファイルが `source`（`SourceSpec` 等）のハッシュ対象に含まれていることを検証する。
    環境変数・外部ファイル・非宣言グローバル状態・外部副作用は自動追跡対象外であり、
    追跡不能な動的 callable（lambda・ローカル関数・クロージャ・callable instance 等）は
    正式契約から拒否する（`custom_audit` 等の非正式用途に限定する）。
    """
    if not inspect.isfunction(fn):
        raise ValueError(
            f"{label}: 正式契約にはモジュールトップレベルの通常関数が必要です"
            "（callable instance や partial 等は使用できません）"
        )
    if fn.__name__ == "<lambda>" or "<locals>" in fn.__qualname__:
        raise ValueError(
            f"{label}: lambda やローカル関数は正式契約に使用できません（custom_audit のみ許可）"
        )
    if fn.__closure__:
        raise ValueError(
            f"{label}: クロージャ変数を持つ関数は正式契約に使用できません（custom_audit のみ許可）"
        )

    raw_gen = source.snapshot()
    parsed_gen = _loads_strict_json(raw_gen.encode("utf-8"), f"{label}.source.snapshot()")
    if not isinstance(parsed_gen, dict):
        raise ValueError(f"{label}: source.snapshot() の形式が不正です")
    gen_dict = cast(dict[str, object], parsed_gen)
    raw_files = gen_dict.get("files")
    if not isinstance(raw_files, dict) or not raw_files:
        raise ValueError(f"{label}: source.snapshot() に 1 件以上のファイルハッシュが必要です")
    gen_files: dict[str, str] = {}
    for rel_key, digest in cast(dict[object, object], raw_files).items():
        if not isinstance(rel_key, str) or not rel_key:
            raise ValueError(f"{label}: source.snapshot().files のキーが不正です")
        gen_files[rel_key] = validate_sha256(digest, f"{label}.source.files[{rel_key}]")

    source_file_str = inspect.getsourcefile(fn)
    if not source_file_str:
        raise ValueError(f"{label}: 実行関数 {fn.__qualname__} のソースファイルを解決できません")
    resolved_file = Path(source_file_str).resolve()
    if not resolved_file.is_file():
        raise ValueError(
            f"{label}: 実行関数 {fn.__qualname__} のソースファイルが存在しません: {resolved_file}"
        )
    actual_file_sha = file_sha256(resolved_file)

    source_root = getattr(source, "root", None)
    if isinstance(source_root, Path):
        resolved_root = source_root.resolve()
        if not resolved_file.is_relative_to(resolved_root):
            raise ValueError(
                f"{label}: 実行関数 {fn.__qualname__} の定義ファイル（{resolved_file}）が "
                f"source.root（{resolved_root}）配下にありません"
            )
        source_rel = resolved_file.relative_to(resolved_root).as_posix()
        if gen_files.get(source_rel) != actual_file_sha:
            raise ValueError(
                f"{label}: 実行関数 {fn.__qualname__} の定義ファイル {source_rel!r} が "
                "source のハッシュ対象に含まれていないか一致しません"
            )
    else:
        matching_keys = [k for k, v in sorted(gen_files.items()) if v == actual_file_sha]
        if not matching_keys:
            raise ValueError(
                f"{label}: 実行関数 {fn.__qualname__} の定義ファイルハッシュが "
                "source.snapshot().files に含まれていません"
            )
        source_rel = matching_keys[0]

    linecache.checkcache(str(resolved_file))
    try:
        fn_source = inspect.getsource(fn)
    except OSError as exc:
        raise ValueError(
            f"{label}: 実行関数 {fn.__qualname__} のソース定義を読み取れません: {exc}"
        ) from exc
    fn_source_sha = hashlib.sha256(fn_source.encode("utf-8")).hexdigest()

    defaults_raw: list[object] = [] if fn.__defaults__ is None else list(fn.__defaults__)
    kwdefaults_raw: dict[str, object] = {} if fn.__kwdefaults__ is None else dict(fn.__kwdefaults__)
    try:
        defaults_json = canonical_json(defaults_raw)
        kwdefaults_json = canonical_json(kwdefaults_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{label}: 実行関数 {fn.__qualname__} のデフォルト引数は正規 JSON 化可能な有限値のみ許可されます: {exc}"
        ) from exc

    return {
        "source_file": source_rel,
        "qualname": fn.__qualname__,
        "function_source_sha256": fn_source_sha,
        "defaults": _loads_strict_json(defaults_json.encode("utf-8"), f"{label}.defaults"),
        "kwdefaults": _loads_strict_json(kwdefaults_json.encode("utf-8"), f"{label}.kwdefaults"),
        "source_files": dict(sorted(gen_files.items())),
        "source_settings": gen_dict.get("settings"),
    }


def _snapshot_input_paths(input_paths: Mapping[str, Path], label: str) -> dict[str, str]:
    """検証器・再構築器が参照する外部入力ファイルのパス群を、絶対パスではなく内容 SHA-256 で指紋化する。"""
    result: dict[str, str] = {}
    for key, path in sorted(input_paths.items()):
        if not key:
            raise ValueError(f"{label}: input_paths のキーが空です")
        if not path.is_file():
            raise FileNotFoundError(
                f"{label}: input_paths[{key!r}] が存在するファイルではありません: {path}"
            )
        result[key] = file_sha256(path)
    return result


def _invoke_contract_callable(
    fn: Callable[..., Any],
    target: Path,
    settings: Mapping[str, object],
    input_paths: Mapping[str, Path],
    label: str,
) -> Any:
    """封印された settings / input_paths を、明示引数名で宣言したトップレベル関数へ直接渡す。

    `MappingProxyType` は渡す辞書の変更を防ぐ。参照先ファイルの不変性はここでは検査しない。
    公開時と `published_contract` 再監査は `snapshot()` が `input_paths` の内容 SHA-256 を
    取り直した結果を、開始時および検証後の契約指紋と照合する。
    """
    sig = inspect.signature(fn)
    kwargs: dict[str, object] = {}
    if "settings" in sig.parameters:
        frozen_settings = _loads_strict_json(
            canonical_json(dict(settings)).encode("utf-8"), f"{label}.settings"
        )
        assert isinstance(frozen_settings, dict)
        kwargs["settings"] = MappingProxyType(cast(dict[str, object], frozen_settings))
    if "input_paths" in sig.parameters:
        kwargs["input_paths"] = MappingProxyType(dict(input_paths))
    return fn(target, **kwargs)


class ValidatorWithSettings(Protocol):
    def __call__(self, path: Path, *, settings: Mapping[str, object]) -> Mapping[str, str]: ...


class ValidatorWithInputs(Protocol):
    def __call__(self, path: Path, *, input_paths: Mapping[str, Path]) -> Mapping[str, str]: ...


class ValidatorWithContext(Protocol):
    def __call__(
        self,
        path: Path,
        *,
        settings: Mapping[str, object],
        input_paths: Mapping[str, Path],
    ) -> Mapping[str, str]: ...


ValidatorCallable = (
    Callable[[Path], Mapping[str, str]]
    | ValidatorWithSettings
    | ValidatorWithInputs
    | ValidatorWithContext
)


@dataclass(frozen=True)
class ValidatorContract:
    """カスタム成果物検証器の正式契約（識別子・実ソース集合・実行関数・デフォルト引数・実効設定・参照入力ハッシュを封印する）。"""

    validator_id: str
    source: GeneratorSpec
    validate: ValidatorCallable = field(repr=False, compare=False)
    settings: Mapping[str, object] = field(default_factory=dict[str, object])
    input_paths: Mapping[str, Path] = field(default_factory=dict[str, Path])

    def __post_init__(self) -> None:
        if _ID_RE.fullmatch(self.validator_id) is None:
            raise ValueError(f"validator_id が不正です: {self.validator_id!r}")
        canonical_json(dict(self.settings))
        _snapshot_tracked_callable(
            self.validate, self.source, f"ValidatorContract({self.validator_id})"
        )
        _snapshot_input_paths(self.input_paths, f"ValidatorContract({self.validator_id})")

    def __call__(self, path: Path) -> Mapping[str, str]:
        return cast(
            Mapping[str, str],
            _invoke_contract_callable(
                self.validate,
                path,
                self.settings,
                self.input_paths,
                f"ValidatorContract({self.validator_id})",
            ),
        )

    def snapshot(self) -> dict[str, object]:
        settings_json = canonical_json(dict(self.settings))
        doc: dict[str, object] = {
            "kind": "validator_contract",
            "validator_id": self.validator_id,
            "callable": _snapshot_tracked_callable(
                self.validate, self.source, f"ValidatorContract({self.validator_id})"
            ),
            "settings": _loads_strict_json(
                settings_json.encode("utf-8"), f"ValidatorContract({self.validator_id}).settings"
            ),
        }
        if self.input_paths:
            doc["input_hashes"] = _snapshot_input_paths(
                self.input_paths, f"ValidatorContract({self.validator_id})"
            )
        return doc


def valid_masks_snapshot(
    valid_masks: Mapping[str, np.ndarray[Any, Any]] | None,
) -> dict[str, str]:
    """検証に影響する valid_masks の決定的なハッシュ辞書を返す。"""
    if not valid_masks:
        return {}
    result: dict[str, str] = {}
    for key, mask in sorted(valid_masks.items()):
        if not key:
            raise ValueError("valid_masks のキーが空です")
        result[key] = array_sha256(mask)
    return result


# --- G301: Artifact Schema Contract ---


@dataclass(frozen=True)
class ArraySchema:
    """`.npy` / `.npz` 配列に対する形状・厳密 dtype・有限性・値域の契約。"""

    shape: tuple[int | None, ...]
    dtype: str
    finite: Literal["all", "masked", "allow_nan"] = "all"
    min_value: float | None = None
    max_value: float | None = None

    def __post_init__(self) -> None:
        if not self.shape:
            raise ValueError("ArraySchema.shape は 1 次元以上が必要です")
        for dim in self.shape:
            if dim is not None and (type(dim) is not int or dim < 0):
                raise ValueError(f"ArraySchema.shape の次元が不正です: {self.shape!r}")
        np.dtype(self.dtype)
        if self.finite not in ("all", "masked", "allow_nan"):
            raise ValueError(f"未対応の finite モードです: {self.finite!r}")
        _assert_finite_bound(self.min_value, "min_value")
        _assert_finite_bound(self.max_value, "max_value")
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError("min_value は max_value 以下である必要があります")

    def snapshot(self) -> dict[str, object]:
        return {
            "kind": "array",
            "shape": list(self.shape),
            "dtype": np.dtype(self.dtype).str,
            "finite": self.finite,
            "min_value": self.min_value,
            "max_value": self.max_value,
        }

    def validate_array(
        self,
        array: np.ndarray[Any, Any],
        *,
        valid_mask: np.ndarray[Any, Any] | None = None,
        name: str = "array",
    ) -> None:
        if array.ndim != len(self.shape):
            raise ValueError(
                f"{name}: 次元数が契約と一致しません（期待 {len(self.shape)}, 実際 {array.ndim}）"
            )
        for axis, (expected, actual) in enumerate(zip(self.shape, array.shape, strict=True)):
            if expected is not None and actual != expected:
                raise ValueError(
                    f"{name}: 軸 {axis} の形状が一致しません（期待 {self.shape}, 実際 {array.shape}）"
                )
        expected_dtype = np.dtype(self.dtype)
        if array.dtype != expected_dtype:
            raise ValueError(
                f"{name}: dtype が契約と一致しません（期待 {expected_dtype}, 実際 {array.dtype}）"
            )

        is_float_kind = array.dtype.kind in {"f", "c"}
        values_to_bound: np.ndarray[Any, Any] = array
        if self.finite == "all":
            if is_float_kind and not bool(np.isfinite(array).all()):
                raise ValueError(f"{name}: 非有限値（NaN または Inf）が含まれています")
        elif self.finite == "masked":
            if valid_mask is None:
                raise ValueError(f"{name}: finite='masked' には valid_mask が必要です")
            if valid_mask.dtype != np.dtype("bool"):
                raise ValueError(f"{name}: valid_mask は bool dtype が必要です")
            if valid_mask.ndim == 0 or valid_mask.ndim > array.ndim:
                raise ValueError(f"{name}: valid_mask の次元数が配列と整合しません")
            if array.shape[: valid_mask.ndim] != valid_mask.shape:
                raise ValueError(f"{name}: valid_mask の形状が配列と一致しません")
            if not is_float_kind:
                raise ValueError(f"{name}: finite='masked' には浮動小数点 dtype が必要です")
            if not bool(np.isfinite(array[valid_mask]).all()):
                raise ValueError(f"{name}: valid_mask=True の要素に非有限値が含まれています")
            if not bool(np.isnan(array[~valid_mask]).all()):
                raise ValueError(f"{name}: valid_mask=False の要素は NaN である必要があります")
            values_to_bound = array[valid_mask]
        else:  # allow_nan
            if is_float_kind:
                if bool(np.isinf(array).any()):
                    raise ValueError(f"{name}: Inf が含まれています")
                values_to_bound = array[~np.isnan(array)]

        if (self.min_value is not None or self.max_value is not None) and values_to_bound.size > 0:
            if array.dtype.kind == "b":
                raise ValueError(f"{name}: bool 配列に数値範囲制約は指定できません")
            if self.min_value is not None and bool((values_to_bound < self.min_value).any()):
                raise ValueError(f"{name}: 最小値制約 {self.min_value} を下回る値があります")
            if self.max_value is not None and bool((values_to_bound > self.max_value).any()):
                raise ValueError(f"{name}: 最大値制約 {self.max_value} を上回る値があります")


@dataclass(frozen=True)
class NpzSchema:
    """`.npz` アーカイブ内の配列メンバーに対する契約。"""

    members: Mapping[str, ArraySchema]
    exact_members: bool = True

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError("NpzSchema.members は 1 件以上必要です")

    def snapshot(self) -> dict[str, object]:
        return {
            "kind": "npz",
            "exact_members": self.exact_members,
            "members": {key: schema.snapshot() for key, schema in sorted(self.members.items())},
        }


@dataclass(frozen=True)
class TableSchema:
    """表形式成果物の契約。共通基盤は標準ライブラリで `.csv` を検証する。

    Parquet など未対応形式は無検証で通過させず、`custom_validator` の指定を要求する。
    """

    columns: tuple[str, ...]
    id_column: str | None = None
    unique_id: bool = True
    expected_ids: Sequence[str] | None = None
    min_rows: int = 1
    expected_rows: int | None = None
    non_null_columns: tuple[str, ...] = ()
    finite_numeric_columns: tuple[str, ...] = ()
    numeric_bounds: Mapping[str, tuple[float | None, float | None]] = field(
        default_factory=dict[str, tuple[float | None, float | None]]
    )
    custom_validator: Callable[[Path], Mapping[str, str]] | None = None

    def __post_init__(self) -> None:
        if not self.columns or len(set(self.columns)) != len(self.columns):
            raise ValueError("TableSchema.columns は重複なく 1 列以上必要です")
        col_set = set(self.columns)
        if self.id_column is not None and self.id_column not in col_set:
            raise ValueError(f"id_column が columns に含まれていません: {self.id_column}")
        if self.expected_ids is not None and self.id_column is None:
            raise ValueError("expected_ids を使うには id_column の指定が必要です")
        for col in (*self.non_null_columns, *self.finite_numeric_columns, *self.numeric_bounds):
            if col not in col_set:
                raise ValueError(f"列名が columns に含まれていません: {col}")
        if self.min_rows < 0:
            raise ValueError("min_rows は 0 以上が必要です")
        if self.expected_rows is not None and self.expected_rows < 0:
            raise ValueError("expected_rows は 0 以上が必要です")
        for col, (lo, hi) in self.numeric_bounds.items():
            _assert_finite_bound(lo, f"numeric_bounds[{col}][0]")
            _assert_finite_bound(hi, f"numeric_bounds[{col}][1]")
            if lo is not None and hi is not None and lo > hi:
                raise ValueError(f"numeric_bounds[{col}] の下限が上限を上回っています")

    def snapshot(self) -> dict[str, object]:
        custom_snap: dict[str, object] | None = None
        if self.custom_validator is not None:
            if not isinstance(self.custom_validator, ValidatorContract):
                raise ValueError(
                    "正式契約の TableSchema.custom_validator には ValidatorContract の指定が必要です"
                    "（追跡不能な動的 callable は custom_audit のみ許可）"
                )
            custom_snap = self.custom_validator.snapshot()
        return {
            "kind": "table",
            "columns": list(self.columns),
            "id_column": self.id_column,
            "unique_id": self.unique_id,
            "expected_ids_sha256": (
                None if self.expected_ids is None else canonical_sha256(list(self.expected_ids))
            ),
            "min_rows": self.min_rows,
            "expected_rows": self.expected_rows,
            "non_null_columns": list(self.non_null_columns),
            "finite_numeric_columns": list(self.finite_numeric_columns),
            "numeric_bounds": {
                col: [lo, hi] for col, (lo, hi) in sorted(self.numeric_bounds.items())
            },
            "custom_validator": custom_snap,
        }


@dataclass(frozen=True)
class JsonSchema:
    """JSON 成果物に対するルート型・キー・件数・非有限値禁止の契約。"""

    required_keys: tuple[str, ...] = ()
    allowed_keys: tuple[str, ...] | None = None
    root_type: Literal["object", "array"] = "object"
    min_items: int | None = None
    max_items: int | None = None

    def __post_init__(self) -> None:
        if self.root_type not in ("object", "array"):
            raise ValueError(f"未対応の root_type です: {self.root_type!r}")
        if self.root_type == "array" and (self.required_keys or self.allowed_keys is not None):
            raise ValueError("root_type='array' では required_keys/allowed_keys を指定できません")
        if self.allowed_keys is not None and not set(self.required_keys) <= set(self.allowed_keys):
            raise ValueError("required_keys が allowed_keys の部分集合ではありません")

    def snapshot(self) -> dict[str, object]:
        return {
            "kind": "json",
            "required_keys": sorted(self.required_keys),
            "allowed_keys": None if self.allowed_keys is None else sorted(self.allowed_keys),
            "root_type": self.root_type,
            "min_items": self.min_items,
            "max_items": self.max_items,
        }


ArtifactRule = (
    ArraySchema | NpzSchema | TableSchema | JsonSchema | Callable[[Path], Mapping[str, str]]
)


def describe_artifact_rule(rule: ArtifactRule) -> dict[str, object]:
    """単一成果物ルールの決定的な正規表現を返す。

    正式契約に含まれるカスタム検証器は `ValidatorContract` のみ許可し、
    追跡不能な動的 callable は拒否する。
    """
    if isinstance(rule, (ArraySchema, NpzSchema, TableSchema, JsonSchema)):
        return rule.snapshot()
    if isinstance(rule, ValidatorContract):
        return rule.snapshot()
    raise ValueError(
        "正式契約のカスタム成果物検証器には ValidatorContract の指定が必要です"
        "（追跡不能な動的 callable は custom_audit のみ許可）"
    )


@dataclass(frozen=True)
class ArtifactContract:
    """成果物ディレクトリ全体の内容契約。既定で未宣言ファイルを拒否する（`allow_extra=False`）。

    `roles` により、モデル・提出ファイル・ホールドアウト予測・ホールドアウト証跡などの役割を
    拡張子やファイル名に依存せず明示宣言できる。
    """

    rules: Mapping[str, ArtifactRule]
    allow_extra: bool = False
    roles: Mapping[str, ArtifactRole] = field(default_factory=dict[str, ArtifactRole])

    def _validate_structure(self) -> None:
        if not self.rules:
            raise ValueError("ArtifactContract.rules は 1 件以上必要です")
        normalized_rule_keys = {validate_relative_posix_path(key).as_posix() for key in self.rules}
        for raw_key, role in self.roles.items():
            norm_key = validate_relative_posix_path(raw_key).as_posix()
            if norm_key not in normalized_rule_keys:
                raise ValueError(
                    f"ArtifactContract.roles の対象 {raw_key!r} が rules に宣言されていません"
                )
            if role not in _VALID_ARTIFACT_ROLES:
                raise ValueError(f"未対応の ArtifactRole です: {role!r}")

    def __post_init__(self) -> None:
        self._validate_structure()

    def normalized_roles(self) -> dict[str, ArtifactRole]:
        return {
            validate_relative_posix_path(key).as_posix(): role
            for key, role in sorted(self.roles.items())
        }

    def snapshot(self) -> tuple[dict[str, object], str]:
        self._validate_structure()
        normalized_rules: dict[str, dict[str, object]] = {}
        for raw_key, rule in self.rules.items():
            norm_key = validate_relative_posix_path(raw_key).as_posix()
            normalized_rules[norm_key] = describe_artifact_rule(rule)
        doc: dict[str, object] = {
            "allow_extra": self.allow_extra,
            "roles": self.normalized_roles(),
            "rules": dict(sorted(normalized_rules.items())),
        }
        return doc, canonical_sha256(doc)


def _validate_npy_file(
    path: Path, schema: ArraySchema, *, valid_mask: np.ndarray[Any, Any] | None, name: str
) -> str:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    loaded: object = np.load(BytesIO(raw), allow_pickle=False)
    if not isinstance(loaded, np.ndarray):
        raise ValueError(f"{name}: .npy 配列ではありません")
    schema.validate_array(cast(np.ndarray[Any, Any], loaded), valid_mask=valid_mask, name=name)
    return digest


def _validate_npz_file(
    path: Path,
    schema: NpzSchema,
    *,
    valid_masks: Mapping[str, np.ndarray[Any, Any]] | None,
    name: str,
) -> str:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        if not hasattr(archive, "files"):
            raise ValueError(f"{name}: .npz アーカイブではありません")
        actual_keys = set(archive.files)
        expected_keys = set(schema.members)
        missing = sorted(expected_keys - actual_keys)
        if missing:
            raise ValueError(f"{name}: 必須の npz メンバーがありません: {missing}")
        if schema.exact_members:
            extra = sorted(actual_keys - expected_keys)
            if extra:
                raise ValueError(f"{name}: 未宣言の npz メンバーがあります: {extra}")
        for member_name, member_schema in schema.members.items():
            mask = None
            if valid_masks is not None:
                mask = valid_masks.get(f"{name}:{member_name}", valid_masks.get(member_name))
            member_array = archive[member_name]
            member_schema.validate_array(
                member_array, valid_mask=mask, name=f"{name}:{member_name}"
            )
    return digest


def _validate_table_file(path: Path, schema: TableSchema, *, name: str) -> str:
    if schema.custom_validator is not None:
        return _run_custom_artifact_validator(path, schema.custom_validator, name=name)
    if path.suffix.lower() != ".csv":
        raise ValueError(
            f"{name}: TableSchema は .csv のみ対応しています（未対応形式: {path.suffix!r}）。"
            "Parquet 等は custom_validator または callable ArtifactRule を指定してください"
        )
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{name}: UTF-8 として復号できません: {exc}") from exc

    rows_iter = csv.reader(StringIO(text, newline=""))
    header = next(rows_iter, None)
    if header is None:
        raise ValueError(f"{name}: CSV ヘッダがありません")
    if header != list(schema.columns):
        raise ValueError(
            f"{name}: CSV 列スキーマが一致しません（期待 {list(schema.columns)}, 実際 {header}）"
        )
    col_index = {col: idx for idx, col in enumerate(schema.columns)}
    expected_width = len(schema.columns)
    numeric_cols = set(schema.finite_numeric_columns) | set(schema.numeric_bounds)

    ids: list[str] = []
    seen_ids: set[str] = set()
    row_count = 0
    for row_num, row in enumerate(rows_iter, start=1):
        if len(row) != expected_width:
            raise ValueError(
                f"{name}: 行 {row_num} の列数が一致しません（期待 {expected_width}, 実際 {len(row)}）"
            )
        row_count += 1
        if schema.id_column is not None:
            id_val = row[col_index[schema.id_column]]
            if not id_val.strip():
                raise ValueError(f"{name}: 行 {row_num} の ID が空です")
            if schema.unique_id and id_val in seen_ids:
                raise ValueError(f"{name}: ID が重複しています: {id_val!r}")
            seen_ids.add(id_val)
            ids.append(id_val)
        for col in schema.non_null_columns:
            if not row[col_index[col]].strip():
                raise ValueError(f"{name}: 行 {row_num} の必須列 {col!r} が空です")
        for col in numeric_cols:
            cell = row[col_index[col]]
            try:
                num = float(cell)
            except ValueError as exc:
                raise ValueError(
                    f"{name}: 行 {row_num} の数値列 {col!r} を数値化できません: {cell!r}"
                ) from exc
            if not math.isfinite(num):
                raise ValueError(f"{name}: 行 {row_num} の数値列 {col!r} が非有限値です: {cell!r}")
            if col in schema.numeric_bounds:
                lo, hi = schema.numeric_bounds[col]
                if lo is not None and num < lo:
                    raise ValueError(f"{name}: 行 {row_num} の {col!r} が下限 {lo} 未満です")
                if hi is not None and num > hi:
                    raise ValueError(f"{name}: 行 {row_num} の {col!r} が上限 {hi} 超過です")

    if row_count < schema.min_rows:
        raise ValueError(f"{name}: 行数が下限 {schema.min_rows} 未満です（実際 {row_count}）")
    if schema.expected_rows is not None and row_count != schema.expected_rows:
        raise ValueError(
            f"{name}: 行数が期待と一致しません（期待 {schema.expected_rows}, 実際 {row_count}）"
        )
    if schema.expected_ids is not None and ids != list(schema.expected_ids):
        raise ValueError(f"{name}: ID 列の並びまたは集合が期待と一致しません")
    return digest


def _validate_json_file(path: Path, schema: JsonSchema, *, name: str) -> str:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    decoded = _loads_strict_json(raw, name)
    if schema.root_type == "object":
        if not isinstance(decoded, dict):
            raise ValueError(f"{name}: JSON ルートがオブジェクトではありません")
        keys = set(cast(dict[str, object], decoded))
        missing = sorted(set(schema.required_keys) - keys)
        if missing:
            raise ValueError(f"{name}: 必須キーが欠落しています: {missing}")
        if schema.allowed_keys is not None:
            extra = sorted(keys - set(schema.allowed_keys))
            if extra:
                raise ValueError(f"{name}: 未許可キーが含まれています: {extra}")
        count = len(keys)
    else:
        if not isinstance(decoded, list):
            raise ValueError(f"{name}: JSON ルートが配列ではありません")
        count = len(cast(list[object], decoded))
    if schema.min_items is not None and count < schema.min_items:
        raise ValueError(f"{name}: 要素数が下限 {schema.min_items} 未満です")
    if schema.max_items is not None and count > schema.max_items:
        raise ValueError(f"{name}: 要素数が上限 {schema.max_items} を超えています")
    return digest


def _run_custom_artifact_validator(
    path: Path, validator: Callable[[Path], Mapping[str, str]], *, name: str
) -> str:
    before = file_sha256(path)
    reported = validator(path)
    after = file_sha256(path)
    if before != after:
        raise ValueError(f"{name}: 検証器が成果物ファイルを変更しました")
    if not reported:
        raise ValueError(f"{name}: カスタム検証器は 1 件以上の対象ハッシュを返す必要があります")
    validated_digests: set[str] = set()
    for key, digest in reported.items():
        if not key:
            raise ValueError(f"{name}: カスタム検証器の返却キーが不正です")
        validated_digests.add(validate_sha256(digest, f"{name}[{key}]"))
    if after not in validated_digests:
        raise ValueError(
            f"{name}: カスタム検証器の返却ハッシュに対象ファイルの SHA-256 が含まれません"
        )
    return after


def validate_artifact_file(
    path: Path,
    rule: ArtifactRule,
    *,
    name: str | None = None,
    valid_masks: Mapping[str, np.ndarray[Any, Any]] | None = None,
) -> str:
    """単一成果物ファイルを契約検証し、検証済みバイト列の SHA-256 を返す。"""
    label = name or path.name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label}: 通常ファイルではありません")
    if isinstance(rule, ArraySchema):
        mask = None if valid_masks is None else valid_masks.get(label)
        return _validate_npy_file(path, rule, valid_mask=mask, name=label)
    if isinstance(rule, NpzSchema):
        return _validate_npz_file(path, rule, valid_masks=valid_masks, name=label)
    if isinstance(rule, TableSchema):
        return _validate_table_file(path, rule, name=label)
    if isinstance(rule, JsonSchema):
        return _validate_json_file(path, rule, name=label)
    return _run_custom_artifact_validator(path, rule, name=label)


def validate_artifact_dir(
    directory: Path,
    contract: ArtifactContract,
    *,
    managed_files: frozenset[str] = frozenset(),
    valid_masks: Mapping[str, np.ndarray[Any, Any]] | None = None,
    allow_nested: bool = True,
) -> dict[str, str]:
    """ディレクトリ内の全成果物を再帰走査して検証し、検証済み SHA-256 辞書を返す。

    シンボリックリンク、危険なパス、未宣言ファイル、未宣言のネストディレクトリを拒否する。
    `managed_files` は共通基盤自身が生成する証跡ファイル等の明示的な例外集合。
    """
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"成果物ディレクトリが存在しません: {directory}")
    root = directory.resolve()

    normalized_rules: dict[str, ArtifactRule] = {}
    for raw_key, rule in contract.rules.items():
        rel = validate_relative_posix_path(raw_key, allow_nested=allow_nested).as_posix()
        if rel in normalized_rules:
            raise ValueError(f"成果物契約に重複したパスがあります: {rel}")
        if rel in managed_files:
            raise ValueError(f"共通基盤の管理ファイルを成果物契約に指定できません: {rel}")
        normalized_rules[rel] = rule

    for managed in managed_files:
        validate_relative_posix_path(managed, allow_nested=allow_nested)

    actual_files: set[str] = set()
    actual_dirs: set[str] = set()
    for current_root, dirs, files in os.walk(root, followlinks=False):
        current_path = Path(current_root)
        for dirname in dirs:
            dpath = current_path / dirname
            if dpath.is_symlink():
                raise ValueError(
                    f"成果物ディレクトリ内にシンボリックリンクは許可されません: {dpath}"
                )
            rel_dir = dpath.relative_to(root).as_posix()
            if not allow_nested:
                raise ValueError(
                    f"成果物ディレクトリ内にネストされたディレクトリは許可されません: {rel_dir}"
                )
            actual_dirs.add(rel_dir)
        for filename in files:
            fpath = current_path / filename
            if fpath.is_symlink():
                raise ValueError(
                    f"成果物ディレクトリ内にシンボリックリンクは許可されません: {fpath}"
                )
            if not fpath.is_file():
                raise ValueError(f"成果物ディレクトリ内に通常ファイル以外があります: {fpath}")
            rel_file = fpath.relative_to(root).as_posix()
            if not allow_nested and "/" in rel_file:
                raise ValueError(
                    f"成果物ディレクトリ内にネストされたファイルは許可されません: {rel_file}"
                )
            actual_files.add(rel_file)

    declared = set(normalized_rules)
    missing = sorted(declared - actual_files)
    if missing:
        raise ValueError(f"宣言された成果物が存在しません: {missing}")

    extra_files = sorted(actual_files - declared - managed_files)
    if extra_files and not contract.allow_extra:
        raise ValueError(f"未宣言の成果物があります: {extra_files}")

    if not contract.allow_extra and actual_dirs:
        allowed_dirs: set[str] = set()
        for rel_file in declared | (actual_files & managed_files):
            parent = Path(rel_file).parent
            while parent != Path():
                allowed_dirs.add(parent.as_posix())
                parent = parent.parent
        extra_dirs = sorted(actual_dirs - allowed_dirs)
        if extra_dirs:
            raise ValueError(f"未宣言のディレクトリがあります: {extra_dirs}")

    checked: dict[str, str] = {}
    for rel_path in sorted(normalized_rules):
        target = root / Path(rel_path)
        if not target.resolve().is_relative_to(root):
            raise ValueError(f"成果物パスがディレクトリ外を参照しています: {rel_path}")
        checked[rel_path] = validate_artifact_file(
            target, normalized_rules[rel_path], name=rel_path, valid_masks=valid_masks
        )
    return checked


# --- G303: Evidence Reconciliation ---


@dataclass(frozen=True)
class ReconciliationPolicy:
    """証跡完全照合における数値許容差・再計算不能キー・型混同規則の明示契約。

    既定（`allow_int_float=False`）では整数同士を厳密比較し、整数と float の型混同を拒否する。
    `allow_int_float=True` の場合も float への丸めを行わず、正確な有理数差分で判定する。
    """

    tolerances: Mapping[str, float] = field(default_factory=dict[str, float])
    unrecomputable: frozenset[str] = frozenset()
    allow_int_float: bool = False

    def _validate(self) -> None:
        for path_key, tol in self.tolerances.items():
            if not path_key or not math.isfinite(tol) or tol < 0:
                raise ValueError(f"許容差の指定が不正です: {path_key!r}={tol!r}")
        for key in self.unrecomputable:
            if not key:
                raise ValueError("unrecomputable に空パスは指定できません")
        if type(self.allow_int_float) is not bool:
            raise ValueError("allow_int_float は真偽値が必要です")

    def __post_init__(self) -> None:
        self._validate()

    def snapshot(self) -> dict[str, object]:
        self._validate()
        return {
            "tolerances": {
                _normalize_pointer(k): float(v) for k, v in sorted(self.tolerances.items())
            },
            "unrecomputable": sorted(_normalize_pointer(k) for k in self.unrecomputable),
            "allow_int_float": self.allow_int_float,
        }


class ReconcilerWithSettings(Protocol):
    def __call__(
        self, directory: Path, *, settings: Mapping[str, object]
    ) -> Mapping[str, object]: ...


class ReconcilerWithInputs(Protocol):
    def __call__(
        self, directory: Path, *, input_paths: Mapping[str, Path]
    ) -> Mapping[str, object]: ...


class ReconcilerWithContext(Protocol):
    def __call__(
        self,
        directory: Path,
        *,
        settings: Mapping[str, object],
        input_paths: Mapping[str, Path],
    ) -> Mapping[str, object]: ...


ReconcilerBuildFn = (
    Callable[[Path], Mapping[str, object]]
    | ReconcilerWithSettings
    | ReconcilerWithInputs
    | ReconcilerWithContext
)

ReconcilerCallable = Callable[[Path], Mapping[str, object]]


@dataclass(frozen=True)
class ReconcilerContract:
    """JSON 証跡再構築器の正式契約（識別子・実ソース集合・実行関数・デフォルト引数・実効設定・参照入力ハッシュ・照合ポリシーを封印する）。"""

    reconciler_id: str
    source: GeneratorSpec
    build_expected: ReconcilerBuildFn = field(repr=False, compare=False)
    settings: Mapping[str, object] = field(default_factory=dict[str, object])
    policy: ReconciliationPolicy = ReconciliationPolicy()
    input_paths: Mapping[str, Path] = field(default_factory=dict[str, Path])

    def __post_init__(self) -> None:
        if _ID_RE.fullmatch(self.reconciler_id) is None:
            raise ValueError(f"reconciler_id が不正です: {self.reconciler_id!r}")
        canonical_json(dict(self.settings))
        _snapshot_tracked_callable(
            self.build_expected, self.source, f"ReconcilerContract({self.reconciler_id})"
        )
        _snapshot_input_paths(self.input_paths, f"ReconcilerContract({self.reconciler_id})")

    def __call__(self, directory: Path) -> Mapping[str, object]:
        return cast(
            Mapping[str, object],
            _invoke_contract_callable(
                self.build_expected,
                directory,
                self.settings,
                self.input_paths,
                f"ReconcilerContract({self.reconciler_id})",
            ),
        )

    def snapshot(self) -> dict[str, object]:
        settings_json = canonical_json(dict(self.settings))
        doc: dict[str, object] = {
            "kind": "reconciler_contract",
            "reconciler_id": self.reconciler_id,
            "callable": _snapshot_tracked_callable(
                self.build_expected, self.source, f"ReconcilerContract({self.reconciler_id})"
            ),
            "settings": _loads_strict_json(
                settings_json.encode("utf-8"), f"ReconcilerContract({self.reconciler_id}).settings"
            ),
            "policy": self.policy.snapshot(),
        }
        if self.input_paths:
            doc["input_hashes"] = _snapshot_input_paths(
                self.input_paths, f"ReconcilerContract({self.reconciler_id})"
            )
        return doc


def resolve_reconciliation_policy(
    rel_name: str,
    reconciler: ReconcilerCallable,
    policies: Mapping[str, ReconciliationPolicy] | None,
) -> ReconciliationPolicy:
    """reconciler と reconciliation_policies から実効 ReconciliationPolicy を確定する。"""
    explicit = None if policies is None else policies.get(rel_name)
    if isinstance(reconciler, ReconcilerContract):
        if explicit is not None and explicit.snapshot() != reconciler.policy.snapshot():
            raise ValueError(
                f"{rel_name}: ReconcilerContract.policy と reconciliation_policies[{rel_name!r}] が矛盾しています"
            )
        return reconciler.policy
    return ReconciliationPolicy() if explicit is None else explicit


def reconciler_contracts_snapshot(
    reconcilers: Mapping[str, ReconcilerCallable] | None,
    policies: Mapping[str, ReconciliationPolicy] | None = None,
) -> dict[str, str]:
    """各対象ファイルごとの reconciler 契約 + ReconciliationPolicy 指紋を返す。

    正式契約では `ReconcilerContract` のみ許可し、追跡不能な動的 callable は拒否する。
    """
    if not reconcilers:
        return {}
    result: dict[str, str] = {}
    for rel_name, reconciler in sorted(reconcilers.items()):
        if not isinstance(reconciler, ReconcilerContract):
            raise ValueError(
                f"{rel_name}: 正式契約の reconciler には ReconcilerContract の指定が必要です"
                "（追跡不能な動的 callable は custom_audit のみ許可）"
            )
        eff_policy = resolve_reconciliation_policy(rel_name, reconciler, policies)
        doc: dict[str, object] = {
            "reconciler": reconciler.snapshot(),
            "policy": eff_policy.snapshot(),
        }
        result[rel_name] = canonical_sha256(doc)
    return result


def _normalize_pointer(path: str) -> str:
    return path.removeprefix("/").replace("/", ".")


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and type(value) is not bool


def _assert_json_finite(value: object, path: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"証跡の {path} に非有限値が含まれています")
    if isinstance(value, dict):
        for key, item in cast(dict[str, object], value).items():
            _assert_json_finite(item, f"{path}.{key}" if path else key)
    elif isinstance(value, list):
        for idx, item in enumerate(cast(list[object], value)):
            _assert_json_finite(item, f"{path}.{idx}" if path else str(idx))


def _compare_evidence(
    saved: object,
    expected: object,
    *,
    path: str,
    tolerances: Mapping[str, float],
    unrecomputable: frozenset[str],
    seen_unrecomputable: set[str],
    allow_int_float: bool = False,
) -> None:
    if path in unrecomputable:
        seen_unrecomputable.add(path)
        _assert_json_finite(saved, path)
        if saved is None:
            raise ValueError(f"再計算不能キー {path} が null です")
        return

    if isinstance(saved, dict) or isinstance(expected, dict):
        if not isinstance(saved, dict) or not isinstance(expected, dict):
            raise ValueError(f"証跡 {path}: オブジェクト型が一致しません")
        saved_dict = cast(dict[str, object], saved)
        expected_dict = cast(dict[str, object], expected)
        saved_keys = set(saved_dict)
        expected_keys = set(expected_dict)
        # unrecomputable に明示されたキーは expected 側に無くても saved 側の存在を許す
        allowed_extra = {
            key
            for key in saved_keys - expected_keys
            if (f"{path}.{key}" if path else key) in unrecomputable
        }
        missing = sorted(expected_keys - saved_keys)
        extra = sorted(saved_keys - expected_keys - allowed_extra)
        if missing:
            raise ValueError(f"証跡 {path or '<root>'}: 必須キーが欠落しています: {missing}")
        if extra:
            raise ValueError(f"証跡 {path or '<root>'}: 未宣言の余剰キーがあります: {extra}")
        for key in sorted(saved_keys):
            child = f"{path}.{key}" if path else key
            if key in allowed_extra:
                seen_unrecomputable.add(child)
                _assert_json_finite(saved_dict[key], child)
                if saved_dict[key] is None:
                    raise ValueError(f"再計算不能キー {child} が null です")
                continue
            _compare_evidence(
                saved_dict[key],
                expected_dict[key],
                path=child,
                tolerances=tolerances,
                unrecomputable=unrecomputable,
                seen_unrecomputable=seen_unrecomputable,
                allow_int_float=allow_int_float,
            )
        return

    if isinstance(saved, list) or isinstance(expected, list):
        if not isinstance(saved, list) or not isinstance(expected, list):
            raise ValueError(f"証跡 {path}: 配列型が一致しません")
        saved_list = cast(list[object], saved)
        expected_list = cast(list[object], expected)
        if len(saved_list) != len(expected_list):
            raise ValueError(
                f"証跡 {path}: 配列長が一致しません（保存 {len(saved_list)}, 再計算 {len(expected_list)}）"
            )
        for idx, (s_item, e_item) in enumerate(zip(saved_list, expected_list, strict=True)):
            _compare_evidence(
                s_item,
                e_item,
                path=f"{path}.{idx}" if path else str(idx),
                tolerances=tolerances,
                unrecomputable=unrecomputable,
                seen_unrecomputable=seen_unrecomputable,
                allow_int_float=allow_int_float,
            )
        return

    if type(saved) is bool or type(expected) is bool:
        if type(saved) is not bool or type(expected) is not bool or saved != expected:
            raise ValueError(
                f"証跡 {path}: 真偽値が一致しません（保存 {saved!r}, 再計算 {expected!r}）"
            )
        return

    if _is_int(saved) and _is_int(expected):
        s_int = cast(int, saved)
        e_int = cast(int, expected)
        tol = tolerances.get(path, 0.0)
        if tol == 0.0:
            if s_int != e_int:
                raise ValueError(f"証跡 {path}: 整数が一致しません（保存 {s_int}, 再計算 {e_int}）")
        elif Fraction(abs(s_int - e_int)) > Fraction.from_float(tol):
            raise ValueError(
                f"証跡 {path}: 整数差が許容差 {tol} を超えています（保存 {s_int}, 再計算 {e_int}）"
            )
        return

    if _is_number(saved) and _is_number(expected):
        if (_is_int(saved) != _is_int(expected)) and not allow_int_float:
            raise ValueError(
                f"証跡 {path}: 整数と浮動小数点数の型が一致しません"
                f"（保存 {type(saved).__name__}:{saved!r}, 再計算 {type(expected).__name__}:{expected!r}）"
            )
        if isinstance(saved, float) and not math.isfinite(saved):
            raise ValueError(f"証跡 {path}: 非有限の数値が含まれています")
        if isinstance(expected, float) and not math.isfinite(expected):
            raise ValueError(f"証跡 {path}: 非有限の数値が含まれています")
        tol = tolerances.get(path, 0.0)
        if _is_int(saved) != _is_int(expected):
            # allow_int_float=True でも 2^53 超の整数を float へ丸めず正確に比較する
            s_frac = (
                Fraction(cast(int, saved))
                if _is_int(saved)
                else Fraction.from_float(cast(float, saved))
            )
            e_frac = (
                Fraction(cast(int, expected))
                if _is_int(expected)
                else Fraction.from_float(cast(float, expected))
            )
            if abs(s_frac - e_frac) > Fraction.from_float(tol):
                raise ValueError(
                    f"証跡 {path}: 数値が許容差 {tol} を超えて不一致です（保存 {saved!r}, 再計算 {expected!r}）"
                )
            return
        s_num = cast(float, saved)
        e_num = cast(float, expected)
        if not math.isclose(s_num, e_num, abs_tol=tol, rel_tol=0.0):
            raise ValueError(
                f"証跡 {path}: 数値が許容差 {tol} を超えて不一致です（保存 {s_num}, 再計算 {e_num}）"
            )
        return

    if type(saved) is not type(expected) or saved != expected:
        raise ValueError(
            f"証跡 {path}: 値または型が一致しません（保存 {saved!r}, 再計算 {expected!r}）"
        )


def reconcile_json_evidence(
    saved_path: Path,
    expected: Mapping[str, object],
    *,
    expected_sha256: str | None = None,
    policy: ReconciliationPolicy = ReconciliationPolicy(),
) -> str:
    """保存 JSON 証跡と再構築辞書を全キー再帰比較し、検証済み SHA-256 を返す。"""
    if expected_sha256 is not None:
        raw = checked_bytes(saved_path, validate_sha256(expected_sha256, "expected_sha256"))
    else:
        raw = saved_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    decoded = _loads_strict_json(raw, str(saved_path))
    if not isinstance(decoded, dict):
        raise ValueError(f"{saved_path}: JSON 証跡のルートがオブジェクトではありません")

    norm_tolerances = {_normalize_pointer(k): v for k, v in policy.tolerances.items()}
    norm_unrecomputable = frozenset(_normalize_pointer(k) for k in policy.unrecomputable)
    seen_unrecomputable: set[str] = set()

    _compare_evidence(
        cast(dict[str, object], decoded),
        dict(expected),
        path="",
        tolerances=norm_tolerances,
        unrecomputable=norm_unrecomputable,
        seen_unrecomputable=seen_unrecomputable,
        allow_int_float=policy.allow_int_float,
    )
    missing_unrecomputable = sorted(norm_unrecomputable - seen_unrecomputable)
    if missing_unrecomputable:
        raise ValueError(
            f"unrecomputable に指定されたキーが保存証跡に存在しません: {missing_unrecomputable}"
        )
    return digest


# --- G304 & G306: Semantic Invariants, Parity & CheckRecorder ---


@dataclass(frozen=True)
class RecorderBinding:
    """`CheckRecorder` を特定の run / export 予約へ固定する識別情報。"""

    scope: RecorderScope
    competition_dir: str
    run_id: str
    token: str
    source_sha256: str
    data_hash: str

    def __post_init__(self) -> None:
        validate_run_id(self.run_id)
        if not self.competition_dir or not self.token:
            raise ValueError("RecorderBinding の識別子が空です")
        validate_sha256(self.source_sha256, "source_sha256")
        validate_sha256(self.data_hash, "data_hash")


@dataclass(frozen=True)
class CheckVerdict:
    """通過済みまたは適用対象外の検査記録。"""

    name: str
    kind: CheckKind
    boundary: Boundary
    status: Literal["passed", "not_applicable"]
    subject_hashes: dict[str, str]
    details: dict[str, object] = field(default_factory=dict[str, object])
    execution_mode: CheckExecutionMode = "custom"


@dataclass(frozen=True)
class CheckFailure:
    """検査失敗・例外の不変記録（呼び出し側で例外を握りつぶしても公開を阻止する）。"""

    name: str
    kind: CheckKind
    boundary: Boundary
    error_type: str
    message: str


def _compare_mapping_parity(
    left: object, right: object, *, path: str, rtol: float, atol: float
) -> float:
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            raise ValueError(f"パリティ比較 {path}: マッピング型が一致しません")
        l_dict = dict(cast(Mapping[str, object], left))
        r_dict = dict(cast(Mapping[str, object], right))
        if set(l_dict) != set(r_dict):
            raise ValueError(
                f"パリティ比較 {path or '<root>'}: キー集合が一致しません（左 {sorted(l_dict)}, 右 {sorted(r_dict)}）"
            )
        max_diff = 0.0
        for key in sorted(l_dict):
            diff = _compare_mapping_parity(
                l_dict[key],
                r_dict[key],
                path=f"{path}.{key}" if path else key,
                rtol=rtol,
                atol=atol,
            )
            max_diff = max(max_diff, diff)
        return max_diff
    if isinstance(left, list) or isinstance(right, list):
        if not isinstance(left, list) or not isinstance(right, list):
            raise ValueError(f"パリティ比較 {path}: リスト型が一致しません")
        l_list = cast(list[object], left)
        r_list = cast(list[object], right)
        if len(l_list) != len(r_list):
            raise ValueError(f"パリティ比較 {path}: リスト長が一致しません")
        max_diff = 0.0
        for idx, (l_item, r_item) in enumerate(zip(l_list, r_list, strict=True)):
            diff = _compare_mapping_parity(
                l_item,
                r_item,
                path=f"{path}.{idx}" if path else str(idx),
                rtol=rtol,
                atol=atol,
            )
            max_diff = max(max_diff, diff)
        return max_diff
    if type(left) is bool or type(right) is bool:
        if type(left) is not bool or type(right) is not bool or left != right:
            raise ValueError(
                f"パリティ比較 {path}: 真偽値が一致しません（左 {left!r}, 右 {right!r}）"
            )
        return 0.0
    if _is_int(left) and _is_int(right):
        l_int = cast(int, left)
        r_int = cast(int, right)
        if rtol == 0.0 and atol == 0.0:
            if l_int != r_int:
                raise ValueError(
                    f"パリティ比較 {path}: 整数が一致しません（左 {l_int}, 右 {r_int}）"
                )
            return 0.0
        diff_frac = Fraction(abs(l_int - r_int))
        bound = Fraction.from_float(atol) + Fraction.from_float(rtol) * Fraction(abs(r_int))
        if diff_frac > bound:
            raise ValueError(
                f"パリティ比較 {path}: 整数差が許容差を超えています（左 {l_int}, 右 {r_int}, rtol={rtol}, atol={atol}）"
            )
        return float(abs(l_int - r_int))
    if _is_number(left) and _is_number(right):
        if _is_int(left) != _is_int(right):
            raise ValueError(
                f"パリティ比較 {path}: 整数と浮動小数点数の型が一致しません（左 {left!r}, 右 {right!r}）"
            )
        l_val = cast(float, left)
        r_val = cast(float, right)
        if not math.isfinite(l_val) or not math.isfinite(r_val):
            raise ValueError(f"パリティ比較 {path}: 非有限値が含まれています")
        if not math.isclose(l_val, r_val, rel_tol=rtol, abs_tol=atol):
            raise ValueError(
                f"パリティ比較 {path}: 許容差を超えています（左 {l_val}, 右 {r_val}, rtol={rtol}, atol={atol}）"
            )
        return abs(l_val - r_val)
    if type(left) is not type(right) or left != right:
        raise ValueError(
            f"パリティ比較 {path}: 値または型が一致しません（左 {left!r}, 右 {right!r}）"
        )
    return 0.0


def _validate_integer_array_parity(
    name: str,
    left_label: str,
    left: np.ndarray[Any, Any],
    right_label: str,
    right: np.ndarray[Any, Any],
    *,
    rtol: float,
    atol: float,
) -> int:
    """signed/unsigned 整数配列のパリティを float64 変換なしで厳密比較する。"""
    if rtol == 0.0 and atol == 0.0:
        if not bool(np.array_equal(left, right)):
            mismatch = left != right
            l_bad = left[mismatch].ravel()
            r_bad = right[mismatch].ravel()
            max_int_diff = max(abs(int(a) - int(b)) for a, b in zip(l_bad, r_bad, strict=True))
            raise ValueError(
                f"{name}: 整数配列が厳密一致しません（{left_label} vs {right_label}, max_abs_diff={max_int_diff}）"
            )
        return 0
    mismatch = left != right
    if not bool(mismatch.any()):
        return 0
    l_bad = left[mismatch].ravel()
    r_bad = right[mismatch].ravel()
    rtol_frac = Fraction.from_float(rtol)
    atol_frac = Fraction.from_float(atol)
    max_int_diff = 0
    for a_raw, b_raw in zip(l_bad, r_bad, strict=True):
        a_int = int(a_raw)
        b_int = int(b_raw)
        diff = abs(a_int - b_int)
        if diff > max_int_diff:
            max_int_diff = diff
        if Fraction(diff) > atol_frac + rtol_frac * Fraction(abs(b_int)):
            raise ValueError(
                f"{name}: 整数パリティ違反（{left_label} vs {right_label}, max_abs_diff={diff}, rtol={rtol}, atol={atol}）"
            )
    return max_int_diff


def _validate_check_requirement(verdict: CheckVerdict, spec: CheckRequirement) -> None:
    if verdict.kind not in spec.allowed_kinds:
        raise ValueError(
            f"検査 {verdict.name} の kind が契約と一致しません"
            f"（期待 {sorted(spec.allowed_kinds)}, 実際 {verdict.kind!r}）"
        )
    if verdict.boundary not in spec.allowed_boundaries:
        raise ValueError(
            f"検査 {verdict.name} の boundary が契約と一致しません"
            f"（期待 {sorted(spec.allowed_boundaries)}, 実際 {verdict.boundary!r}）"
        )
    if spec.require_parity_method and verdict.execution_mode != "parity":
        raise ValueError(
            f"検査 {verdict.name} は共通の verify_parity 経路を通じた実行証跡が必須です"
        )


class CheckRecorder:
    """処理境界での検査を実行・記録する。

    - 失敗・例外は永続的に `_failures` へ記録され、呼び出し側が例外を捕捉しても公開を拒否する。
    - 重複した検査 ID による上書きを禁止する。
    - `subject_paths` で渡された実ファイルは検査前後と公開時に共通基盤側で再ハッシュし、
      検査後の資産・成果物差し替えを検出する。
    """

    def __init__(self, binding: RecorderBinding | None = None) -> None:
        self._binding = binding
        self._verdicts: dict[str, CheckVerdict] = {}
        self._failures: list[CheckFailure] = []
        self._seen_names: set[str] = set()
        self._watched_paths: dict[str, tuple[Path, str]] = {}
        self._registered_assets: dict[str, str] = {}

    @property
    def binding(self) -> RecorderBinding | None:
        return self._binding

    @property
    def failures(self) -> tuple[CheckFailure, ...]:
        return tuple(self._failures)

    @property
    def verdicts(self) -> Mapping[str, CheckVerdict]:
        return dict(self._verdicts)

    @property
    def registered_asset_digests(self) -> frozenset[str]:
        return frozenset(self._registered_assets.values())

    def register_asset_hashes(
        self,
        hashes: Mapping[str, str],
        *,
        paths: Mapping[str, Path] | None = None,
    ) -> None:
        """共通基盤が検証した外部資産・派生資産のハッシュと監視パスを登録する。"""
        for key, digest in hashes.items():
            if not key:
                raise ValueError("資産キーが空です")
            validated = validate_sha256(digest, f"asset[{key}]")
            existing = self._registered_assets.get(key)
            if existing is not None and existing != validated:
                raise ValueError(f"同一資産キーに異なるハッシュが登録されました: {key}")
            self._registered_assets[key] = validated
        if paths is not None:
            for key, path in paths.items():
                resolved = path.resolve()
                digest = file_sha256(resolved)
                watch_key = f"asset:{key}"
                prev = self._watched_paths.get(watch_key)
                if prev is not None and prev != (resolved, digest):
                    raise ValueError(f"監視対象資産が変更されました: {key}")
                self._watched_paths[watch_key] = (resolved, digest)
                self._registered_assets[key] = digest

    def _record_failure(
        self, name: str, kind: CheckKind, boundary: Boundary, exc: BaseException
    ) -> None:
        self._failures.append(
            CheckFailure(
                name=name,
                kind=kind,
                boundary=boundary,
                error_type=type(exc).__name__,
                message=str(exc),
            )
        )

    def run(
        self,
        name: str,
        *,
        kind: CheckKind,
        boundary: Boundary,
        check: Callable[[], Mapping[str, object] | None],
        subject_hashes: Mapping[str, str] | None = None,
        subject_paths: Mapping[str, Path] | None = None,
    ) -> CheckVerdict:
        """検査を実行し、通過した場合のみ記録する。失敗や例外は永続記録したうえで再送出する。

        `kind="parity"` や `export_reload` は `run()` で直接記録できず、`verify_parity()` 経路を必須とする。
        """
        if kind == "parity":
            err = ValueError(
                f"{name}: kind='parity' は run() から直接記録できません。verify_parity() を使用してください"
            )
            self._record_failure(name, kind, boundary, err)
            raise err
        if name == "export_reload":
            err = ValueError(
                "export_reload は run() で記録できません。verify_parity('export_reload', boundary='export_reload', ...) を使用してください"
            )
            self._record_failure(name, kind, boundary, err)
            raise err
        return self._run_internal(
            name,
            kind=kind,
            boundary=boundary,
            check=check,
            subject_hashes=subject_hashes,
            subject_paths=subject_paths,
            execution_mode="custom",
        )

    def _run_internal(
        self,
        name: str,
        *,
        kind: CheckKind,
        boundary: Boundary,
        check: Callable[[], Mapping[str, object] | None],
        subject_hashes: Mapping[str, str] | None = None,
        subject_paths: Mapping[str, Path] | None = None,
        execution_mode: CheckExecutionMode = "custom",
    ) -> CheckVerdict:
        if not name or not name.strip():
            err = ValueError("検査 ID は空にできません")
            self._record_failure(name, kind, boundary, err)
            raise err
        if name in STRUCTURAL_INTERNAL_CHECKS:
            err = ValueError(f"構造的必須検査 ID {name!r} と衝突する個別検査は登録できません")
            self._record_failure(name, kind, boundary, err)
            raise err
        if name in self._seen_names:
            err = ValueError(f"重複する検査 ID は上書きできません: {name}")
            self._record_failure(name, kind, boundary, err)
            raise err
        self._seen_names.add(name)

        resolved_hashes: dict[str, str] = {}
        local_watched: list[tuple[str, Path, str]] = []
        try:
            standard_spec = _STANDARD_CHECK_SPECS.get(name)
            if standard_spec is not None:
                if kind not in standard_spec.allowed_kinds:
                    raise ValueError(
                        f"標準検査 {name!r} の kind が不正です"
                        f"（期待 {sorted(standard_spec.allowed_kinds)}, 実際 {kind!r}）"
                    )
                if boundary not in standard_spec.allowed_boundaries:
                    raise ValueError(
                        f"標準検査 {name!r} の boundary が不正です"
                        f"（期待 {sorted(standard_spec.allowed_boundaries)}, 実際 {boundary!r}）"
                    )
                if standard_spec.require_parity_method and execution_mode != "parity":
                    raise ValueError(f"標準検査 {name!r} は verify_parity() 経由が必須です")

            if subject_hashes is not None:
                for key, digest in subject_hashes.items():
                    if not key:
                        raise ValueError(f"{name}: subject_hashes のキーが空です")
                    resolved_hashes[key] = validate_sha256(digest, f"{name}.subject_hashes[{key}]")
            if subject_paths is not None:
                for key, path in subject_paths.items():
                    if not key:
                        raise ValueError(f"{name}: subject_paths のキーが空です")
                    resolved = path.resolve()
                    if not resolved.is_file():
                        raise FileNotFoundError(f"{name}: 検査対象ファイルが存在しません: {path}")
                    digest = file_sha256(resolved)
                    if key in resolved_hashes and resolved_hashes[key] != digest:
                        raise ValueError(
                            f"{name}: subject_hashes[{key}] が実ファイルの SHA-256 と一致しません"
                        )
                    resolved_hashes[key] = digest
                    local_watched.append((key, resolved, digest))
            if not resolved_hashes:
                raise ValueError(
                    f"{name}: subject_hashes または subject_paths に 1 件以上の対象が必要です"
                )

            raw_details = check()

            for key, resolved, expected_digest in local_watched:
                if not resolved.is_file() or file_sha256(resolved) != expected_digest:
                    raise ValueError(f"{name}: 検査実行中に対象ファイルが変更されました: {key}")

            details: dict[str, object] = {} if raw_details is None else dict(raw_details)
            canonical_json(details)
        except BaseException as exc:
            self._record_failure(name, kind, boundary, exc)
            raise

        for key, resolved, digest in local_watched:
            self._watched_paths[f"{name}:{key}"] = (resolved, digest)
            self._registered_assets[f"{name}:{key}"] = digest

        verdict = CheckVerdict(
            name=name,
            kind=kind,
            boundary=boundary,
            status="passed",
            subject_hashes=resolved_hashes,
            details=details,
            execution_mode=execution_mode,
        )
        self._verdicts[name] = verdict
        return verdict

    def verify_parity(
        self,
        name: str,
        *,
        boundary: Boundary,
        left_label: str,
        left: np.ndarray[Any, Any] | Mapping[str, object],
        right_label: str,
        right: np.ndarray[Any, Any] | Mapping[str, object],
        subject_hashes: Mapping[str, str] | None = None,
        subject_paths: Mapping[str, Path] | None = None,
        rtol: float = 0.0,
        atol: float = 0.0,
        equal_nan: bool = False,
    ) -> CheckVerdict:
        """複数実行経路の出力パリティを検証し、許容差・最大誤差・比較実体の指紋を記録する。

        - bool / 符号付き・符号なし整数 / 固定長文字列（U/S）は既定で厳密一致比較（float 変換しない）
        - float / complex は明示した許容差で比較（complex は複素絶対値誤差を算出）
        - 未対応 dtype（object / structured / datetime 等）は暗黙近似せず拒否する
        """

        def _check() -> dict[str, object]:
            if not math.isfinite(rtol) or rtol < 0 or not math.isfinite(atol) or atol < 0:
                raise ValueError("rtol・atol は有限の非負値が必要です")
            if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
                if left.shape != right.shape:
                    raise ValueError(
                        f"{name}: 形状が一致しません（{left_label}: {left.shape}, {right_label}: {right.shape}）"
                    )
                if left.dtype != right.dtype:
                    raise ValueError(
                        f"{name}: dtype が一致しません（{left_label}: {left.dtype}, {right_label}: {right.dtype}）"
                    )
                kind_char = left.dtype.kind
                max_abs_diff: int | float
                if kind_char == "f":
                    if bool(np.isinf(left).any()) or bool(np.isinf(right).any()):
                        raise ValueError(f"{name}: 比較対象に Inf が含まれています")
                    if equal_nan:
                        if not bool(np.array_equal(np.isnan(left), np.isnan(right))):
                            raise ValueError(f"{name}: NaN の位置が一致しません")
                        valid = ~np.isnan(left)
                        l_valid = left[valid]
                        r_valid = right[valid]
                    else:
                        if bool(np.isnan(left).any()) or bool(np.isnan(right).any()):
                            raise ValueError(f"{name}: 比較対象に NaN が含まれています")
                        l_valid = left
                        r_valid = right
                    diff_val = (
                        float(
                            np.max(np.abs(l_valid.astype(np.float64) - r_valid.astype(np.float64)))
                        )
                        if l_valid.size > 0
                        else 0.0
                    )
                    if not bool(np.allclose(l_valid, r_valid, rtol=rtol, atol=atol)):
                        raise ValueError(
                            f"{name}: パリティ違反（{left_label} vs {right_label}, max_abs_diff={diff_val}, rtol={rtol}, atol={atol}）"
                        )
                    max_abs_diff = diff_val
                elif kind_char == "c":
                    l_inf = np.isinf(left.real) | np.isinf(left.imag)
                    r_inf = np.isinf(right.real) | np.isinf(right.imag)
                    if bool(l_inf.any()) or bool(r_inf.any()):
                        raise ValueError(f"{name}: 比較対象に Inf が含まれています")
                    l_nan = np.isnan(left.real) | np.isnan(left.imag)
                    r_nan = np.isnan(right.real) | np.isnan(right.imag)
                    if equal_nan:
                        if not bool(np.array_equal(l_nan, r_nan)):
                            raise ValueError(f"{name}: NaN の位置が一致しません")
                        valid = ~l_nan
                        l_valid = left[valid]
                        r_valid = right[valid]
                    else:
                        if bool(l_nan.any()) or bool(r_nan.any()):
                            raise ValueError(f"{name}: 比較対象に NaN が含まれています")
                        l_valid = left
                        r_valid = right
                    diff_val = (
                        float(
                            np.max(
                                np.abs(
                                    l_valid.astype(np.complex128) - r_valid.astype(np.complex128)
                                )
                            )
                        )
                        if l_valid.size > 0
                        else 0.0
                    )
                    if not bool(np.allclose(l_valid, r_valid, rtol=rtol, atol=atol)):
                        raise ValueError(
                            f"{name}: 複素配列パリティ違反（{left_label} vs {right_label}, max_abs_diff={diff_val}, rtol={rtol}, atol={atol}）"
                        )
                    max_abs_diff = diff_val
                elif kind_char == "b":
                    if rtol != 0.0 or atol != 0.0:
                        raise ValueError(
                            f"{name}: bool 配列に数値許容差（rtol/atol）は指定できません"
                        )
                    if not bool(np.array_equal(left, right)):
                        raise ValueError(
                            f"{name}: bool 配列が一致しません（{left_label} vs {right_label}）"
                        )
                    max_abs_diff = 0
                elif kind_char in {"i", "u"}:
                    max_abs_diff = _validate_integer_array_parity(
                        name, left_label, left, right_label, right, rtol=rtol, atol=atol
                    )
                elif kind_char in {"U", "S"}:
                    if rtol != 0.0 or atol != 0.0:
                        raise ValueError(
                            f"{name}: 文字列配列に数値許容差（rtol/atol）は指定できません"
                        )
                    if not bool(np.array_equal(left, right)):
                        raise ValueError(
                            f"{name}: 文字列配列が一致しません（{left_label} vs {right_label}）"
                        )
                    max_abs_diff = 0
                else:
                    raise ValueError(f"{name}: パリティ比較の未対応 dtype です（{left.dtype}）")
                return {
                    "left_label": left_label,
                    "right_label": right_label,
                    "left_sha256": array_sha256(left),
                    "right_sha256": array_sha256(right),
                    "shape": list(left.shape),
                    "dtype": str(left.dtype),
                    "rtol": rtol,
                    "atol": atol,
                    "equal_nan": equal_nan,
                    "max_abs_diff": max_abs_diff,
                }
            if isinstance(left, Mapping) and isinstance(right, Mapping):
                l_doc = dict(left)
                r_doc = dict(right)
                max_abs_diff_map = _compare_mapping_parity(
                    l_doc, r_doc, path="", rtol=rtol, atol=atol
                )
                return {
                    "left_label": left_label,
                    "right_label": right_label,
                    "left_sha256": canonical_sha256(l_doc),
                    "right_sha256": canonical_sha256(r_doc),
                    "rtol": rtol,
                    "atol": atol,
                    "max_abs_diff": max_abs_diff_map,
                }
            raise ValueError(
                f"{name}: パリティ比較の型が一致しません（{type(left).__name__} vs {type(right).__name__}）"
            )

        return self._run_internal(
            name,
            kind="parity",
            boundary=boundary,
            check=_check,
            subject_hashes=subject_hashes,
            subject_paths=subject_paths,
            execution_mode="parity",
        )

    def assert_clean(self) -> None:
        """過去に 1 件でも失敗・例外が記録されていれば公開を拒否する。"""
        if self._failures:
            summary = "; ".join(
                f"{item.name}({item.error_type}: {item.message})" for item in self._failures
            )
            raise ValueError(f"失敗した検査があるため公開できません: {summary}")

    def reverify_watched_paths(self) -> None:
        """検査時に対象とした実ファイル群が検査後に差し替えられていないことを再照合する。"""
        for watch_key, (path, expected_digest) in sorted(self._watched_paths.items()):
            if not path.is_file():
                err = ValueError(f"検査後に対象ファイルが削除されました: {watch_key} ({path})")
                self._record_failure(watch_key, "asset", "cv_publish", err)
                raise err
            actual = file_sha256(path)
            if actual != expected_digest:
                err = ValueError(f"検査後に対象ファイルが変更されました: {watch_key} ({path})")
                self._record_failure(watch_key, "asset", "cv_publish", err)
                raise err

    def verify_subject_bindings(
        self,
        *,
        authoritative_digests: frozenset[str],
        published_artifacts: Mapping[str, str],
        required_artifact_subjects: Mapping[str, frozenset[str]] | None = None,
        required_asset_checks: frozenset[str] = frozenset(),
        required_specs: Mapping[str, CheckRequirement] | None = None,
    ) -> None:
        """全検査証跡が公開対象・実行契約・検証済み資産および種類・境界・実行方式へ実結合していることを検証する。"""
        self.assert_clean()
        self.reverify_watched_paths()
        anchored = (
            authoritative_digests
            | set(published_artifacts.values())
            | set(self._registered_assets.values())
        )
        asset_or_artifact_digests = set(self._registered_assets.values()) | set(
            published_artifacts.values()
        )

        effective_asset_checks = set(required_asset_checks)
        if required_specs:
            for req_name, spec in sorted(required_specs.items()):
                verdict = self._verdicts.get(req_name)
                if verdict is None or verdict.status != "passed":
                    raise ValueError(f"必須検査 {req_name!r} が通過していません")
                _validate_check_requirement(verdict, spec)
                if spec.require_asset_anchor:
                    effective_asset_checks.add(req_name)

        for verdict in self._verdicts.values():
            if verdict.status != "passed":
                continue
            std_spec = _STANDARD_CHECK_SPECS.get(verdict.name)
            if std_spec is not None:
                _validate_check_requirement(verdict, std_spec)
            for key, digest in verdict.subject_hashes.items():
                if key in published_artifacts and published_artifacts[key] != digest:
                    raise ValueError(
                        f"検査 {verdict.name} の対象 {key!r} が公開成果物のハッシュと一致しません"
                    )
                if (
                    key == "data_hash"
                    and self._binding is not None
                    and digest != self._binding.data_hash
                ):
                    raise ValueError(f"検査 {verdict.name} の data_hash が実行契約と一致しません")
            if not (set(verdict.subject_hashes.values()) & anchored):
                raise ValueError(
                    f"検査 {verdict.name} の subject_hashes が当該 run/export の対象資産・成果物・契約に結び付いていません"
                )
            if verdict.name in effective_asset_checks and not (
                set(verdict.subject_hashes.values()) & asset_or_artifact_digests
            ):
                raise ValueError(
                    f"検査 {verdict.name} は検証済みモデル/資産ファイルまたは成果物のハッシュへ結び付ける必要があります"
                )
            if required_artifact_subjects and verdict.name in required_artifact_subjects:
                needed_names = required_artifact_subjects[verdict.name]
                verdict_digests = set(verdict.subject_hashes.values())
                for art_name in sorted(needed_names):
                    expected_digest = published_artifacts.get(art_name)
                    if expected_digest is None or expected_digest not in verdict_digests:
                        raise ValueError(
                            f"検査 {verdict.name} の subject_hashes に公開成果物 {art_name!r} のハッシュが含まれていません"
                        )

    def snapshot(
        self, *, not_applicable: Mapping[str, str] | None = None
    ) -> list[dict[str, object]]:
        """証跡へ封印するための決定的な JSON 表現を返す。"""
        self.assert_clean()
        entries: list[dict[str, object]] = []
        seen_names: set[str] = set()
        for name in sorted(self._verdicts):
            verdict = self._verdicts[name]
            seen_names.add(verdict.name)
            entries.append(
                {
                    "name": verdict.name,
                    "kind": verdict.kind,
                    "boundary": verdict.boundary,
                    "status": verdict.status,
                    "execution_mode": verdict.execution_mode,
                    "subject_hashes": dict(sorted(verdict.subject_hashes.items())),
                    "details": dict(verdict.details),
                }
            )
        if not_applicable:
            for name in sorted(not_applicable):
                if name in seen_names:
                    raise ValueError(
                        f"検査 {name!r} が実行済み検査と [v3.not_applicable] の両方に重複しています"
                    )
                seen_names.add(name)
                entries.append(
                    {
                        "name": name,
                        "kind": "invariant",
                        "boundary": "prepare",
                        "status": "not_applicable",
                        "execution_mode": "custom",
                        "subject_hashes": {},
                        "details": {"reason": not_applicable[name]},
                    }
                )
        return entries


# --- G307: External & Derived Asset Contract ---


@dataclass(frozen=True)
class PinnedAsset:
    """外部資産の由来とファイルハッシュ契約。取得元ピン留めとローカル観測を明示区別する。"""

    name: str
    source_url: str
    revision: str
    files: Mapping[str, str]
    hash_origin: HashOrigin

    def __post_init__(self) -> None:
        if _ID_RE.fullmatch(self.name) is None:
            raise ValueError(f"PinnedAsset.name が不正です: {self.name!r}")
        if not self.source_url.strip() or not self.revision.strip():
            raise ValueError("PinnedAsset.source_url と revision は空にできません")
        if self.hash_origin not in ("upstream_pinned", "local_observed"):
            raise ValueError(f"未対応の hash_origin です: {self.hash_origin!r}")
        if not self.files:
            raise ValueError("PinnedAsset.files は 1 件以上必要です")
        for rel_path, digest in self.files.items():
            validate_relative_posix_path(rel_path)
            validate_sha256(digest, f"PinnedAsset({self.name})[{rel_path}]")

    def snapshot(self) -> dict[str, object]:
        return {
            "name": self.name,
            "source_url": self.source_url,
            "revision": self.revision,
            "hash_origin": self.hash_origin,
            "files": dict(sorted(self.files.items())),
        }


def verify_pinned_asset(
    root: Path,
    asset: PinnedAsset,
    *,
    allow_extra: bool = True,
    recorder: CheckRecorder | None = None,
) -> dict[str, str]:
    """外部資産ディレクトリ内の宣言ファイルを全件 SHA-256 照合する。"""
    if not root.is_dir():
        raise FileNotFoundError(f"外部資産ディレクトリが存在しません: {root}")
    resolved_root = root.resolve()
    verified: dict[str, str] = {}
    watched: dict[str, Path] = {}
    for rel_path, expected_digest in sorted(asset.files.items()):
        rel = validate_relative_posix_path(rel_path)
        target = resolved_root / rel
        if not target.is_file():
            raise FileNotFoundError(f"外部資産 {asset.name} の必須ファイルがありません: {rel_path}")
        resolved_target = target.resolve()
        if not resolved_target.is_relative_to(resolved_root):
            raise ValueError(f"外部資産 {asset.name} のパスがルート外を参照しています: {rel_path}")
        actual = file_sha256(resolved_target)
        if actual != expected_digest:
            raise ValueError(f"外部資産 {asset.name} のファイルハッシュが一致しません: {rel_path}")
        verified[rel_path] = actual
        watched[f"{asset.name}/{rel_path}"] = resolved_target

    if not allow_extra:
        actual_files: set[str] = set()
        for current_root, _, files in os.walk(resolved_root, followlinks=False):
            current = Path(current_root)
            for fname in files:
                fpath = current / fname
                actual_files.add(fpath.relative_to(resolved_root).as_posix())
        extra = sorted(actual_files - set(asset.files))
        if extra:
            raise ValueError(f"外部資産 {asset.name} に未宣言ファイルが存在します: {extra}")

    if recorder is not None:
        recorder.register_asset_hashes(
            {f"{asset.name}/{k}": v for k, v in verified.items()},
            paths=watched,
        )
    return verified


@contextmanager
def stage_pinned_files(
    root: Path,
    asset: PinnedAsset,
    *,
    recorder: CheckRecorder | None = None,
) -> Generator[Path]:
    """宣言済みファイルのみをクリーンな一時ディレクトリへ複写・再照合して隔離提供する。"""
    verify_pinned_asset(root, asset, allow_extra=True, recorder=recorder)
    resolved_root = root.resolve()
    with tempfile.TemporaryDirectory(prefix=f"kumite-pinned-{asset.name}-") as tmp_name:
        staged_root = Path(tmp_name)
        for rel_path in sorted(asset.files):
            rel = validate_relative_posix_path(rel_path)
            src = (resolved_root / rel).resolve()
            dst = staged_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        verify_pinned_asset(staged_root, asset, allow_extra=False)
        yield staged_root


@dataclass(frozen=True)
class DerivedAssetContract:
    """派生資産（NLL キャッシュ・特徴量・トークン化済みデータ等）の生成契約。

    生成コードと設定の同一性は `SourceSpec`（`GeneratorSpec`）を再利用し、
    ファイル SHA-256 と静的ローカル import 監査をそのまま適用する。
    """

    name: str
    schema_version: int
    input_hashes: Mapping[str, str]
    upstream_assets: tuple[PinnedAsset, ...]
    generator: GeneratorSpec
    runtime: Mapping[str, str]
    output_contract: ArtifactContract

    def __post_init__(self) -> None:
        if _ID_RE.fullmatch(self.name) is None:
            raise ValueError(f"DerivedAssetContract.name が不正です: {self.name!r}")
        if type(self.schema_version) is not int or self.schema_version < 1:
            raise ValueError("DerivedAssetContract.schema_version は 1 以上の整数が必要です")
        if not self.input_hashes:
            raise ValueError("DerivedAssetContract.input_hashes は 1 件以上必要です")
        for key, digest in self.input_hashes.items():
            if not key:
                raise ValueError("input_hashes のキーが空です")
            validate_sha256(digest, f"input_hashes[{key}]")
        asset_names = [asset.name for asset in self.upstream_assets]
        if len(asset_names) != len(set(asset_names)):
            raise ValueError("upstream_assets の名前が重複しています")
        if not self.runtime:
            raise ValueError("DerivedAssetContract.runtime は 1 件以上必要です")
        for key, val in self.runtime.items():
            if not key or not val.strip():
                raise ValueError(f"runtime の指定が不正です: {key!r}={val!r}")
        if self.output_contract.allow_extra:
            raise ValueError("DerivedAssetContract.output_contract は allow_extra=False が必須です")

    def snapshot(self) -> tuple[dict[str, object], str]:
        raw_gen = self.generator.snapshot()
        parsed_gen = _loads_strict_json(raw_gen.encode("utf-8"), "generator.snapshot()")
        if not isinstance(parsed_gen, dict):
            raise ValueError("generator.snapshot() の形式が不正です")
        gen_dict = cast(dict[str, object], parsed_gen)
        gen_files = gen_dict.get("files")
        if not isinstance(gen_files, dict) or not gen_files:
            raise ValueError("generator.snapshot() に 1 件以上のファイルハッシュが必要です")
        output_contract_doc, output_contract_sha = self.output_contract.snapshot()
        doc: dict[str, object] = {
            "name": self.name,
            "schema_version": self.schema_version,
            "input_hashes": dict(sorted(self.input_hashes.items())),
            "upstream_assets": [
                asset.snapshot() for asset in sorted(self.upstream_assets, key=lambda a: a.name)
            ],
            "generator": gen_dict,
            "runtime": dict(sorted(self.runtime.items())),
            "output_files": sorted(self.output_contract.rules),
            "output_contract": output_contract_doc,
            "output_contract_sha256": output_contract_sha,
        }
        return doc, canonical_sha256(doc)


@contextmanager
def _exclusive_file_lock(
    lock_path: Path, *, timeout_sec: float, busy_message: str
) -> Generator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_sec
    token = uuid.uuid4().hex
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                owner = lock_path.read_text(encoding="utf-8").strip() if lock_path.exists() else "?"
                raise FileExistsError(f"{busy_message}（ロック {lock_path}: {owner}）") from None
            time.sleep(0.02)
    try:
        os.write(fd, f"{token} pid={os.getpid()}\n".encode())
        os.close(fd)
        yield
    finally:
        lock_path.unlink(missing_ok=True)


class DerivedAssetStore:
    """世代ディレクトリと公開マーカー `CURRENT` による派生資産の原子的キャッシュ。

    - 複数ファイルと `manifest.json` を一時ディレクトリで完全検証してから不変世代ディレクトリへ
      改名し、最後に `CURRENT` を `os.replace` で差し替えることで組全体の原子性を保証する。
    - 既定では `.lock` による排他（`lock_timeout_sec=0.0`）で同時生成を明示的に拒否する。
      `lock_timeout_sec > 0` を指定すると先行生成の完了を待ってキャッシュヒットを再利用できる。
    """

    CURRENT_MARKER = "CURRENT"
    GENERATIONS_DIR = "generations"
    MANIFEST_NAME = "manifest.json"
    FILES_DIR = "files"
    LOCK_NAME = ".lock"
    TMP_PREFIX = ".tmp-"

    def __init__(self, *, lock_timeout_sec: float = 0.0) -> None:
        if not math.isfinite(lock_timeout_sec) or lock_timeout_sec < 0:
            raise ValueError("lock_timeout_sec は有限の非負値が必要です")
        self.lock_timeout_sec = lock_timeout_sec

    def _verify_upstream(
        self,
        contract: DerivedAssetContract,
        upstream_roots: Mapping[str, Path],
        *,
        recorder: CheckRecorder | None,
    ) -> None:
        for asset in contract.upstream_assets:
            if asset.name not in upstream_roots:
                raise KeyError(f"上位資産 {asset.name!r} のディレクトリが指定されていません")
            verify_pinned_asset(upstream_roots[asset.name], asset, recorder=recorder)

    def _inspect_published_state(
        self, cache_dir: Path
    ) -> tuple[Path, dict[str, object], str] | None:
        if not cache_dir.exists():
            return None
        entries = sorted(p.name for p in cache_dir.iterdir() if p.name != self.LOCK_NAME)
        tmp_entries = [name for name in entries if name.startswith(self.TMP_PREFIX)]
        if tmp_entries:
            raise ValueError(f"生成途中の不完全な一時ディレクトリが残っています: {tmp_entries}")
        current_path = cache_dir / self.CURRENT_MARKER
        if not current_path.exists():
            if entries:
                raise ValueError(
                    f"公開マーカー {self.CURRENT_MARKER} が欠落した不完全なキャッシュ状態です: {entries}"
                )
            return None
        if not current_path.is_file() or current_path.is_symlink():
            raise ValueError(f"公開マーカー {self.CURRENT_MARKER} が不正です")

        unexpected_top = [
            name for name in entries if name not in {self.CURRENT_MARKER, self.GENERATIONS_DIR}
        ]
        if unexpected_top:
            raise ValueError(f"キャッシュディレクトリに未管理の項目があります: {unexpected_top}")

        current_decoded = _loads_strict_json(current_path.read_bytes(), str(current_path))
        if not isinstance(current_decoded, dict):
            raise ValueError("CURRENT マーカーの形式が不正です")
        current_doc = cast(dict[str, object], current_decoded)
        if set(current_doc) != {"generation", "manifest_sha256"}:
            raise ValueError("CURRENT マーカーのキー集合が不正です")
        generation = current_doc["generation"]
        expected_manifest_sha = validate_sha256(
            current_doc["manifest_sha256"], "CURRENT.manifest_sha256"
        )
        if not isinstance(generation, str) or _ID_RE.fullmatch(generation) is None:
            raise ValueError(f"CURRENT の世代 ID が不正です: {generation!r}")

        gen_dir = cache_dir / self.GENERATIONS_DIR / generation
        manifest_path = gen_dir / self.MANIFEST_NAME
        files_dir = gen_dir / self.FILES_DIR
        if not gen_dir.is_dir():
            raise ValueError(f"CURRENT が参照する世代ディレクトリが存在しません: {generation}")
        if not manifest_path.is_file():
            raise ValueError(f"世代 {generation} に {self.MANIFEST_NAME} がありません")
        if not files_dir.is_dir():
            raise ValueError(f"世代 {generation} に {self.FILES_DIR} ディレクトリがありません")

        actual_manifest_sha = file_sha256(manifest_path)
        if actual_manifest_sha != expected_manifest_sha:
            raise ValueError(
                f"CURRENT と manifest.json のハッシュが一致しません（世代不一致または改ざん: {generation}）"
            )

        manifest_decoded = _loads_strict_json(manifest_path.read_bytes(), str(manifest_path))
        if not isinstance(manifest_decoded, dict):
            raise ValueError("manifest.json の形式が不正です")
        manifest = cast(dict[str, object], manifest_decoded)
        if manifest.get("generation") != generation:
            raise ValueError(
                f"CURRENT の世代 ID（{generation}）と manifest.json の世代 ID（{manifest.get('generation')!r}）が一致しません"
            )
        files_map = manifest.get("files")
        if not isinstance(files_map, dict) or not files_map:
            raise ValueError("manifest.json の files 定義が不正です")
        for rel_key in cast(dict[str, object], files_map):
            rel = validate_relative_posix_path(rel_key)
            if not (files_dir / rel).is_file():
                raise ValueError(
                    f"世代 {generation} の manifest.json に記載された派生ファイルが欠落しています: {rel_key}"
                )
        return gen_dir, manifest, actual_manifest_sha

    def _register_derived_in_recorder(
        self,
        recorder: CheckRecorder | None,
        contract_name: str,
        gen_dir: Path,
        file_hashes: Mapping[str, str],
        manifest_sha: str,
    ) -> None:
        if recorder is None:
            return
        hashes: dict[str, str] = {f"derived:{contract_name}/manifest.json": manifest_sha}
        paths: dict[str, Path] = {
            f"derived:{contract_name}/manifest.json": gen_dir / self.MANIFEST_NAME
        }
        files_dir = gen_dir / self.FILES_DIR
        for rel_path, digest in file_hashes.items():
            key = f"derived:{contract_name}/{rel_path}"
            hashes[key] = digest
            paths[key] = files_dir / Path(rel_path)
        recorder.register_asset_hashes(hashes, paths=paths)

    def verify_cached(
        self,
        cache_dir: Path,
        contract: DerivedAssetContract,
        *,
        upstream_roots: Mapping[str, Path],
        recorder: CheckRecorder | None = None,
    ) -> tuple[Path, dict[str, object]]:
        """既存の公開済み派生資産を読み取り専用で完全照合する（再計算は行わない）。"""
        self._verify_upstream(contract, upstream_roots, recorder=recorder)
        _, expected_contract_sha = contract.snapshot()
        state = self._inspect_published_state(cache_dir)
        if state is None:
            raise FileNotFoundError(f"公開済みの派生資産キャッシュが存在しません: {cache_dir}")
        gen_dir, manifest, manifest_sha = state
        if manifest.get("contract_sha256") != expected_contract_sha:
            raise ValueError("派生資産の生成契約が一致しません")
        files_dir = gen_dir / self.FILES_DIR
        actual_hashes = validate_artifact_dir(files_dir, contract.output_contract)
        expected_files = cast(dict[str, str], manifest["files"])
        if actual_hashes != expected_files:
            raise ValueError("同一生成契約の派生資産ハッシュが不一致です（改ざんまたは破損）")
        self._register_derived_in_recorder(
            recorder, contract.name, gen_dir, actual_hashes, manifest_sha
        )
        receipt: dict[str, object] = {
            "name": contract.name,
            "schema_version": contract.schema_version,
            "generation": manifest["generation"],
            "cache_hit": True,
            "contract_sha256": expected_contract_sha,
            "manifest_sha256": manifest_sha,
            "files": actual_hashes,
        }
        return files_dir, receipt

    def get_or_compute(
        self,
        cache_dir: Path,
        contract: DerivedAssetContract,
        *,
        upstream_roots: Mapping[str, Path],
        compute: Callable[[Path], None],
        recorder: CheckRecorder | None = None,
    ) -> tuple[Path, dict[str, object]]:
        """上位原本・生成契約・出力スキーマを照合して派生資産を取得または原子的生成する。

        排他ロック取得後および生成完了後・`CURRENT` 更新直前にも上位原本と生成契約の
        同一性を再照合し、生成途中の原本・コード・設定変更を拒否する。
        """
        self._verify_upstream(contract, upstream_roots, recorder=recorder)
        initial_doc, initial_sha = contract.snapshot()

        with _exclusive_file_lock(
            cache_dir / self.LOCK_NAME,
            timeout_sec=self.lock_timeout_sec,
            busy_message=f"派生資産キャッシュ {cache_dir} は別の処理が生成中です",
        ):
            self._verify_upstream(contract, upstream_roots, recorder=recorder)
            contract_doc, contract_sha256 = contract.snapshot()
            if contract_sha256 != initial_sha:
                raise ValueError(
                    "派生資産ロック待機中に生成契約（コード・設定・出力スキーマ）が変更されました"
                )
            _ = initial_doc

            state = self._inspect_published_state(cache_dir)
            if state is not None:
                gen_dir, manifest, manifest_sha = state
                if manifest.get("contract_sha256") == contract_sha256:
                    files_dir = gen_dir / self.FILES_DIR
                    actual_hashes = validate_artifact_dir(files_dir, contract.output_contract)
                    expected_files = cast(dict[str, str], manifest["files"])
                    if actual_hashes != expected_files:
                        raise ValueError(
                            "同一生成契約の派生資産ハッシュが不一致です（改ざんまたは破損）"
                        )
                    self._register_derived_in_recorder(
                        recorder, contract.name, gen_dir, actual_hashes, manifest_sha
                    )
                    receipt: dict[str, object] = {
                        "name": contract.name,
                        "schema_version": contract.schema_version,
                        "generation": manifest["generation"],
                        "cache_hit": True,
                        "contract_sha256": contract_sha256,
                        "manifest_sha256": manifest_sha,
                        "files": actual_hashes,
                    }
                    return files_dir, receipt

            gen_id = f"g-{contract_sha256[:12]}-{uuid.uuid4().hex[:8]}"
            tmp_dir = cache_dir / f"{self.TMP_PREFIX}{gen_id}"
            tmp_files = tmp_dir / self.FILES_DIR
            tmp_files.mkdir(parents=True)
            started = time.perf_counter()
            try:
                compute(tmp_files)
                # 生成完了後・正式公開前に上位原本と生成契約（コード・設定・出力スキーマ）を再照合する
                self._verify_upstream(contract, upstream_roots, recorder=None)
                _, post_contract_sha = contract.snapshot()
                if post_contract_sha != contract_sha256:
                    raise ValueError(
                        "派生資産の生成中に生成コード・設定または出力契約が変更されました"
                    )

                actual_hashes = validate_artifact_dir(tmp_files, contract.output_contract)
                compute_sec = round(time.perf_counter() - started, 6)
                manifest_doc: dict[str, object] = {
                    "generation": gen_id,
                    "name": contract.name,
                    "schema_version": contract.schema_version,
                    "contract_sha256": contract_sha256,
                    "contract": contract_doc,
                    "files": actual_hashes,
                    "compute_sec": compute_sec,
                }
                manifest_path = tmp_dir / self.MANIFEST_NAME
                with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
                    handle.write(canonical_json(manifest_doc) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                manifest_sha = file_sha256(manifest_path)

                generations_dir = cache_dir / self.GENERATIONS_DIR
                generations_dir.mkdir(parents=True, exist_ok=True)
                gen_dir = generations_dir / gen_id
                tmp_dir.rename(gen_dir)

                _write_atomic_text(
                    cache_dir / self.CURRENT_MARKER,
                    canonical_json({"generation": gen_id, "manifest_sha256": manifest_sha}) + "\n",
                )
            except BaseException:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise

            self._register_derived_in_recorder(
                recorder, contract.name, gen_dir, actual_hashes, manifest_sha
            )
            receipt = {
                "name": contract.name,
                "schema_version": contract.schema_version,
                "generation": gen_id,
                "cache_hit": False,
                "contract_sha256": contract_sha256,
                "manifest_sha256": manifest_sha,
                "compute_sec": compute_sec,
                "files": actual_hashes,
            }
            return gen_dir / self.FILES_DIR, receipt


# --- G308: Analysis Provenance ---


@dataclass(frozen=True)
class AnalysisManifest:
    """報告書・知見カードの定量集計に対する軽量 provenance マニフェスト（Git 管理可）。

    大容量の行単位データや予測配列自体は `outputs/`（Git 管理外）に残し、
    必要なら `external_outputs` にハッシュだけを記録して追跡する。
    """

    analysis_id: str
    competition_id: str
    input_runs: Mapping[str, Mapping[str, str]]
    code_files: Mapping[str, str]
    parameters: Mapping[str, object]
    results: Mapping[str, object]
    external_outputs: Mapping[str, str] = field(default_factory=dict[str, str])

    def __post_init__(self) -> None:
        if _ID_RE.fullmatch(self.analysis_id) is None:
            raise ValueError(f"analysis_id が不正です: {self.analysis_id!r}")
        if not self.competition_id.strip():
            raise ValueError("competition_id が空です")
        if not self.input_runs:
            raise ValueError("input_runs は 1 件以上必要です")
        for run_ref, artifacts in self.input_runs.items():
            _, run_id = _split_analysis_run_ref(run_ref)
            validate_run_id(run_id)
            if not artifacts:
                raise ValueError(f"input_runs[{run_ref}] に 1 件以上の成果物が必要です")
            for art_name, digest in artifacts.items():
                validate_relative_posix_path(art_name, allow_nested=False)
                validate_sha256(digest, f"input_runs[{run_ref}][{art_name}]")
        if not self.code_files:
            raise ValueError("code_files は 1 件以上必要です")
        for rel_path, digest in self.code_files.items():
            validate_relative_posix_path(rel_path)
            validate_sha256(digest, f"code_files[{rel_path}]")
        for rel_path, digest in self.external_outputs.items():
            validate_relative_posix_path(rel_path)
            validate_sha256(digest, f"external_outputs[{rel_path}]")
        canonical_json(dict(self.parameters))
        canonical_json(dict(self.results))


def _split_analysis_run_ref(run_ref: str) -> tuple[Literal["cv", "export"], str]:
    if run_ref.startswith("export:"):
        return "export", run_ref.removeprefix("export:")
    if run_ref.startswith("cv:"):
        return "cv", run_ref.removeprefix("cv:")
    return "cv", run_ref


def write_analysis_bundle(path: Path, manifest: AnalysisManifest) -> Path:
    """`AnalysisManifest` を機械可読な正規 JSON として原子的に書き出す。"""
    results_doc = dict(manifest.results)
    document: dict[str, object] = {
        "schema_version": 1,
        "analysis_id": manifest.analysis_id,
        "competition_id": manifest.competition_id,
        "input_runs": {
            run_ref: dict(sorted(arts.items()))
            for run_ref, arts in sorted(manifest.input_runs.items())
        },
        "code_files": dict(sorted(manifest.code_files.items())),
        "parameters": dict(manifest.parameters),
        "results": results_doc,
        "results_sha256": canonical_sha256(results_doc),
        "external_outputs": dict(sorted(manifest.external_outputs.items())),
    }
    _write_atomic_text(path, canonical_json(document) + "\n")
    return path


class AnalysisInputContract(TypedDict):
    """実行設定と実入力から独立に解決する分析契約。全フィールドが必須。"""

    analysis_id: str
    competition_id: str
    input_runs: Mapping[str, Mapping[str, str]]
    code_files: Mapping[str, str]
    parameters: Mapping[str, object]
    external_outputs: Mapping[str, str]


@dataclass(frozen=True)
class AnalysisVerificationReport:
    """分析 manifest 検証で実際に確認できた水準（同一性 vs 再生成）を明示する報告。"""

    manifest: AnalysisManifest
    level: AnalysisVerificationLevel
    verified_checks: tuple[str, ...]
    unverified_aspects: tuple[str, ...]


def audit_analysis_bundle(
    path: Path,
    *,
    cv_store: RunStore,
    repo_root: Path,
    export_store: RunStore | None = None,
    external_root: Path | None = None,
    recompute: Callable[[AnalysisManifest], Mapping[str, object]] | None = None,
    policy: ReconciliationPolicy = ReconciliationPolicy(),
    require_level: AnalysisVerificationLevel = "analysis_identity",
    expected_inputs: AnalysisInputContract | None = None,
) -> AnalysisVerificationReport:
    """保存済み `AnalysisManifest` の同一性を照合し、`recompute` 指定時は結果全体を再生成照合する。

    - `recompute` 未指定: 入力・コード・保存結果ハッシュの一致を確認し `level="analysis_identity"` を返す
    - `recompute` 指定: 原始成果物から集計を再構築して `manifest.results` 全体と完全照合し、
      `level="analysis_reproduced"` を返す
    - `expected_inputs` 指定時は独立に解決した入力契約を照合する。入力発見・外部出力再生成は行わない
    """
    raw = path.read_bytes()
    decoded = _loads_strict_json(raw, str(path))
    if not isinstance(decoded, dict):
        raise ValueError(f"{path}: AnalysisManifest のルートがオブジェクトではありません")
    doc = cast(dict[str, object], decoded)
    expected_keys = {
        "schema_version",
        "analysis_id",
        "competition_id",
        "input_runs",
        "code_files",
        "parameters",
        "results",
        "results_sha256",
        "external_outputs",
    }
    if set(doc) != expected_keys or doc["schema_version"] != 1:
        raise ValueError(f"{path}: AnalysisManifest のスキーマが不正です")

    results = doc["results"]
    if not isinstance(results, dict):
        raise ValueError(f"{path}: results がオブジェクトではありません")
    results_dict = cast(dict[str, object], results)
    if doc["results_sha256"] != canonical_sha256(results_dict):
        raise ValueError(f"{path}: results_sha256 が results 内容と一致しません")

    raw_input_runs = doc["input_runs"]
    raw_code_files = doc["code_files"]
    raw_parameters = doc["parameters"]
    raw_external = doc["external_outputs"]
    if (
        not isinstance(doc["analysis_id"], str)
        or not isinstance(doc["competition_id"], str)
        or not isinstance(raw_input_runs, dict)
        or not isinstance(raw_code_files, dict)
        or not isinstance(raw_parameters, dict)
        or not isinstance(raw_external, dict)
    ):
        raise ValueError(f"{path}: AnalysisManifest のフィールド型が不正です")

    input_runs: dict[str, dict[str, str]] = {}
    for run_ref, arts in cast(dict[str, object], raw_input_runs).items():
        if not isinstance(arts, dict):
            raise ValueError(f"{path}: input_runs[{run_ref}] がオブジェクトではありません")
        input_runs[run_ref] = {
            k: validate_sha256(v, f"input_runs[{run_ref}][{k}]")
            for k, v in cast(dict[str, object], arts).items()
        }

    code_files = {
        k: validate_sha256(v, f"code_files[{k}]")
        for k, v in cast(dict[str, object], raw_code_files).items()
    }
    external_outputs = {
        k: validate_sha256(v, f"external_outputs[{k}]")
        for k, v in cast(dict[str, object], raw_external).items()
    }

    manifest = AnalysisManifest(
        analysis_id=doc["analysis_id"],
        competition_id=doc["competition_id"],
        input_runs=input_runs,
        code_files=code_files,
        parameters=cast(dict[str, object], raw_parameters),
        results=results_dict,
        external_outputs=external_outputs,
    )

    if expected_inputs is not None:
        contract_keys = expected_keys - {"schema_version", "results", "results_sha256"}
        if set(expected_inputs) != contract_keys:
            raise ValueError(f"{path}: 期待する分析入力契約の項目が不正です")
        expected_document = {
            **expected_inputs,
            "input_runs": {
                ref: dict(artifacts) for ref, artifacts in expected_inputs["input_runs"].items()
            },
            "code_files": dict(expected_inputs["code_files"]),
            "parameters": dict(expected_inputs["parameters"]),
            "external_outputs": dict(expected_inputs["external_outputs"]),
        }
        saved_document = {key: doc[key] for key in contract_keys}
        if canonical_json(expected_document) != canonical_json(saved_document):
            raise ValueError(f"{path}: 分析入力契約が期待値と一致しません")

    for run_ref, arts in manifest.input_runs.items():
        scope, run_id = _split_analysis_run_ref(run_ref)
        if scope == "export":
            if export_store is None:
                raise ValueError(f"export run {run_id!r} の照合には export_store が必要です")
            target_store = export_store
        else:
            target_store = cv_store
        record = target_store.record(run_id)
        evidence_name = "export_evidence.json" if scope == "export" else "cv_evidence.json"
        if evidence_name in record.artifacts:
            target_store.artifact_path(run_id, evidence_name)
        for art_name, expected_digest in arts.items():
            if record.artifacts.get(art_name) != expected_digest:
                raise ValueError(f"分析入力 {run_ref}/{art_name} のハッシュが記録と一致しません")
            target_store.artifact_path(run_id, art_name)

    resolved_repo = repo_root.resolve()
    for rel_path, expected_digest in manifest.code_files.items():
        target = (resolved_repo / validate_relative_posix_path(rel_path)).resolve()
        if not target.is_relative_to(resolved_repo) or not target.is_file():
            raise FileNotFoundError(f"分析コードが見つかりません: {rel_path}")
        if file_sha256(target) != expected_digest:
            raise ValueError(f"分析コードのハッシュが一致しません: {rel_path}")

    if manifest.external_outputs:
        if external_root is None:
            raise ValueError("external_outputs の照合には external_root が必要です")
        resolved_ext = external_root.resolve()
        for rel_path, expected_digest in manifest.external_outputs.items():
            target = (resolved_ext / validate_relative_posix_path(rel_path)).resolve()
            if not target.is_relative_to(resolved_ext) or not target.is_file():
                raise FileNotFoundError(f"外部集計出力が見つかりません: {rel_path}")
            if file_sha256(target) != expected_digest:
                raise ValueError(f"外部集計出力のハッシュが一致しません: {rel_path}")

    verified_checks: list[str] = ["manifest_schema", "results_sha256", "input_runs", "code_files"]
    if expected_inputs is not None:
        verified_checks.append("expected_analysis_inputs")
    if manifest.external_outputs:
        verified_checks.append("external_outputs_hash")

    if recompute is not None:
        recomputed = dict(recompute(manifest))
        norm_tolerances = {_normalize_pointer(k): v for k, v in policy.tolerances.items()}
        norm_unrecomputable = frozenset(_normalize_pointer(k) for k in policy.unrecomputable)
        seen_unrecomputable: set[str] = set()
        _compare_evidence(
            results_dict,
            recomputed,
            path="",
            tolerances=norm_tolerances,
            unrecomputable=norm_unrecomputable,
            seen_unrecomputable=seen_unrecomputable,
            allow_int_float=policy.allow_int_float,
        )
        missing_unrecomputable = sorted(norm_unrecomputable - seen_unrecomputable)
        if missing_unrecomputable:
            raise ValueError(
                f"unrecomputable に指定されたキーが分析結果に存在しません: {missing_unrecomputable}"
            )
        if norm_unrecomputable:
            verified_checks.append("results_recomputation_partial")
            unverified_partial = [
                *(f"unrecomputable_results:{k}" for k in sorted(norm_unrecomputable)),
                *(("external_outputs_recomputation",) if manifest.external_outputs else ()),
            ]
            if require_level == "analysis_reproduced":
                raise ValueError(
                    f"{path}: unrecomputable 項目（{sorted(norm_unrecomputable)}）が存在するため "
                    "analysis_reproduced 水準を満たしません"
                )
            return AnalysisVerificationReport(
                manifest=manifest,
                level="analysis_identity",
                verified_checks=tuple(verified_checks),
                unverified_aspects=tuple(unverified_partial),
            )
        verified_checks.append("results_recomputation")
        unverified_repro: tuple[str, ...] = (
            ("external_outputs_recomputation",) if manifest.external_outputs else ()
        )
        return AnalysisVerificationReport(
            manifest=manifest,
            level="analysis_reproduced",
            verified_checks=tuple(verified_checks),
            unverified_aspects=unverified_repro,
        )

    if require_level == "analysis_reproduced":
        raise ValueError(
            f"{path}: analysis_reproduced 水準の検証には recompute による集計再構築が必要です"
        )
    unverified_identity: tuple[str, ...] = (
        ("results_recomputation", "external_outputs_recomputation")
        if manifest.external_outputs
        else ("results_recomputation",)
    )
    return AnalysisVerificationReport(
        manifest=manifest,
        level="analysis_identity",
        verified_checks=tuple(verified_checks),
        unverified_aspects=unverified_identity,
    )


def verify_analysis_bundle(
    path: Path,
    *,
    cv_store: RunStore,
    repo_root: Path,
    export_store: RunStore | None = None,
    external_root: Path | None = None,
    recompute: Callable[[AnalysisManifest], Mapping[str, object]] | None = None,
    policy: ReconciliationPolicy = ReconciliationPolicy(),
    require_level: AnalysisVerificationLevel = "analysis_identity",
) -> AnalysisManifest:
    """保存済み `AnalysisManifest` の入力 run 成果物・集計コード・結果ハッシュ（および任意の再生成）を再照合する。"""
    return audit_analysis_bundle(
        path,
        cv_store=cv_store,
        repo_root=repo_root,
        export_store=export_store,
        external_root=external_root,
        recompute=recompute,
        policy=policy,
        require_level=require_level,
    ).manifest


# --- Quality Gate v3 ポリシーと保証ブロック ---


@dataclass(frozen=True)
class GatePolicy:
    """`quality-gates.toml` から読み込むコンペ単位の Quality Gate ポリシー。"""

    version: Literal[1, 2, 3]
    task_family: str | None = None
    uses_external_assets: bool = False
    uses_pretrained_model: bool = False
    uses_derived_cache: bool = False
    has_postprocessing: bool = False
    has_dual_execution_path: bool = False
    uses_holdout: bool = False
    external_evaluation: Literal["kaggle_late", "unavailable"] = "kaggle_late"
    external_evaluation_reason: str = ""
    required_invariants: tuple[str, ...] = ()
    not_applicable: Mapping[str, str] = field(default_factory=dict[str, str])


def _parse_bool_flag(table: Mapping[str, object], key: str) -> bool:
    raw = table.get(key, False)
    if type(raw) is not bool:
        raise ValueError(f"quality-gates.toml: [v3].{key} は真偽値である必要があります")
    return raw


def _parse_gate_policy_bytes(raw_bytes: bytes) -> GatePolicy:
    raw_doc = tomllib.loads(raw_bytes.decode("utf-8"))
    version = raw_doc.get("version", 1)
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError("未対応の Quality Gate バージョン")
    if version in (1, 2):
        return GatePolicy(version=version)

    extra_top = sorted(set(raw_doc) - {"version", "v3"})
    if extra_top:
        raise ValueError(f"quality-gates.toml: 未対応のトップレベル項目があります: {extra_top}")
    v3_raw = raw_doc.get("v3")
    if not isinstance(v3_raw, dict):
        raise ValueError("Quality Gate v3 では [v3] セクションの宣言が必須です")
    v3 = cast(dict[str, object], v3_raw)
    unknown_v3 = sorted(set(v3) - _KNOWN_V3_KEYS)
    if unknown_v3:
        raise ValueError(f"quality-gates.toml: [v3] に未対応のキーがあります: {unknown_v3}")

    task_family_raw = v3.get("task_family")
    if task_family_raw is not None and (
        not isinstance(task_family_raw, str) or not task_family_raw.strip()
    ):
        raise ValueError("quality-gates.toml: [v3].task_family は非空の文字列が必要です")

    uses_external_assets = _parse_bool_flag(v3, "uses_external_assets")
    uses_pretrained_model = _parse_bool_flag(v3, "uses_pretrained_model")
    uses_derived_cache = _parse_bool_flag(v3, "uses_derived_cache")
    has_postprocessing = _parse_bool_flag(v3, "has_postprocessing")
    has_dual_execution_path = _parse_bool_flag(v3, "has_dual_execution_path")
    uses_holdout = _parse_bool_flag(v3, "uses_holdout")

    bool_flag_values: dict[str, bool] = {
        "uses_external_assets": uses_external_assets,
        "uses_pretrained_model": uses_pretrained_model,
        "uses_derived_cache": uses_derived_cache,
        "has_postprocessing": has_postprocessing,
        "has_dual_execution_path": has_dual_execution_path,
        "uses_holdout": uses_holdout,
    }

    ext_eval_raw = v3.get("external_evaluation", "kaggle_late")
    if ext_eval_raw not in ("kaggle_late", "unavailable"):
        raise ValueError(
            "quality-gates.toml: [v3].external_evaluation は 'kaggle_late' または 'unavailable' が必要です"
        )
    ext_eval: Literal["kaggle_late", "unavailable"] = ext_eval_raw
    ext_reason_raw = v3.get("external_evaluation_reason", "")
    if not isinstance(ext_reason_raw, str):
        raise ValueError("quality-gates.toml: [v3].external_evaluation_reason は文字列が必要です")
    if ext_eval == "unavailable":
        if not ext_reason_raw.strip():
            raise ValueError(
                "external_evaluation='unavailable' では external_evaluation_reason の明記が必須です"
            )
        if not uses_holdout:
            raise ValueError(
                "external_evaluation='unavailable' では uses_holdout = true（隔離ホールドアウト）が必須です"
            )

    req_raw = v3.get("required_invariants", [])
    if not isinstance(req_raw, list):
        raise ValueError("quality-gates.toml: [v3].required_invariants は文字列配列が必要です")
    required_invariants: list[str] = []
    for item in cast(list[object], req_raw):
        if not isinstance(item, str) or not item.strip():
            raise ValueError("quality-gates.toml: required_invariants の要素が不正です")
        if item in STRUCTURAL_CHECKS:
            raise ValueError(f"構造的必須検査を required_invariants に重複指定できません: {item}")
        required_invariants.append(item)
    if len(set(required_invariants)) != len(required_invariants):
        raise ValueError("quality-gates.toml: required_invariants に重複があります")

    na_raw = v3.get("not_applicable", {})
    if not isinstance(na_raw, dict):
        raise ValueError("quality-gates.toml: [v3.not_applicable] はテーブルである必要があります")
    not_applicable: dict[str, str] = {}
    for key, reason in cast(dict[str, object], na_raw).items():
        if not key.strip():
            raise ValueError("quality-gates.toml: [v3.not_applicable] のキーが空です")
        if key in STRUCTURAL_CHECKS:
            raise ValueError(
                f"構造的に必須な検査を [v3.not_applicable] で免除することはできません: {key}"
            )
        if key in required_invariants:
            raise ValueError(
                f"required_invariants と [v3.not_applicable] に同一検査を指定できません: {key}"
            )
        if key not in _CONDITIONAL_CHECK_TO_FLAG:
            raise ValueError(f"未知の検査 ID を [v3.not_applicable] に指定できません: {key}")
        flag_name = _CONDITIONAL_CHECK_TO_FLAG[key]
        if bool_flag_values[flag_name]:
            raise ValueError(
                f"quality-gates.toml: [v3].{flag_name} = true と [v3.not_applicable].{key} が矛盾しています"
            )
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                f"quality-gates.toml: [v3.not_applicable].{key} には非空の理由が必要です"
            )
        not_applicable[key] = reason.strip()

    return GatePolicy(
        version=3,
        task_family=task_family_raw,
        uses_external_assets=uses_external_assets,
        uses_pretrained_model=uses_pretrained_model,
        uses_derived_cache=uses_derived_cache,
        has_postprocessing=has_postprocessing,
        has_dual_execution_path=has_dual_execution_path,
        uses_holdout=uses_holdout,
        external_evaluation=ext_eval,
        external_evaluation_reason=ext_reason_raw.strip(),
        required_invariants=tuple(required_invariants),
        not_applicable=not_applicable,
    )


def parse_gate_policy_bytes(raw_bytes: bytes) -> GatePolicy:
    """`quality-gates.toml` の生バイト列を解析・検証して `GatePolicy` を返す。"""
    return _parse_gate_policy_bytes(raw_bytes)


def load_gate_policy_with_hash(store: RunStore) -> tuple[GatePolicy | None, str | None]:
    """`quality-gates.toml` を単一読み込みし、解析結果と同一バイト列の SHA-256 を返す。"""
    marker = store.competition_dir / QUALITY_GATE_MARKER
    if not marker.is_file():
        return None, None
    raw_bytes = marker.read_bytes()
    return _parse_gate_policy_bytes(raw_bytes), hashlib.sha256(raw_bytes).hexdigest()


def load_gate_policy(store: RunStore) -> GatePolicy | None:
    """`quality-gates.toml` を読み込み、バージョンと v3 契約宣言を検証する。"""
    policy, _ = load_gate_policy_with_hash(store)
    return policy


def audit_policy_transition(previous: GatePolicy, current: GatePolicy) -> list[str]:
    """ポリシー変更における降格・契約弱体化を列挙する（CI・レビュー補助用）。"""
    findings: list[str] = []
    if current.version < previous.version:
        findings.append(
            f"Quality Gate バージョンが降格しています: v{previous.version} -> v{current.version}"
        )
    if previous.version == 3 and current.version == 3:
        for flag in _V3_BOOL_FLAGS:
            if getattr(previous, flag) and not getattr(current, flag):
                findings.append(f"[v3].{flag} が true から false へ弱体化しています")
        removed = sorted(set(previous.required_invariants) - set(current.required_invariants))
        if removed:
            findings.append(f"required_invariants から必須検査が削除されました: {removed}")
        added_na = sorted(set(current.not_applicable) - set(previous.not_applicable))
        if added_na:
            findings.append(f"[v3.not_applicable] に適用除外が追加されました: {added_na}")
        if (
            previous.external_evaluation == "kaggle_late"
            and current.external_evaluation == "unavailable"
        ):
            findings.append("external_evaluation が kaggle_late から unavailable に変更されました")
    return findings


def assert_no_policy_weakening(previous: GatePolicy, current: GatePolicy) -> None:
    """ポリシーの降格または契約弱体化があれば `ValueError` を送出する。"""
    findings = audit_policy_transition(previous, current)
    if findings:
        raise ValueError("Quality Gate ポリシーの弱体化を検出しました: " + "; ".join(findings))


def required_cv_check_specs(policy: GatePolicy) -> dict[str, CheckRequirement]:
    """v3 ポリシーから必須 CV 検査の種類・境界・実行方式・資産結合の契約辞書を返す。"""
    specs: dict[str, CheckRequirement] = {}
    for flag, check_name in _CONDITIONAL_FLAG_TO_CHECK.items():
        if getattr(policy, flag):
            specs[check_name] = _STANDARD_CHECK_SPECS[check_name]
    for inv_name in policy.required_invariants:
        if inv_name in _STANDARD_CHECK_SPECS:
            specs[inv_name] = _STANDARD_CHECK_SPECS[inv_name]
        else:
            specs[inv_name] = CheckRequirement(
                name=inv_name,
                allowed_kinds=frozenset({"invariant", "parity"}),
                allowed_boundaries=_ALL_BOUNDARIES,
            )
    return specs


def export_reload_requirement() -> CheckRequirement:
    """`export_reload` 必須検査の契約定義を返す。"""
    return _STANDARD_CHECK_SPECS["export_reload"]


def required_cv_checks(policy: GatePolicy) -> tuple[frozenset[str], frozenset[str]]:
    """v3 ポリシーから必須検査名集合と資産アンカー必須検査名集合を算出する。"""
    specs = required_cv_check_specs(policy)
    required = frozenset(specs)
    asset_anchored = frozenset(name for name, spec in specs.items() if spec.require_asset_anchor)
    return required, asset_anchored


def _assert_unique_check_names(checks: Sequence[Mapping[str, object]], label: str) -> None:
    seen: set[str] = set()
    for entry in checks:
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label}: checks 項目に不正な検査名があります")
        if name in seen:
            raise ValueError(f"{label}: checks に重複する検査 ID があります: {name}")
        seen.add(name)


def validate_v3_assurance(
    run_id: str, evidence_name: str, assurance_obj: object
) -> dict[str, object]:
    """封印済み v3 assurance ブロックの構造と契約指紋を検証する。"""
    if not isinstance(assurance_obj, dict):
        raise ValueError(f"{run_id}: {evidence_name} の v3 assurance 形式が不正です")
    assurance = cast(dict[str, object], assurance_obj)
    expected_keys = _CV_ASSURANCE_KEYS if evidence_name == CV_EVIDENCE else _EXPORT_ASSURANCE_KEYS
    if frozenset(assurance) != expected_keys:
        raise ValueError(f"{run_id}: {evidence_name} の v3 assurance キー集合が不正です")
    validate_sha256(assurance["policy_hash"], f"{run_id}.policy_hash")
    validate_sha256(assurance["artifact_contract_sha256"], f"{run_id}.artifact_contract_sha256")
    if not isinstance(assurance["valid_masks_sha256"], dict):
        raise ValueError(f"{run_id}: {evidence_name} の valid_masks_sha256 が不正です")
    for mk, mv in cast(dict[str, object], assurance["valid_masks_sha256"]).items():
        validate_sha256(mv, f"{run_id}.valid_masks_sha256[{mk}]")
    if not isinstance(assurance["reconciliation_contracts"], dict):
        raise ValueError(f"{run_id}: {evidence_name} の reconciliation_contracts が不正です")
    for rk, rv in cast(dict[str, object], assurance["reconciliation_contracts"]).items():
        validate_sha256(rv, f"{run_id}.reconciliation_contracts[{rk}]")
    checks = assurance["checks"]
    if not isinstance(checks, list) or not checks:
        raise ValueError(f"{run_id}: {evidence_name} の v3 checks が空または不正です")
    _assert_unique_check_names(
        cast(list[Mapping[str, object]], checks), f"{run_id}: {evidence_name}"
    )
    return assurance


def build_cv_assurance(
    *,
    policy: GatePolicy,
    policy_hash: str,
    dependency_contracts: Sequence[tuple[str, str]],
    checked_artifacts: Mapping[str, str],
    artifact_contract_sha256: str,
    valid_masks_sha256: Mapping[str, str],
    reconciled_artifacts: Mapping[str, str],
    reconciliation_contracts: Mapping[str, str],
    checks: list[dict[str, object]],
) -> dict[str, object]:
    """CV 証跡へ封印する v3 assurance 辞書を構築する。"""
    _assert_unique_check_names(checks, "build_cv_assurance")
    return {
        "policy_hash": validate_sha256(policy_hash, "policy_hash"),
        "external_evaluation": policy.external_evaluation,
        "dependency_contracts": dict(sorted(dependency_contracts)),
        "artifact_hashes": dict(sorted(checked_artifacts.items())),
        "artifact_contract_sha256": validate_sha256(
            artifact_contract_sha256, "artifact_contract_sha256"
        ),
        "valid_masks_sha256": dict(sorted(valid_masks_sha256.items())),
        "reconciled_artifacts": dict(sorted(reconciled_artifacts.items())),
        "reconciliation_contracts": dict(sorted(reconciliation_contracts.items())),
        "checks": checks,
    }


def build_export_assurance(
    *,
    policy: GatePolicy,
    policy_hash: str,
    checked_artifacts: Mapping[str, str],
    artifact_contract_sha256: str,
    valid_masks_sha256: Mapping[str, str],
    reconciled_artifacts: Mapping[str, str],
    reconciliation_contracts: Mapping[str, str],
    checks: list[dict[str, object]],
) -> dict[str, object]:
    """export 証跡へ封印する v3 assurance 辞書を構築する。"""
    _assert_unique_check_names(checks, "build_export_assurance")
    return {
        "policy_hash": validate_sha256(policy_hash, "policy_hash"),
        "external_evaluation": policy.external_evaluation,
        "winner_gate_version": 3,
        "artifact_hashes": dict(sorted(checked_artifacts.items())),
        "artifact_contract_sha256": validate_sha256(
            artifact_contract_sha256, "artifact_contract_sha256"
        ),
        "valid_masks_sha256": dict(sorted(valid_masks_sha256.items())),
        "reconciled_artifacts": dict(sorted(reconciled_artifacts.items())),
        "reconciliation_contracts": dict(sorted(reconciliation_contracts.items())),
        "checks": checks,
    }
