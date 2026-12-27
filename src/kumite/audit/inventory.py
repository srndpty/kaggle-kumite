"""現行カタログのディレクトリ内でのみログを解釈する。"""

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

from kumite.catalog import Competition
from kumite.contracts import canonical_sha256, validate_v3_assurance
from kumite.experiments import ExperimentRecord
from kumite.provenance import file_sha256
from kumite.quality_gates import load_gate_policy, verify_dependencies
from kumite.runs import RunStore, validate_run_id

Doc = dict[str, Any]
LEVELS = ("inventory", "integrity", "rescore", "analysis")
PASS = "PASS"
FAIL = "FAIL"
UNKNOWN = "UNVERIFIED"
NA = "NOT_APPLICABLE"
ERROR = "ERROR"


class InvalidEvidence(ValueError):
    """監査対象に起因する形式違反・矛盾。"""


class Document(dict[str, Any]):
    def __missing__(self, key: str) -> Any:
        raise InvalidEvidence("必須フィールド欠落")


def numeric(v: Any) -> bool:
    return type(v) in (int, float) and math.isfinite(v)


def object_pairs(pairs: list[tuple[str, Any]]) -> Doc:
    out: Doc = Document()
    for k, v in pairs:
        if k in out:
            raise InvalidEvidence("JSON キー重複")
        out[k] = v
    return out


def finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise InvalidEvidence("非有限値")
    return value


def decode(raw: str) -> Any:
    return json.loads(
        raw, object_pairs_hook=object_pairs, parse_constant=finite_float, parse_float=finite_float
    )


@dataclass
class Audit:
    root: Path
    item: Competition
    level: str
    state: str
    note: str
    hashes: dict[str, str] = field(default_factory=lambda: {})
    checks: list[Doc] = field(default_factory=lambda: [])
    runs: dict[str, ExperimentRecord] = field(default_factory=lambda: {})
    exports: dict[str, ExperimentRecord] = field(default_factory=lambda: {})
    result: Doc = field(default_factory=lambda: {})

    @property
    def directory(self) -> Path:
        return self.root / "competitions" / self.item.dir_name

    @property
    def detail(self) -> bool:
        return self.level != "inventory"

    def mark(self, name: str, status: str, reason: str, *, required: bool = True) -> None:
        self.checks.append(dict(item=name, status=status, reason=reason, required=required))

    def relative(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix()

    def digest(self, p: Path) -> str:
        key = self.relative(p)
        if key not in self.hashes:
            self.hashes[key] = file_sha256(p)
        return self.hashes[key]

    def json(self, p: Path) -> Any:
        self.digest(p)
        value = decode(p.read_text("utf8"))
        if not isinstance(value, Document) and not (
            p.name == "official.json" and type(value) is list
        ):
            raise InvalidEvidence("JSON 文書型")
        return cast(Any, value)

    def clean(self) -> bool:
        return all(
            c["status"] in (PASS, NA) or (not c["required"] and c["status"] == UNKNOWN)
            for c in self.checks
        )

    def finish(self) -> Doc:
        for key in ("selection", "external"):
            if not any(c["item"] == key for c in self.checks):
                self.mark(key, UNKNOWN, "前提未確認。実験ログと証跡を確認", required=False)
        for key in ("integrity", "rescore", "analysis", "reexperiment", "leakage"):
            if not any(c["item"] == key for c in self.checks):
                self.mark(
                    key, UNKNOWN, "未実施", required=key in LEVELS[: LEVELS.index(self.level) + 1]
                )
        return dict(
            number=self.item.number,
            slug=self.item.slug,
            title=self.item.title,
            category=self.item.category,
            historical_status=self.state,
            requested_met=self.clean(),
            checks=self.checks,
            hashes=self.hashes,
            **self.result,
        )


def valid_hash(h: object) -> bool:
    return isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) is not None


def parse_record(line: str, c: Competition) -> ExperimentRecord:
    info: Doc = decode(line)
    try:
        r = ExperimentRecord(**info)
        validate_run_id(r.run_id)
    except (TypeError, ValueError) as exc:
        raise InvalidEvidence("ログの列または run ID") from exc
    if type(r.competition_id) is not str or r.competition_id not in {
        str(c.number),
        f"{c.number:03}",
        c.slug,
        c.dir_name,
    }:
        raise InvalidEvidence("現行コンペと不一致")
    if (
        not all(
            isinstance(info[k], str) and info[k]
            for k in ("metric", "data_version", "split_version", "code_version", "data_hash")
        )
        or not isinstance(info.get("split_hash", r.split_hash), str)
        or (not r.split_hash and r.split_version not in ("none", "p0"))
        or type(r.greater_is_better) is not bool
        or type(r.seed) is not int
        or not numeric(r.oof_score)
        or not isinstance(info.get("fold_scores", r.fold_scores), list)
        or not all(numeric(x) for x in r.fold_scores)
        or (r.late_score is not None and not numeric(r.late_score))
        or not isinstance(info.get("params", r.params), dict)
        or not isinstance(info.get("artifacts", r.artifacts), dict)
        or not isinstance(info.get("inputs", r.inputs), dict)
    ):
        raise InvalidEvidence("ログ形式")
    for name, h in r.artifacts.items():
        if not name or name in (".", "..") or any(ch in name for ch in "/\\:") or not valid_hash(h):
            raise InvalidEvidence("成果物参照")
    return r


def logs(a: Audit, export: bool = False) -> None:
    store = RunStore(a.directory / ("outputs/exports" if export else ""))
    path = store.log_path
    records = a.exports if export else a.runs
    name = "exports" if export else "runs"
    entries: list[Doc] = []
    a.result[name] = entries
    if not path.is_file():
        a.mark(name, UNKNOWN, "ログがない。保存先と当時の方式を確認", required=not export)
        return
    a.digest(path)
    raw = path.read_bytes()
    lines = raw.splitlines()
    a.result[name + "_lines"] = len(lines)
    if not lines or not raw.endswith(b"\n"):
        a.mark(name, FAIL, "空または末尾改行なし。原記録を確認")
    invalid: list[int] = []
    for i, line in enumerate(lines, 1):
        try:
            r = parse_record(line.decode("utf8"), a.item)
            if r.run_id in records:
                raise InvalidEvidence("重複")
        except (InvalidEvidence, UnicodeDecodeError, json.JSONDecodeError):
            invalid.append(i)
            continue
        records[r.run_id] = r
        if not r.split_hash:
            a.mark("split:" + r.run_id, UNKNOWN, "当時の分割ハッシュなし", required=False)
        entries.append(
            dict(
                id=r.run_id,
                competition_id=r.competition_id,
                metric=r.metric,
                greater_is_better=r.greater_is_better,
                seed=r.seed,
                data_version=r.data_version,
                data_hash=r.data_hash,
                split_version=r.split_version,
                split_hash=r.split_hash,
                score=r.oof_score,
                late_score=r.late_score,
                role="export" if export else "unknown",
                eligible=None,
                full_refit=(
                    True
                    if export
                    and a.item.dir_name
                    in (
                        "018-mercari-price-suggestion-challenge",
                        "061-statoil-iceberg-classifier-challenge",
                    )
                    and r.run_id in ("baseline", "final")
                    else None
                ),
                artifacts=dict(sorted(r.artifacts.items())),
                location=a.relative(store.runs_dir / r.run_id),
                evidence="cv_evidence.json" in r.artifacts or "export_evidence.json" in r.artifacts,
            )
        )
    if invalid:
        a.mark(name, FAIL, f"形式・所属・重複を確認。該当行 {invalid}")
    elif lines and raw.endswith(b"\n"):
        a.mark(name, PASS, "スキーマ・所属・一意性を確認")


def evidence_version(a: Audit, p: Path, r: ExperimentRecord) -> int:
    proof: Doc = a.json(p)
    if type(proof["source"]) is not str:
        raise InvalidEvidence("証跡ソース形式")
    source: Doc = decode(proof["source"])
    if type(source) is not Document:
        raise InvalidEvidence("ソース形式")
    if "gate_version" in proof:
        version = proof["gate_version"]
        if type(version) is not int or version != 3:
            raise InvalidEvidence("明示できる証跡バージョンは整数の3のみ")
    else:
        version = 2 if "execution" in source else 1
    if version > a.result["contract"]:
        raise InvalidEvidence("証跡バージョン")
    if version == 3:
        try:
            validate_v3_assurance(r.run_id, p.name, proof["assurance"])
        except ValueError as exc:
            raise InvalidEvidence("保証形式") from exc
    fields = asdict(r)
    for key in ("late_score", "created_at", "artifacts", "conclusion", "next_experiment"):
        del fields[key]
    if proof["record"] != fields or proof["artifacts"] != {
        k: h for k, h in r.artifacts.items() if k != p.name
    }:
        raise InvalidEvidence("封印とログ不一致")
    return version


def export_inputs(r: ExperimentRecord) -> dict[str, str]:
    if not r.inputs or any(not key.startswith("cv:") for key in r.inputs):
        raise InvalidEvidence("export の空入力または cv: 欠落")
    inputs = {key.removeprefix("cv:"): h for key, h in r.inputs.items()}
    for key in inputs:
        parent = key.partition("/")[0]
        if not valid_hash(inputs.get(parent + "/cv_evidence.json")):
            raise InvalidEvidence("export の CV 依存証跡")
    return inputs


def dependencies(a: Audit, r: ExperimentRecord, is_export: bool) -> None:
    """公開 API で親の登録・実体・証跡・循環を検査。export は CV と別の ID 空間。"""
    store = RunStore(a.directory)
    inputs = export_inputs(r) if is_export else r.inputs
    if not all(valid_hash(h) for h in inputs.values()):
        raise InvalidEvidence("依存ハッシュ")
    try:
        verify_dependencies(store, inputs, run_id=None if is_export else r.run_id)
    except (ValueError, LookupError) as exc:
        raise InvalidEvidence("CV 依存の参照・証跡または循環") from exc
    if not is_export:
        return
    # _verify_export_dependencies が追加で照合する v3 親の実行契約。
    for name in sorted({key.partition("/")[0] for key in inputs}):
        proof = a.json(store.runs_dir / name / "cv_evidence.json")
        if "gate_version" not in proof:
            continue
        contracts: Doc = proof["assurance"]["dependency_contracts"]
        if type(contracts) is not Document:
            raise InvalidEvidence("親の依存契約形式")
        for parent, expected in contracts.items():
            if parent not in a.runs or not valid_hash(expected):
                raise InvalidEvidence("親の依存契約参照")
            path = store.runs_dir / parent / "cv_evidence.json"
            if a.runs[parent].artifacts.get(path.name) != a.digest(path):
                raise InvalidEvidence("親の証跡ハッシュ")
            execution: Doc = decode(a.json(path)["source"])["execution"]
            if type(execution) is not Document or canonical_sha256(execution) != expected:
                raise InvalidEvidence("親の実行契約ハッシュ")


def artifacts(a: Audit) -> None:
    missing: list[str] = []
    broken: list[str] = []
    count = 0
    for is_export, records in [(False, a.runs), (True, a.exports)]:
        store = RunStore(a.directory / ("outputs/exports" if is_export else ""))
        for entry in a.result["exports" if is_export else "runs"]:
            run = entry["id"]
            r = records[run]
            if not r.artifacts:
                missing.append(run)
            for name, h in sorted(r.artifacts.items()):
                p = store.runs_dir / run / name
                label = a.relative(p)
                if not p.is_file():
                    missing.append(label)
                elif not p.stat().st_size:
                    broken.append(label)
                elif a.detail:
                    try:
                        store.artifact_path(run, name)
                    except ValueError:
                        broken.append(label)
                        a.digest(p)
                        continue
                    try:
                        a.hashes[label] = h
                        if name in ("cv_evidence.json", "export_evidence.json"):
                            entry["evidence_version"] = evidence_version(a, p, r)
                        count += 1
                    except (InvalidEvidence, UnicodeDecodeError, json.JSONDecodeError):
                        broken.append(label)
                else:
                    count += 1
            if a.detail and a.result["contract"]:
                try:
                    dependencies(a, r, is_export)
                except FileNotFoundError:
                    # 登録済み実ファイルの欠落は上の全件走査で一度だけ集計する。
                    a.mark("dependencies:" + run, UNKNOWN, "親の保存物不足")
                except InvalidEvidence as exc:
                    broken.append(run + " の " + str(exc))
            elif a.detail:
                # 契約導入前の参照表記を維持する。
                for key, h in r.inputs.items():
                    if "/" not in key:
                        missing.append(run + " の未対応入力参照")
                        continue
                    parent, file = key.split("/", 1)
                    if not valid_hash(h):
                        broken.append(run + " の依存ハッシュ")
                        continue
                    link = a.runs.get(parent.removeprefix("cv:"))
                    if not link or link.artifacts.get(file) != h:
                        broken.append(run + " の依存先")
    a.result.update(checked_files=count, missing=missing, broken=broken)
    key = "integrity" if a.detail else "presence"
    if broken:
        a.mark(key, FAIL, "空・ハッシュ・参照不一致。broken を確認")
    elif missing or not count:
        a.mark(key, UNKNOWN, "未接続または証跡不足。missing と保存先を確認")
    else:
        a.mark(
            key,
            PASS,
            "ログ記載ファイルの SHA-256・入力参照"
            if a.detail
            else "ログ記載ファイルの存在と非空のみ",
        )


def inventory(a: Audit) -> None:
    d = a.directory
    if not d.is_dir():
        a.mark("directory", UNKNOWN, "現行ディレクトリなし")
        return
    if not a.state:
        a.mark("progress", UNKNOWN, "進捗表の現行リンクなし")
    for p in [
        d / "report.md",
        d / "README.md",
        d / "quality-gates.toml",
        *sorted(d.glob("*.json")),
    ]:
        if p.is_file():
            a.digest(p)
            if p.suffix == ".md" and not p.read_text("utf-8-sig").strip():
                a.mark(p.name, FAIL, "文書が空または空白のみ")
        elif p.suffix == ".md":
            a.mark(p.name, UNKNOWN, "文書なし")
    try:
        policy = load_gate_policy(RunStore(d))
    except ValueError as exc:
        raise InvalidEvidence("契約形式") from exc
    a.result.update(
        contract=policy.version if policy else 0,
        scope="各 run の evidence を個別に確認。旧 run に遡及しない",
        storage={
            k: dict(
                connected=(d / k).is_dir(), linked=(d / k).is_symlink() or (d / k).is_junction()
            )
            for k in ("data", "outputs")
        },
    )
    if policy and policy.version == 3:
        a.result["v3"] = dict(
            task=policy.task_family,
            holdout=policy.uses_holdout,
            external=policy.external_evaluation,
            reason=policy.external_evaluation_reason,
            invariants=policy.required_invariants,
        )
        if not policy.uses_holdout and policy.not_applicable.get("holdout"):
            a.mark("holdout", NA, policy.not_applicable["holdout"])
    logs(a)
    logs(a, True)
    artifacts(a)
    if not policy:
        a.mark("quality_gate", UNKNOWN, "契約未導入。旧方式の確認が必要", required=False)
