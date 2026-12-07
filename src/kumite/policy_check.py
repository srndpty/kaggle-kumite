"""Quality Gate ポリシー変更（弱体化・降格・削除）を Git 差分から自動監査する CLI とライブラリ。

CI の pull_request ワークフローから `python -m kumite.policy_check --base <SHA> --head <SHA>` として
実行し、`competitions/*/quality-gates.toml` および `templates/competition/quality-gates.toml` の
降格・必須不変条件の削除・特性フラグの弱体化・適用除外の追加・既存マーカー削除を検出する。

次の 3 つは別物であり、混同しない。

1. 弱体化の検出。findings がある変更は、理由の有無にかかわらず CI を失敗させる。
2. 理由の申告。`QUALITY_GATE_WEAKENING_ACK: <相対パス> | <10文字以上の理由>` は変更理由の記録にすぎない。
3. 人間の承認。ACK 文字列の存在は承認ではない。この検査は承認状態を判定しない。

不正な TOML など、理由申告の対象にできない違反も CI を失敗させる。
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from kumite.contracts import GatePolicy, audit_policy_transition, parse_gate_policy_bytes

POLICY_PATH_RE = re.compile(
    r"^(?:competitions/\d{3}-[A-Za-z0-9_-]+|templates/competition)/quality-gates\.toml$"
)
ACK_LINE_RE = re.compile(r"^\s*QUALITY_GATE_WEAKENING_ACK:\s*([^|\r\n]+?)\s*\|\s*(.+?)\s*$")
MIN_ACK_REASON_LEN = 10


@dataclass(frozen=True)
class PolicyAuditItem:
    """1 つの `quality-gates.toml` 変更に対する監査結果。"""

    path: str
    status: str
    findings: tuple[str, ...]
    reason_declared: bool = False
    declared_reason: str = ""


@dataclass(frozen=True)
class PolicyAuditReport:
    """Git 差分全体に対する Quality Gate ポリシー監査レポート。"""

    base_ref: str
    head_ref: str
    items: tuple[PolicyAuditItem, ...]

    @property
    def failures(self) -> tuple[PolicyAuditItem, ...]:
        return tuple(item for item in self.items if item.findings)

    @property
    def ok(self) -> bool:
        """弱体化・不正ポリシーが 1 件も無いときだけ真。理由申告では真にならない。"""
        return not self.failures


def _run_git(repo_root: Path, args: Sequence[str], *, check: bool = True) -> bytes:
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if check and proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} が失敗しました (rc={proc.returncode}): {stderr}")
    return proc.stdout


def parse_weakening_acks(texts: Sequence[str]) -> dict[str, str]:
    """PR 本文やコミットメッセージからパス単位の理由申告を抽出する。承認ではない。"""
    acks: dict[str, str] = {}
    for text in texts:
        for line in text.splitlines():
            m = ACK_LINE_RE.match(line)
            if m is None:
                continue
            target_path = m.group(1).strip().replace("\\", "/")
            reason = m.group(2).strip()
            if len(re.sub(r"\s+", "", reason)) < MIN_ACK_REASON_LEN:
                continue
            acks[target_path] = reason
    return acks


def audit_git_policy_diff(
    repo_root: Path,
    base_ref: str,
    head_ref: str,
    *,
    ack_texts: Sequence[str] = (),
) -> PolicyAuditReport:
    """`base_ref...head_ref` 間の `quality-gates.toml` 変更をすべて監査する。"""
    merge_base = _run_git(repo_root, ["merge-base", base_ref, head_ref]).decode("utf-8").strip()
    diff_out = _run_git(
        repo_root,
        ["diff", "--name-status", "--no-renames", f"{merge_base}..{head_ref}"],
    ).decode("utf-8")

    commit_messages = _run_git(
        repo_root, ["log", "--format=%B", f"{merge_base}..{head_ref}"]
    ).decode("utf-8", errors="replace")
    acks = parse_weakening_acks([*ack_texts, commit_messages])

    items: list[PolicyAuditItem] = []
    for raw_line in diff_out.splitlines():
        if not raw_line.strip():
            continue
        parts = raw_line.split("\t", 1)
        if len(parts) != 2:
            continue
        status, rel_path = parts[0].strip(), parts[1].strip()
        if POLICY_PATH_RE.fullmatch(rel_path) is None:
            continue

        findings: list[str] = []
        ackable = True

        if status == "A":
            curr_bytes = _run_git(repo_root, ["show", f"{head_ref}:{rel_path}"])
            try:
                parse_gate_policy_bytes(curr_bytes)
            except ValueError as exc:
                findings.append(f"新規 quality-gates.toml が不正です: {exc}")
                ackable = False
        elif status == "D":
            prev_bytes = _run_git(repo_root, ["show", f"{merge_base}:{rel_path}"])
            try:
                prev_policy: GatePolicy = parse_gate_policy_bytes(prev_bytes)
            except ValueError as exc:
                findings.append(f"削除前の quality-gates.toml の解析に失敗しました: {exc}")
                ackable = False
            else:
                if prev_policy.version >= 2:
                    findings.append(
                        f"既存の quality-gates.toml (v{prev_policy.version}) が削除されました"
                    )
        elif status in {"M", "T"}:
            prev_bytes = _run_git(repo_root, ["show", f"{merge_base}:{rel_path}"])
            curr_bytes = _run_git(repo_root, ["show", f"{head_ref}:{rel_path}"])
            prev_opt: GatePolicy | None = None
            curr_opt: GatePolicy | None = None
            try:
                prev_opt = parse_gate_policy_bytes(prev_bytes)
            except ValueError as exc:
                findings.append(f"変更前の quality-gates.toml の解析に失敗しました: {exc}")
                ackable = False
            try:
                curr_opt = parse_gate_policy_bytes(curr_bytes)
            except ValueError as exc:
                findings.append(f"変更後の quality-gates.toml が不正です: {exc}")
                ackable = False
            if ackable and prev_opt is not None and curr_opt is not None:
                findings.extend(audit_policy_transition(prev_opt, curr_opt))
        else:
            findings.append(f"未対応の git 変更種別です: {status}")
            ackable = False

        declared_reason = acks.get(rel_path, "") if ackable else ""
        items.append(
            PolicyAuditItem(
                path=rel_path,
                status=status,
                findings=tuple(findings),
                reason_declared=bool(findings) and ackable and bool(declared_reason),
                declared_reason=declared_reason,
            )
        )

    return PolicyAuditReport(base_ref=base_ref, head_ref=head_ref, items=tuple(items))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Git 差分内の quality-gates.toml 弱体化・降格・削除を検出する。"
    )
    parser.add_argument("--base", required=True, help="比較元の git ref または commit SHA")
    parser.add_argument("--head", required=True, help="比較先の git ref または commit SHA")
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path.cwd(),
        help="対象 Git リポジトリのルート（既定: カレントディレクトリ）",
    )
    args = parser.parse_args(argv)

    pr_body = os.environ.get("PR_BODY", "")
    report = audit_git_policy_diff(
        args.repo,
        args.base,
        args.head,
        ack_texts=[pr_body] if pr_body else (),
    )

    if not report.items:
        print("Quality Gate ポリシー検査: quality-gates.toml の変更はありません。")
        return 0

    for item in report.items:
        if not item.findings:
            print(f"[PASS] {item.path} ({item.status})")
        elif item.reason_declared:
            print(
                f"[REASON_DECLARED] {item.path} ({item.status}): "
                f"{'; '.join(item.findings)} | declared_reason={item.declared_reason} "
                "| human_approval=not_inferred",
                file=sys.stderr,
            )
        else:
            print(
                f"[FAIL] {item.path} ({item.status}): {'; '.join(item.findings)}",
                file=sys.stderr,
            )

    if not report.ok:
        print(
            "\nQuality Gate ポリシーの弱体化・降格・削除、または不正なポリシーを検出しました。"
            "QUALITY_GATE_WEAKENING_ACK は理由の申告であり、この検査を成功させません。\n"
            "  QUALITY_GATE_WEAKENING_ACK: <相対パス> | <10文字以上の理由>\n"
            "人間の承認はこのコマンドでは判定しません。理由を残したうえで、"
            "失敗した検査を見た人間がマージするかどうかを別に決めてください。",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
