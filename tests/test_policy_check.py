"""Quality Gate ポリシー弱体化 CI 検査 (`kumite.policy_check`) のテスト。"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from kumite.policy_check import audit_git_policy_diff, main

V2_POLICY = "version = 2\n"

V3_POLICY = """\
version = 3

[v3]
uses_external_assets = true
uses_pretrained_model = true
uses_derived_cache = true
has_postprocessing = true
has_dual_execution_path = false
uses_holdout = true
external_evaluation = "kaggle_late"
required_invariants = ["mask_dtype", "label_leakage"]
"""


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")

    c_v2 = repo / "competitions" / "001-legacy" / "quality-gates.toml"
    c_v2.parent.mkdir(parents=True)
    c_v2.write_text(V2_POLICY, encoding="utf-8")

    c_v3 = repo / "competitions" / "002-v3demo" / "quality-gates.toml"
    c_v3.parent.mkdir(parents=True)
    c_v3.write_text(V3_POLICY, encoding="utf-8")

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    base_sha = _git(repo, "rev-parse", "HEAD")
    return repo, base_sha


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def test_normal_new_competition_and_v1_v2_changes_pass(tmp_path: Path) -> None:
    """正常対照: 新規コンペ追加・既存 v2 維持・v2->v3 昇格・v3 強化はいずれも PASS。"""
    repo, base_sha = _init_repo(tmp_path)

    # 1. 新規コンペ追加 (v3)
    new_comp = repo / "competitions" / "003-newcomp" / "quality-gates.toml"
    new_comp.parent.mkdir(parents=True)
    new_comp.write_text(V3_POLICY, encoding="utf-8")

    # 2. 既存 v2 コンペのコメント追記（バージョン不変）
    legacy = repo / "competitions" / "001-legacy" / "quality-gates.toml"
    legacy.write_text("# legacy comment\nversion = 2\n", encoding="utf-8")

    # 3. 既存 v3 コンペの強化（フラグ false->true、required_invariants 追加）
    v3_file = repo / "competitions" / "002-v3demo" / "quality-gates.toml"
    v3_file.write_text(
        V3_POLICY.replace(
            "has_dual_execution_path = false", "has_dual_execution_path = true"
        ).replace(
            '["mask_dtype", "label_leakage"]',
            '["mask_dtype", "label_leakage", "extra_check"]',
        ),
        encoding="utf-8",
    )

    head_sha = _commit(repo, "feat: add new comp and strengthen v3")
    report = audit_git_policy_diff(repo, base_sha, head_sha)
    assert report.ok
    assert len(report.items) == 3
    assert main(["--repo", str(repo), "--base", base_sha, "--head", head_sha]) == 0


@pytest.mark.parametrize(
    ("case_name", "new_content", "expected_substr"),
    [
        ("delete_v3_marker", None, "削除されました"),
        ("downgrade_v3_to_v2", "version = 2\n", "降格しています"),
        (
            "remove_required_invariant",
            V3_POLICY.replace('["mask_dtype", "label_leakage"]', '["mask_dtype"]'),
            "required_invariants",
        ),
        (
            "weaken_capability_flag",
            V3_POLICY.replace("uses_derived_cache = true", "uses_derived_cache = false"),
            "uses_derived_cache",
        ),
        (
            "add_not_applicable",
            V3_POLICY
            + '\n[v3.not_applicable]\nexecution_path_parity = "single offline path only"\n',
            "not_applicable",
        ),
        (
            "weaken_external_evaluation",
            V3_POLICY.replace(
                'external_evaluation = "kaggle_late"',
                'external_evaluation = "unavailable"\nexternal_evaluation_reason = "closed"',
            ),
            "external_evaluation",
        ),
    ],
)
def test_policy_weakening_fails_ci_even_when_reason_is_declared(
    tmp_path: Path,
    case_name: str,
    new_content: str | None,
    expected_substr: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """異常対照: 弱体化は理由申告の有無にかかわらず CI を失敗させ、不正な申告は理由として採用しない。"""
    del case_name
    repo, base_sha = _init_repo(tmp_path)
    target = repo / "competitions" / "002-v3demo" / "quality-gates.toml"
    if new_content is None:
        target.unlink()
    else:
        target.write_text(new_content, encoding="utf-8")
    head_sha = _commit(repo, "chore: modify quality gates")

    # 理由申告なしは失敗 (exit code 1)
    monkeypatch.delenv("PR_BODY", raising=False)
    report = audit_git_policy_diff(repo, base_sha, head_sha)
    assert not report.ok
    assert len(report.failures) == 1
    assert report.items[0].reason_declared is False
    assert expected_substr in " ".join(report.failures[0].findings)
    assert main(["--repo", str(repo), "--base", base_sha, "--head", head_sha]) == 1

    # 別パスへの申告や理由不足の申告は、理由申告としても採用しない
    wrong_ack = (
        "QUALITY_GATE_WEAKENING_ACK: competitions/001-legacy/quality-gates.toml | 理由を十分に記述する\n"
        "QUALITY_GATE_WEAKENING_ACK: competitions/002-v3demo/quality-gates.toml | 短い\n"
    )
    wrong_report = audit_git_policy_diff(repo, base_sha, head_sha, ack_texts=[wrong_ack])
    assert not wrong_report.ok
    assert wrong_report.items[0].reason_declared is False

    # 対象パスと十分な理由があっても、申告は記録されるだけで CI は失敗したまま
    valid_ack = (
        "QUALITY_GATE_WEAKENING_ACK: competitions/002-v3demo/quality-gates.toml | "
        "隔離ホールドアウトへ評価を切り替える理由を残す"
    )
    monkeypatch.setenv("PR_BODY", valid_ack)
    ack_report = audit_git_policy_diff(repo, base_sha, head_sha, ack_texts=[valid_ack])
    assert not ack_report.ok
    assert ack_report.items[0].reason_declared is True
    assert "隔離ホールドアウト" in ack_report.items[0].declared_reason
    assert main(["--repo", str(repo), "--base", base_sha, "--head", head_sha]) == 1


def test_malformed_policy_cannot_be_acknowledged(tmp_path: Path) -> None:
    """構文・スキーマ不正な quality-gates.toml は承認行があっても拒否される。"""
    repo, base_sha = _init_repo(tmp_path)
    target = repo / "competitions" / "002-v3demo" / "quality-gates.toml"
    target.write_text("version = 99\n", encoding="utf-8")
    head_sha = _commit(repo, "broken toml")

    ack = (
        "QUALITY_GATE_WEAKENING_ACK: competitions/002-v3demo/quality-gates.toml | "
        "構文不正を無理やり承認しようとするケース"
    )
    report = audit_git_policy_diff(repo, base_sha, head_sha, ack_texts=[ack])
    assert not report.ok
    assert report.items[0].reason_declared is False
    assert main(["--repo", str(repo), "--base", base_sha, "--head", head_sha]) == 1


def test_ci_bash_snippet_resolves_commits_and_keeps_weakening_red(tmp_path: Path) -> None:
    """ローカル bash で CI ステップと同じ展開を確認する。GitHub Actions 上の実行結果ではない。"""
    repo, base_sha = _init_repo(tmp_path)
    target = repo / "competitions" / "002-v3demo" / "quality-gates.toml"
    target.write_text(V2_POLICY, encoding="utf-8")
    head_sha = _commit(repo, "chore: downgrade v3 policy")
    script = f"""
set -euo pipefail
git cat-file -e "${{BASE_SHA}}^{{commit}}"
git cat-file -e "${{HEAD_SHA}}^{{commit}}"
{sys.executable} -m kumite.policy_check --repo "$REPO" --base "$BASE_SHA" --head "$HEAD_SHA"
"""
    env = {
        **os.environ,
        "BASE_SHA": base_sha,
        "HEAD_SHA": head_sha,
        "REPO": str(repo),
        "PR_BODY": (
            "QUALITY_GATE_WEAKENING_ACK: competitions/002-v3demo/quality-gates.toml | "
            "理由を申告しても検査は失敗したままである"
        ),
    }
    proc = subprocess.run(
        ["bash", "-lc", script],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "REASON_DECLARED" in proc.stderr
    assert "human_approval=not_inferred" in proc.stderr

    missing = subprocess.run(
        ["bash", "-lc", 'git cat-file -e "${BASE_SHA}^{commit}"'],
        cwd=repo,
        env={**env, "BASE_SHA": "0" * 40},
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing.returncode != 0
