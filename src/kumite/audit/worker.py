"""確認した3実装の読み取り専用入口だけを、独立した Python で実行する。"""

import hashlib
import os
import subprocess
import sys

from .inventory import ERROR, FAIL, PASS, UNKNOWN, Audit

# e7bf604 時点で検査したコンペ固有ソース群。変更時は再レビューが必要。
PINS = {
    "018-mercari-price-suggestion-challenge": "5bcf59432d71c6a7a763be751ef0ffb29c4cc4de144479e6d5ccb3c972c25400",
    "061-statoil-iceberg-classifier-challenge": "70cafb1d4c0a842826752de887b7d6819227f00ca5daf948b4b6356ca0c1f8df",
    "100-santa-2023": "4388a84fd2260617aac7ab55024bdcadbb9aedd4889ff0fefa8c4cb6131c7bb7",
}

# 例外本文はパスを含み得るので台帳に出さない。
PROGRAM = """
import sys
sys.path[:0]=sys.argv[1:3]
try:
    if sys.argv[3]=='18':
        import finalize
        from verification import submissions
        for key in ('baseline','final'):
            finalize.finalize('audit',key)
        submissions.verify(finalize.ROOT)
    elif sys.argv[3]=='61':
        import receipts
        receipts.verify()
    else:
        import finalize
        finalize.finalize('verify')
    print('AUDIT:rescore',flush=True)
    if sys.argv[4]=='analysis':
        import analysis
        analysis.analyze(False if sys.argv[3]=='100' else 'verify')
        print('AUDIT:analysis',flush=True)
except (FileNotFoundError,ImportError) as exc:
    print('missing',type(exc).__name__)
    sys.exit(20)
except (ValueError, AssertionError) as exc:
    print('inconsistent',type(exc).__name__)
    sys.exit(21)
"""


def verify(a: Audit) -> None:
    if a.level not in ("rescore", "analysis"):
        return
    if a.item.dir_name not in PINS or any(c["status"] in (FAIL, ERROR) for c in a.checks):
        a.mark("rescore", UNKNOWN, "未対応形式または前提違反。個別検証が必要")
        return
    if not any(c["item"] == "integrity" and c["status"] == PASS for c in a.checks):
        a.mark("rescore", UNKNOWN, "必要な保存物が揃っていない")
        return
    src = a.directory / "src"
    files = sorted(src.rglob("*.py"))
    text = "".join(
        p.relative_to(src).as_posix() + ":" + a.digest(p)
        for p in files
        if not p.name.startswith("test_")
    )
    if hashlib.sha256(text.encode()).hexdigest() != PINS[a.item.dir_name]:
        a.mark("rescore", UNKNOWN, "検査済みソース版と異なるため実行しない")
        return
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in (
            "PATH",
            "SYSTEMROOT",
            "WINDIR",
            "TEMP",
            "TMP",
            "HOME",
            "USERPROFILE",
            "LOCALAPPDATA",
            "APPDATA",
            "SYSTEMDRIVE",
        )
    }
    env.update(
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        POLARS_MAX_THREADS="4",
        CUDA_VISIBLE_DEVICES="-1",
    )
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-X",
                "utf8",
                "-c",
                PROGRAM,
                str(src),
                str(a.root / "src"),
                str(a.item.number),
                a.level,
            ],
            env=env,
            cwd=a.root,
            capture_output=True,
            timeout=1800,
        )
    except subprocess.TimeoutExpired as exc:
        verdict(a, None, exc.stdout or b"")
        return
    verdict(a, proc.returncode, proc.stdout)


def verdict(a: Audit, code: int | None, output: bytes) -> None:
    markers = [line for line in output.splitlines() if line.startswith(b"AUDIT:")]
    levels = ["rescore", "analysis"] if a.level == "analysis" else ["rescore"]
    expected = [f"AUDIT:{key}".encode() for key in levels]
    for i, key in enumerate(levels):
        partial = i == 0 and len(levels) == 2 and markers[:1] == expected[:1]
        if partial or (code == 0 and markers == expected):
            a.mark(
                key, PASS, "保存予測から再採点・export 検証" if i == 0 else "主分析の再計算が一致"
            )
            continue
        if code is None:
            a.mark(key, ERROR, "検証プロセスがタイムアウト")
        else:
            status, reason = {
                0: (ERROR, "完了マーカー不足・不正"),
                20: (UNKNOWN, "必要な保存物または依存が不足"),
                21: (FAIL, "既存検証で不一致"),
            }.get(code, (ERROR, "検証プロセス異常"))
            a.mark(key, status, reason + f"。終了コード {code}")
        return
