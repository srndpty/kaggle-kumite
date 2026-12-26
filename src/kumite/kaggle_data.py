"""kaggle CLI によるデータ取得と提出。"""

import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any, cast

from kumite.catalog import Competition
from kumite.submission_status import SubmissionVerdict, format_verdicts, judge_submissions


def download_data(competition: Competition, competitions_dir: Path) -> Path:
    """データを `data/` に取得して展開する（`extract_archives`）。"""
    competition_dir = competitions_dir / competition.dir_name
    if not competition_dir.is_dir():
        raise FileNotFoundError(
            f"{competition_dir} がありません。先に `dev new {competition.number}` を実行してください"
        )
    data_dir = competition_dir / "data"
    data_dir.mkdir(exist_ok=True)

    subprocess.run(
        ["kaggle", "competitions", "download", "-c", competition.slug, "-p", str(data_dir)],
        check=True,
    )
    extract_archives(data_dir)
    return data_dir


def extract_archives(data_dir: Path) -> None:
    """data_dir 直下の zip を展開して削除する。展開して出てきた zip（ファイルごとの zip）も展開する。"""
    while archives := sorted(data_dir.glob("*.zip")):
        for archive in archives:
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(data_dir)
            archive.unlink()


def submit(competition: Competition, file: Path, message: str) -> None:
    subprocess.run(
        [
            "kaggle",
            "competitions",
            "submit",
            "-c",
            competition.slug,
            "-f",
            str(file),
            "-m",
            message,
        ],
        check=True,
    )


def fetch_submission_rows(competition: Competition) -> list[dict[str, Any]]:
    """提出一覧を JSON で取得する。表形式と違い、提出番号と空のスコアをそのまま読める。"""
    completed = subprocess.run(
        [
            "kaggle",
            "competitions",
            "submissions",
            "-c",
            competition.slug,
            "--format",
            "json",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    parsed: Any = json.loads(completed.stdout)
    if not isinstance(parsed, list) or not all(
        isinstance(row, dict) for row in cast(list[Any], parsed)
    ):
        raise ValueError(f"提出一覧が JSON の配列で返りませんでした: {completed.stdout[:200]!r}")
    return cast(list[dict[str, Any]], parsed)


def fetch_submissions(competition: Competition) -> list[SubmissionVerdict]:
    """提出一覧を取得し、採点が成立したかを判定して返す。"""
    return judge_submissions(fetch_submission_rows(competition))


def show_submissions(competition: Competition) -> None:
    print(format_verdicts(fetch_submissions(competition)))
