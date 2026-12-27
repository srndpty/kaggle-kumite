"""認証済み Kaggle CLI と同じ Python で該当する提出だけを読み取る。"""

import json
from datetime import UTC
from importlib import import_module

SLUG = "statoil-iceberg-classifier-challenge"

if __name__ == "__main__":
    api = import_module("kaggle").api
    rows = []
    for r in api.competition_submissions(SLUG):
        if str(r.description).startswith("Kumite 061 ") and r.description.split()[2] in (
            "baseline",
            "final",
        ):
            rows.append(
                dict(
                    ref=r.ref,
                    fileName=r.file_name,
                    totalBytes=r.total_bytes,
                    date=r.date.replace(tzinfo=UTC).isoformat(),
                    description=r.description,
                    status=r.status.name,
                    publicScore=r.public_score,
                    privateScore=r.private_score,
                )
            )
    if not rows:
        raise ValueError("対象提出なし")
    print(json.dumps(rows, indent=2, allow_nan=False))
