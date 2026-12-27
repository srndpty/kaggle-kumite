"""Kaggle CLI と同じ環境の SDK で提出一覧と指定版を読み取る。"""

import argparse
import hashlib
import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

SLUG = "ranzcr-clip-catheter-line-classification"
KERNEL = "shion5/kumite-ranzcr-063-final"
VERSION = 1
REF = 60517414


def code_hash(nb: dict[str, Any]) -> str:
    (cells,) = nb["cells"]
    if cells["cell_type"] != "code":
        raise ValueError("単一コードセルが必要")
    return hashlib.sha256("".join(cells["source"]).encode()).hexdigest()


def fetch() -> dict[str, Any]:
    api = import_module("kaggle").api
    (row,) = [r for r in api.competition_submissions(SLUG) if r.ref == REF]
    request = import_module("kagglesdk.kernels.types.kernels_api_service").ApiGetKernelRequest()
    request.user_name, request.kernel_slug = KERNEL.split("/")
    request.version_label = f"v{VERSION}"
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.get_kernel(request)
    m = response.metadata
    with TemporaryDirectory() as tmp:
        api.kernels_output(
            f"{KERNEL}/{VERSION}", tmp, file_pattern=r"^submission\.csv$", quiet=True
        )
        digest = hashlib.sha256((Path(tmp) / "submission.csv").read_bytes()).hexdigest()
    return {
        "competition": SLUG,
        "submission": dict(
            ref=row.ref,
            date_utc=row.date.isoformat(),
            status=row.status.name,
            public=row.public_score,
            private=row.private_score,
            file=row.file_name,
            description=row.description,
            total_bytes=row.total_bytes,
            url=row.url,
        ),
        "kernel": dict(
            id=m.id,
            ref=m.ref,
            enable_gpu=m.enable_gpu,
            requested=VERSION,
            current_version=m.current_version_number,
            source_sha256=code_hash(json.loads(response.blob.source)),
            output_sha256=digest,
        ),
    }


ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "official-final-v1.json"
PUBLIC = ROOT / "public-final-v1.json"
SELECTION = ROOT / "selection.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(observed: dict[str, Any]) -> None:
    public = json.loads(PUBLIC.read_text(encoding="utf-8"))
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    if (
        observed["export"] != "final"
        or public["export"] != "final"
        or public["version"] != VERSION
        or observed["public_sha256"] != sha(PUBLIC)
        or observed["selection_sha256"] != sha(SELECTION)
        or public["selection_sha256"] != sha(SELECTION)
        or selection["winner"] != "E01"
        or observed["competition"] != SLUG
    ):
        raise ValueError("選定または公開出力の対応が不正")
    (winner,) = [
        r
        for r in map(
            json.loads, (ROOT / "experiments.jsonl").read_text(encoding="utf-8").splitlines()
        )
        if r["run_id"] == selection["winner"]
    ]
    if winner["artifacts"]["cv_evidence.json"] != selection["evidence"]["E01"] or any(
        winner["artifacts"][f"fold{k}.pt"] != public["local"][f"fold{k}.pt"] for k in range(3)
    ):
        raise ValueError("選定モデル不一致")
    if observed["submission"] != dict(
        ref=REF,
        date_utc="2026-12-26T21:13:42.360000",
        status="COMPLETE",
        public="0.93762",
        private="0.94553",
        file="submission.csv",
        description="E01 final sealed folds mean probability FP32",
        total_bytes=2911354,
        url=f"/code/{KERNEL}?scriptVersionId=388578313",
    ):
        raise ValueError("公式提出が不一致")
    kernel = observed["kernel"]
    if (
        kernel["ref"] != KERNEL
        or kernel["id"] != 155256859
        or kernel["requested"] != VERSION
        or kernel["current_version"] != VERSION
        or kernel["enable_gpu"] is not True
        or kernel["source_sha256"] != observed["local_source_sha256"]
        or kernel["output_sha256"] != public["remote_csv_sha256"]
    ):
        raise ValueError("GPU Notebook v1 が不一致")


def collect() -> dict[str, Any]:
    nb = ROOT / "outputs/exports/outputs/runs/final/submit.ipynb"
    if sha(nb) != json.loads(PUBLIC.read_text())["local"]["submit.ipynb"]:
        raise ValueError("封印された Notebook と不一致")
    return dict(
        fetch(),
        export="final",
        public_sha256=sha(PUBLIC),
        selection_sha256=sha(SELECTION),
        local_source_sha256=code_hash(json.loads(nb.read_text(encoding="utf-8"))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("capture", "live", "verify"))
    action = parser.parse_args().action
    record = collect() if action != "verify" else json.loads(RECORD.read_text())
    verify(record)
    if action == "capture":
        with RECORD.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
    elif action == "live" and json.loads(RECORD.read_text()) != record:
        raise ValueError("取得結果が保存記録と不一致")
    print(REF, action, "OK")
