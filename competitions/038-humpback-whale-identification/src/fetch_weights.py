"""計画が指す ImageNet 重みを、revision を固定して取得し `data/weights/` に置く。"""

import shutil
from pathlib import Path

from data import COMPETITION_DIR
from experiment import load_plan
from huggingface_hub import hf_hub_download
from models import weights_path

from kumite.provenance import file_sha256


def main() -> None:
    common = load_plan(COMPETITION_DIR).common
    source = Path(
        hf_hub_download(common.weights_repo, "model.safetensors", revision=common.weights_revision)
    )
    if file_sha256(source) != common.weights_sha256:
        raise ValueError("取得した重みのハッシュが計画と一致しません")
    target = weights_path(COMPETITION_DIR, common)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    print(f"WROTE {target}")


if __name__ == "__main__":
    main()
