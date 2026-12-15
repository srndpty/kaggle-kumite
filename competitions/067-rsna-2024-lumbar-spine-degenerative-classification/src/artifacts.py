"""#067 の成果物契約（OOF 配列とモデルの重み束）。"""

from collections.abc import Mapping
from pathlib import Path

import torch
from labels import LOCATIONS, SEVERITIES

from kumite.contracts import ArraySchema, ArtifactContract, ValidatorContract
from kumite.provenance import file_sha256
from kumite.quality_gates import SourceSpec

ROOT = Path(__file__).resolve().parents[1]
OOF = "oof.npy"
RAW = "raw.npy"
MODELS = "models.pt"


def validate_models(path: Path, settings: Mapping[str, object]) -> Mapping[str, str]:
    """重み束が {"f{fold}/{名前}": state_dict} で、期待する名前の集合と一致することを確かめる。"""
    states = torch.load(path, map_location="cpu", weights_only=True)
    names = settings["names"]
    if not isinstance(states, dict) or not isinstance(names, list) or set(states) != set(names):
        raise ValueError(f"重み束の構成が期待と異なります: {path}")
    for name, state in states.items():
        if (
            not isinstance(state, dict)
            or not state
            or not all(isinstance(v, torch.Tensor) for v in state.values())
        ):
            raise ValueError(f"重み束の {name} が state_dict ではありません")
    return {path.name: file_sha256(path)}


def contract(n_studies: int, model_names: list[str]) -> ArtifactContract:
    shape = (n_studies, len(LOCATIONS), len(SEVERITIES))
    validator = ValidatorContract(
        validator_id="lumbar_models_v1",
        validate=validate_models,
        source=SourceSpec(
            ROOT,
            ("src/artifacts.py", "src/labels.py"),
            {"kind": "lumbar_models_v1"},
            import_roots=("src",),
        ),
        settings={"names": sorted(model_names)},
    )
    probability = ArraySchema(
        shape=shape, dtype="float64", finite="all", min_value=0.0, max_value=1.0
    )
    return ArtifactContract(
        rules={
            OOF: probability,
            RAW: probability,
            MODELS: validator,
        },
        roles={MODELS: "model"},
    )
