"""学習 DICOM を種別ごとの正規化済み uint8 配列にまとめる派生キャッシュ。

出力（種別 k ∈ sag_t2, sag_t1, axial）:
- `{k}.npy`: (総スライス数, SIZE, SIZE) uint8。シリーズを (study, series_id) 昇順に連結
- `{k}_geometry.npy`: (総スライス数, 14) float64。`dicom_io.GEOMETRY_COLUMNS` の列
- `index.json`: シリーズごとの {kind, study, series, offset, count}
"""

import json
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
import torch
from dicom_io import GEOMETRY_COLUMNS, KINDS, SIZE, read_series
from inputs import ROOT, Inputs, fingerprint

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    DerivedAssetContract,
    DerivedAssetStore,
    JsonSchema,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import SourceSpec

CACHE_DIR = ROOT / "outputs" / "derived_cache" / "dicom384"
SHORT = {"Sagittal T2/STIR": "sag_t2", "Sagittal T1": "sag_t1", "Axial T2": "axial"}


@dataclass(frozen=True)
class Volumes:
    """種別ごとの memmap と、(study, series) → (種別, offset, count)。"""

    pixels: dict[str, np.ndarray]
    geometry: dict[str, np.ndarray]
    index: dict[tuple[int, int], tuple[str, int, int]]
    receipt: dict[str, object]

    def series(self, study: int, series: int) -> tuple[np.ndarray, np.ndarray]:
        kind, offset, count = self.index[(study, series)]
        return self.pixels[kind][offset : offset + count], self.geometry[kind][
            offset : offset + count
        ]


def series_keys(inputs: Inputs, kind: str) -> list[tuple[int, int]]:
    return sorted(
        (study, sid) for study, kinds in inputs.series.items() for sid in kinds.get(kind, [])
    )


def contract(inputs: Inputs) -> DerivedAssetContract:
    totals = {
        SHORT[k]: sum(len(inputs.instances[key]) for key in series_keys(inputs, k)) for k in KINDS
    }
    rules: dict[str, ArraySchema | JsonSchema] = {"index.json": JsonSchema(root_type="array")}
    for short, total in totals.items():
        rules[f"{short}.npy"] = ArraySchema(shape=(total, SIZE, SIZE), dtype="uint8")
        rules[f"{short}_geometry.npy"] = ArraySchema(
            shape=(total, GEOMETRY_COLUMNS), dtype="float64"
        )
    generator = SourceSpec(
        ROOT,
        ("src/cache.py", "src/dicom_io.py", "src/inputs.py", "src/folds.py", "src/labels.py"),
        {"size": SIZE, "kinds": list(KINDS), "totals": totals},
        import_roots=("src",),
    )
    return DerivedAssetContract(
        name="dicom384",
        schema_version=1,
        input_hashes={
            "train_images": fingerprint(inputs.image_hashes),
            "train_series_descriptions.csv": file_sha256(
                ROOT / "data" / "train_series_descriptions.csv"
            ),
        },
        upstream_assets=(),
        generator=generator,
        runtime={
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "pydicom": pydicom.__version__,
        },
        output_contract=ArtifactContract(rules=rules, allow_extra=False),
    )


def _read(job: tuple[str, str]) -> tuple[np.ndarray, np.ndarray]:
    torch.set_num_threads(1)
    directory, kind = job
    series = read_series(Path(directory), kind)
    return series.pixels, series.geometry


def build(inputs: Inputs, stage: Path, workers: int = 16) -> None:
    images = ROOT / "data" / "train_images"
    index: list[dict[str, object]] = []
    for kind in KINDS:
        keys = series_keys(inputs, kind)
        total = sum(len(inputs.instances[key]) for key in keys)
        short = SHORT[kind]
        pixels = np.lib.format.open_memmap(
            stage / f"{short}.npy", mode="w+", dtype=np.uint8, shape=(total, SIZE, SIZE)
        )
        geometry = np.empty((total, GEOMETRY_COLUMNS))
        offset = 0
        jobs = [(str(images / str(s) / str(i)), kind) for s, i in keys]
        with ProcessPoolExecutor(workers) as pool:
            for (study, sid), (pix, geo) in zip(
                keys, pool.map(_read, jobs, chunksize=4), strict=True
            ):
                count = len(pix)
                if count != len(inputs.instances[(study, sid)]):
                    raise ValueError(f"スライス数がヘッダー監査と一致しません: {(study, sid)}")
                pixels[offset : offset + count] = pix
                geometry[offset : offset + count] = geo
                index.append(
                    {"kind": short, "study": study, "series": sid, "offset": offset, "count": count}
                )
                offset += count
                print(f"{short} {offset}/{total}", end="\r", flush=True)
        pixels.flush()
        del pixels
        np.save(stage / f"{short}_geometry.npy", geometry)
        print()
    (stage / "index.json").write_text(json.dumps(index), encoding="utf-8")


def load(inputs: Inputs, recorder: CheckRecorder | None = None) -> Volumes:
    files, receipt = DerivedAssetStore(lock_timeout_sec=0.0).get_or_compute(
        CACHE_DIR,
        contract(inputs),
        upstream_roots={},
        compute=lambda stage: build(inputs, stage),
        recorder=recorder,
    )
    index = {
        (int(e["study"]), int(e["series"])): (str(e["kind"]), int(e["offset"]), int(e["count"]))
        for e in json.loads((files / "index.json").read_text(encoding="utf-8"))
    }
    expected = {key for kind in KINDS for key in series_keys(inputs, kind)}
    if set(index) != expected:
        raise ValueError("キャッシュの索引がシリーズ一覧と一致しません")
    pixels = {SHORT[k]: np.load(files / f"{SHORT[k]}.npy", mmap_mode="r") for k in KINDS}
    geometry = {SHORT[k]: np.load(files / f"{SHORT[k]}_geometry.npy") for k in KINDS}
    return Volumes(pixels, geometry, index, receipt)


if __name__ == "__main__":
    from inputs import audit_input

    print(load(audit_input()).receipt)
