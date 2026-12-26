"""少数系列だけ処理して、DICOM の読み込み経路と所要時間を実測する Notebook を出す。

460GB・1,500,872 ファイルを一気に処理する前に、次を**実測**で確かめる。

1. 素の pydicom で画素が読めるか（圧縮 transfer syntax なら追加 wheel が要る）
2. 1 系列あたりの所要時間（→ 4,711 系列の総時間と、9 時間制限内の分割数）
3. 縮小後のサイズ（→ Kaggle Dataset の出力上限に収まるか）
4. スライス数・Z 座標・ファイル番号の関係（→ 並び順の仮定が成り立つか）

推測で分割数を決めると、途中で時間切れになって作り直しになる。先に測る。

実行（リポジトリの根で）:
`uv run python competitions/066-rsna-2023-abdominal-trauma-detection/src/ct_probe.py`
`kaggle kernels push -p competitions/066-rsna-2023-abdominal-trauma-detection/notebooks/ct-probe`
"""

from pathlib import Path

from kumite.kaggle_notebook import NotebookSpec, validate_notebook, write_notebook

KERNEL_SLUG = "kumite-rsna-abdomen-066-ct-probe"
TITLE = "Kumite RSNA Abdomen 066 CT Probe"
COMPETITION_SLUG = "rsna-2023-abdominal-trauma-detection"
NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks" / "ct-probe"

# 調べる系列の本数。CPU の 1 セッションで終わる範囲にする。
PROBE_SERIES = 6

SOURCE = f'''"""少数系列で DICOM の読み込みと所要時間を測る（#066 P3 の見積もり用）。"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from PIL import Image

START = time.time()


def mark(label):
    print(f"{{time.time() - START:6.1f}}s  {{label}}", flush=True)


slug = "{COMPETITION_SLUG}"
candidates = [Path("/kaggle/input/competitions") / slug, Path("/kaggle/input") / slug]
root = next((p for p in candidates if (p / "train_series_meta.csv").is_file()), None)
if root is None:
    listing = sorted(p.name for p in Path("/kaggle/input").iterdir())
    raise FileNotFoundError(f"Competition input not found. /kaggle/input has: {{listing}}")
mark(f"input root {{root}}")

meta = pd.read_csv(root / "train_series_meta.csv")
mark(f"series meta: {{len(meta)}} rows, {{meta['patient_id'].nunique()}} patients")

# 先頭から数系列。患者ごとの系列数が 1 と 2 の両方を含むように選ぶ。
counts = meta.groupby("patient_id").size()
single = counts[counts == 1].index[:2].tolist()
double = counts[counts == 2].index[:2].tolist()
chosen = meta[meta["patient_id"].isin(single + double)].head({PROBE_SERIES})
mark(f"chosen {{len(chosen)}} series from {{len(single + double)}} patients")

ABDOMEN_CENTER, ABDOMEN_WIDTH = 50.0, 400.0
report = []

for row in chosen.itertuples(index=False):
    pid, sid = int(row.patient_id), int(row.series_id)
    series_dir = root / "train_images" / str(pid) / str(sid)
    t_series = time.time()

    paths = list(series_dir.glob("*.dcm"))
    t_list = time.time() - t_series

    # ヘッダだけ全件読んで Z 座標と並び順を見る。
    t0 = time.time()
    headers = []
    for path in paths:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True)
        ipp = getattr(ds, "ImagePositionPatient", None)
        z = float(ipp[2]) if ipp is not None and len(ipp) >= 3 else None
        headers.append((int(path.stem), z, str(ds.file_meta.TransferSyntaxUID)))
    t_headers = time.time() - t0

    missing_z = sum(1 for _, z, _ in headers if z is None)
    headers_ok = [h for h in headers if h[1] is not None]
    headers_ok.sort(key=lambda h: (-h[1], h[0]))
    file_numbers = [h[0] for h in headers_ok]
    zs = [h[1] for h in headers_ok]
    if all(file_numbers[i] < file_numbers[i + 1] for i in range(len(file_numbers) - 1)):
        relation = "forward"
    elif all(file_numbers[i] > file_numbers[i + 1] for i in range(len(file_numbers) - 1)):
        relation = "reversed"
    else:
        relation = "non_monotone"

    # 48 枚だけ画素を読んで縮小する（本番と同じ枚数）。
    indices = [int(x) for x in np.rint(np.linspace(0, len(headers_ok) - 1, 48)).astype(int)]
    t0 = time.time()
    total_jpeg_bytes = 0
    shapes = set()
    for index in indices:
        number = headers_ok[index][0]
        ds = pydicom.dcmread(str(series_dir / f"{{number}}.dcm"))
        pixels = ds.pixel_array
        shapes.add(pixels.shape)
        hu = pixels.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1.0)) + float(
            getattr(ds, "RescaleIntercept", 0.0)
        )
        lo, hi = ABDOMEN_CENTER - ABDOMEN_WIDTH / 2, ABDOMEN_CENTER + ABDOMEN_WIDTH / 2
        norm = np.clip((hu - lo) / (hi - lo), 0.0, 1.0)
        if str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper() == "MONOCHROME1":
            norm = 1.0 - norm
        gray = np.clip(np.rint(norm * 255.0), 0, 255).astype(np.uint8)
        image = Image.fromarray(gray, mode="L").resize((256, 256), Image.Resampling.LANCZOS)
        import io

        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90, subsampling=2, optimize=False)
        total_jpeg_bytes += len(buffer.getvalue())
    t_pixels = time.time() - t0

    entry = {{
        "patient_id": pid,
        "series_id": sid,
        "n_slices": len(paths),
        "missing_z": missing_z,
        "transfer_syntax": sorted({{h[2] for h in headers}}),
        "pixel_shapes": sorted(str(s) for s in shapes),
        "z_span": (zs[0] - zs[-1]) if zs else None,
        "duplicate_z": sum(1 for i in range(len(zs) - 1) if zs[i] == zs[i + 1]),
        "file_order_relation": relation,
        "jpeg_bytes_48": total_jpeg_bytes,
        "sec_list": round(t_list, 2),
        "sec_headers": round(t_headers, 2),
        "sec_pixels_48": round(t_pixels, 2),
        "sec_total": round(time.time() - t_series, 2),
    }}
    report.append(entry)
    mark(f"series {{sid}}: {{entry['n_slices']}} slices, {{entry['sec_total']}}s, "
         f"{{entry['jpeg_bytes_48'] / 1024:.0f}} KiB")

# 全体の見積もり。
per_series = sum(e["sec_total"] for e in report) / len(report)
per_series_bytes = sum(e["jpeg_bytes_48"] for e in report) / len(report)
summary = {{
    "probed_series": len(report),
    "mean_sec_per_series": round(per_series, 2),
    "mean_jpeg_bytes_per_series": int(per_series_bytes),
    "estimate_4711_series_hours": round(per_series * 4711 / 3600, 2),
    "estimate_4711_series_gib": round(per_series_bytes * 4711 / 1024**3, 2),
    "note": "1 セッション 9 時間・Dataset 20GB の制限と突き合わせること",
}}
mark("summary " + json.dumps(summary))

Path("/kaggle/working/ct_probe.json").write_text(
    json.dumps({{"summary": summary, "series": report}}, indent=2), encoding="utf-8"
)
mark("done")
'''


def main() -> None:
    owner = "shion5"
    spec = NotebookSpec(
        kernel_id=f"{owner}/{KERNEL_SLUG}",
        title=TITLE,
        competition_sources=(COMPETITION_SLUG,),
        enable_gpu=False,
        enable_internet=False,
    )
    write_notebook(NOTEBOOK_DIR, SOURCE, spec)
    validate_notebook(NOTEBOOK_DIR, SOURCE, spec)
    print(f"written: {NOTEBOOK_DIR}")


if __name__ == "__main__":
    main()
