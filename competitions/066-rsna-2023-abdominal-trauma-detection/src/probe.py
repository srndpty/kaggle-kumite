"""入力のマウントにどれだけ時間がかかるかを測る CPU Notebook を生成する。

P0 のダミー提出が 1 時間以上終わらない原因を切り分けるために作った。
入力の走査方法（rglob か固定パスか）とは別に、`competition_sources` のマウント自体が
遅い可能性があるため、段階ごとに経過時間を出す。

- `/kaggle/input` 直下の列挙（ここが遅ければマウントの初期化が原因）
- コンペディレクトリ直下の列挙
- `sample_submission.csv` の stat と読み込み
- `train_series_meta.csv` の読み込み（小さい CSV をもう 1 つ）

提出はしない。計測だけなので `submission.csv` も書かない。
"""

import argparse
from pathlib import Path

from kumite.kaggle_notebook import write_cpu_notebook

SLUG = "rsna-2023-abdominal-trauma-detection"
KERNEL_SLUG = "kumite-rsna-abdomen-066-mount-probe"
TITLE = "Kumite RSNA Abdomen 066 Mount Probe"

SOURCE = """import time
from pathlib import Path

import pandas as pd

start = time.time()


def mark(label):
    print(f'{time.time() - start:8.1f}s  {label}', flush=True)


mark('start')

top = sorted(path.name for path in Path('/kaggle/input').iterdir())
mark(f'listed /kaggle/input: {top}')

slug = 'rsna-2023-abdominal-trauma-detection'
candidates = [Path('/kaggle/input') / slug, Path('/kaggle/input/competitions') / slug]
root = next((path for path in candidates if path.is_dir()), None)
mark(f'resolved competition root: {root}')
if root is None:
    raise FileNotFoundError(f'not found under {[str(p) for p in candidates]}')

entries = sorted(path.name for path in root.iterdir())
mark(f'listed competition root: {len(entries)} entries')
print(entries, flush=True)

sample_path = root / 'sample_submission.csv'
mark(f'stat sample_submission.csv: exists={sample_path.is_file()}')

sample = pd.read_csv(sample_path)
mark(f'read sample_submission.csv: {len(sample)} rows, {len(sample.columns)} columns')
print(list(sample.columns), flush=True)

meta = pd.read_csv(root / 'test_series_meta.csv')
mark(f'read test_series_meta.csv: {len(meta)} rows')
print(meta.to_string(), flush=True)

# 画像ディレクトリ直下の列挙だけ（再帰はしない）。ここが遅ければ、
# 前処理 Notebook でも患者ディレクトリの走査に時間を見込む必要がある。
test_images = root / 'test_images'
if test_images.is_dir():
    patients = sorted(path.name for path in test_images.iterdir())
    mark(f'listed test_images: {len(patients)} patients')
    print(patients[:10], flush=True)

mark('done')
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_cpu_notebook(
        args.output,
        SOURCE,
        kernel_id=f"{args.owner}/{KERNEL_SLUG}",
        title=TITLE,
        competition=SLUG,
    )
    print(f"書き出しました: {args.output}")


if __name__ == "__main__":
    main()
