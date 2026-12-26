"""P0 の採点確認用に、公式 `sample_submission.csv` をそのまま返す CPU Notebook を生成する。

Code Competition なので、提出は Notebook からしかできない。
隠しテストでは全長の `sample_submission.csv` が Notebook に渡されるため、
これを検査したうえでそのまま書き出せば、採点経路だけを確かめられる。

公式 sample は 2 値群が 0.5、3 値群が 1/3 の一様予測である。
公式 metric は群ごとに確率の和を 1 に正規化してから log loss を取るので、
5 つの群の loss は `ln 2`（bowel・extravasation）と `ln 3`（kidney・liver・spleen）に等しく、
テストの陽性率に依らない。残る `any_injury` の loss だけがテストの構成で決まる。
"""

import argparse
from pathlib import Path

from kumite.kaggle_notebook import write_cpu_notebook

SLUG = "rsna-2023-abdominal-trauma-detection"
KERNEL_SLUG = "kumite-rsna-abdomen-066-p0"
TITLE = "Kumite RSNA Abdomen 066 P0"

SOURCE = """from pathlib import Path

import numpy as np
import pandas as pd

# `/kaggle/input` を rglob で探してはいけない。このコンペは 1,500,872 ファイルあり、
# 全走査は実行時間を食い潰す。固定の候補だけを見る。
# 実測（src/probe.py の計測 Notebook）では、このコンペの入力は
# `/kaggle/input/competitions/<slug>` にマウントされ、`/kaggle/input` 直下は
# `['competitions']` だけだった。列挙も読み込みも 0.1 秒で終わる。
slug = 'rsna-2023-abdominal-trauma-detection'
candidates = [Path('/kaggle/input/competitions') / slug, Path('/kaggle/input') / slug]
root = next((path for path in candidates if (path / 'sample_submission.csv').is_file()), None)
if root is None:
    # 直下の列挙だけなら一瞬で済む。どこにマウントされたか分かるように出す。
    listing = sorted(path.name for path in Path('/kaggle/input').iterdir())
    raise FileNotFoundError(f'Competition input not found. /kaggle/input has: {listing}')
print('input root', root)
sample = pd.read_csv(root / 'sample_submission.csv')

binary_groups = ['bowel', 'extravasation']
triple_groups = ['kidney', 'liver', 'spleen']
columns = []
for name in binary_groups:
    columns.append([f'{name}_healthy', f'{name}_injury'])
for name in triple_groups:
    columns.append([f'{name}_healthy', f'{name}_low', f'{name}_high'])
expected = ['patient_id'] + [column for group in columns for column in group]

if list(sample.columns) != expected:
    raise ValueError(f'Unexpected submission columns: {list(sample.columns)}')
if not sample.patient_id.is_unique:
    raise ValueError('patient_id must be unique')

values = sample[expected[1:]].to_numpy(dtype=np.float64)
if not np.isfinite(values).all():
    raise ValueError('All predictions must be finite')
if (values < 0).any():
    raise ValueError('All predictions must be at least zero')
for group in columns:
    totals = sample[group].to_numpy(dtype=np.float64).sum(axis=1)
    if totals.min() <= 0:
        raise ValueError(f'Each row needs a non-zero prediction in {group}')

print('rows', len(sample))
sample.to_csv('/kaggle/working/submission.csv', index=False)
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
