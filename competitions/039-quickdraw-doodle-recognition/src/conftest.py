"""テスト全体の設定。子プロセスの作り方を、学習を実行した Windows と同じ spawn にそろえる。

Linux の既定（fork）では、numba・polars・torch のスレッドが動いた後に `data.build_cache` の
プロセスプールを作ると、子プロセスがロックを抱えたまま止まることがある（CI で 2 時間止まった）。
"""

import multiprocessing

multiprocessing.set_start_method("spawn", force=True)
