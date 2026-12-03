# #006 American Express – Default Prediction

深さは Standard。分岐元は ccfef16、作業ブランチは codex/comp-006-amex-default-prediction。

## P0–P2 データと検証

公式ファイル一覧で照合した4 CSV は計50.31 GB。D に原本55 GB、C に展開・特徴量など70 GBを割り当てる。P0 の定数0.5は Kaggle の Public 0.01980 / Private 0.01715 で採点された。公式指標は正規化 Gini と重み付き上位4%の陽性捕捉率の平均。陰性の評価重みは20。[公式概要](https://www.kaggle.com/competitions/amex-default-prediction/overview) · [公式参照実装](https://www.kaggle.com/code/inversion/amex-competition-metric-python)

公式学習顧客をラベル層化して20%の隔離ホールドアウトと開発3 fold に分ける。同一顧客の明細を時系列順に並べ、最後の観測明細を予測時点とする。顧客 ID と暦日は特徴量から外し、学習側で観測したカテゴリ辞書だけを使う。顧客単位の検証であり、未知期間への汎化は Late 採点と分布監査から考察する。

## P3–P4 事前登録

| Run | 構成 | 事前仮説 |
|---|---|---|
| E00 | 最終明細の数値・カテゴリ | 最新の状態が基準になる |
| E01 | E00 に数値の履歴平均を追加 | 単月の変動を抑え Gini が改善する |
| E02 | E01 に直近2明細の数値差分を追加 | 急変が上位4%の捕捉に効く |
| E03 | E01 の陰性学習重みを20に変更 | 評価の重みと揃えると上位捕捉が改善する |

CPU LightGBM 500反復、学習率0.05、31葉、最小葉100件、seed 42。評価は3 fold の AMEX 指標の単純平均。許容差0.0005、優先順は E00、E01、E02、E03。P6 は対照優先。

## 再現

Kaggle の公式4ファイルを CSV のメンバー名で個別取得し、D の原本ディレクトリに置く。手順は競合する run が存在しない作業コピーで実行する。

```powershell
$c = 'competitions/006-amex-default-prediction'
$d = 'D:/KaggleKumiteStorage/006-amex-default-prediction'
$env:POLARS_MAX_THREADS = '12'
function Run-Python {
    uv run python @args
    if ($LASTEXITCODE) { throw "Python failed ($LASTEXITCODE)" }
}
Run-Python "$c/src/prepare.py" $d
foreach ($run in 'E00','E01','E02','E03') { Run-Python "$c/src/experiment.py" cv --raw $d --run $run }
Run-Python "$c/src/experiment.py" select --raw $d
foreach ($run in 'S00','S01') { Run-Python "$c/src/experiment.py" cv --raw $d --stage p6 --run $run }
Run-Python "$c/src/experiment.py" select --raw $d --stage p6
Run-Python "$c/src/experiment.py" export --raw $d --stage p6 --run F00
```

実験・最終評価の結果は [report.md](report.md) に記録する。

### 履歴 run の証跡

採点済みの E00〜S01 と F00 はコミット `6cedda1` の生成コードと準備マニフェストに対応する。履歴をローカルで再検証する場合は、そのコミットを別 worktree にチェックアウトし、保存済みの準備マニフェスト・顧客特徴・分割・run・選定・export 証跡を対応するパスに置く。履歴の再実験が必要な場合は、保存済み `experiments.jsonl` と run を保全してから空の作業コピーで実行する。

現行版は準備時の NumPy・scikit-learn・Polars のバージョンを照合する。新しい実験では現行コードと固定依存環境で準備キャッシュを作成する。
