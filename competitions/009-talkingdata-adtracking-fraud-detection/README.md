# #009 TalkingData AdTracking Fraud Detection Challenge

深さは Standard。分岐元は dd2e633、作業ブランチは codex/comp-009-talkingdata-adtracking-fraud-detection。

## P0–P2 データと検証

公式ファイル一覧で照合した使用対象は train.csv、test.csv、sample_submission.csv の3本、計8.60 GB。D に公式原本用12 GB、C に展開・特徴量・OOF・モデル用45 GBを割り当てた。定数0.5の提出は Public / Private ともに0.50000で採点された。[公式データ](https://www.kaggle.com/competitions/talkingdata-adtracking-fraud-detection/data)

開発は最終 UTC 日の前日09:00–11:00と最終日04:00–06:00、隔離ホールドアウトは最終日13:00–15:00。検証開始の24時間前までに観測したクリックを教師候補とし、24時間以内の帰属を陽性とする。評価は公式 is_attributed を使う。学習陰性は元行番号のハッシュ順で上限500万件、抽出率の逆数で重み付けする。履歴は抽出前のクリックを使い、同時刻を除く厳密な過去だけを集計する。

## P3–P4 事前登録

| Run | 変更 | 事前仮説 |
|---|---|---|
| E00 | 広告・端末属性と時分、LightGBM | 配信と端末の属性だけでも識別力が出る |
| E01 | E00 に IP の過去件数を追加 | 過去のクリック頻度が識別に寄与する |
| E02 | E01 に IP の直前クリック間隔を追加 | 短時間の集中が件数と独立に有用 |
| E03 | E01 に IP とアプリの過去件数を追加 | アプリ単位の繰り返しが IP の頻度を補う |

300反復、seed 42。選定は開発2 fold の ROC AUC の単純平均、実質同点幅0.0005。P4 の優先順は E00、E01、E02、E03。P6 は対照を優先する。

## 再現

```powershell
$c = 'competitions/009-talkingdata-adtracking-fraud-detection'
$d = 'D:/KaggleKumiteStorage/009-talkingdata-adtracking-fraud-detection'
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
