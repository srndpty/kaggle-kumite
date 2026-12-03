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

公式3ファイルは Kaggle CLI の `competitions download -c talkingdata-adtracking-fraud-detection -f <ファイル名> -p <Dの原本ディレクトリ>` で個別に取得する。この配布では拡張子が .csv の ZIP が返る。原本を保管し、以下は保存済み run と重ならない作業コピーで実行する。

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

履歴 run を再採点する場合は、保存済みの分割・抽出ファイルと準備マニフェストを使う。履歴 run 用のソースは以下のコマンドで F00 に封印された SHA-256 を確認して復元する。キャッシュ整理後は `prepare.py --output <別の出力先>` で再生成し、同じハッシュのキャッシュを復元する。Kaggle 最終提出は F00 のエクスポート済み CSV を用いる。[実験報告](report.md)

```powershell
Run-Python "$c/src/review.py" restore "$c/outputs/review-restored-source"
Run-Python "$c/outputs/review-restored-source/prepare.py" $d --output "$c/outputs/review-cache"
Run-Python "$c/src/review.py" diagnose "$c/outputs/review-cache" "$c/outputs/review-diagnostics.json"
```

履歴の再採点には保管済みの抽出・分割ファイルを使用する。再生成した特徴量は SHA-256 を照合する。抽出 Parquet は、同じ行・列・型・順序・値でも、書き込み条件によってバイト列が異なり得る。診断では保存 OOF とホールドアウトを再採点し、E01 の診断用再適合は保存予測との一致を検査する。隔離ホールドアウトは以後の特徴量・ハイパーパラメータ選定から隔離する。
