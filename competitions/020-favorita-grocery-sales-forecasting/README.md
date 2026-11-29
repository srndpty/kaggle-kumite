# #020 Corporación Favorita Grocery Sales Forecasting

**Standard**。店舗×商品の日別販売量を16日先まで予測する。主指標は NWRMSLE（小さいほど良い）。返品を含む負の実績を0に丸め、商品の生鮮フラグに応じて1.25または1.0で重み付けする。

[公式データ](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/data) · [公式評価](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/overview/evaluation)

## P0–P2

- PR #58 を含む `origin/main` の `152c9bb` から `codex/comp-020-favorita-grocery-sales-forecasting` を作成した。
- 取得したアーカイブは `train.csv.7z`、`test.csv.7z`、`items.csv.7z`、`stores.csv.7z`、`sample_submission.csv.7z`。展開後の合計は約5.16 GB、取得前の C ドライブ空きは約190 GB。
- 2026-11-29 に `P0-zero.zip` を Late Submission で採点した。Public 1.33817、Private 1.30731。
- 2017年の観測は23,808,261行、返品は1,633行。公式 test は3,370,464行。観測済みの2017年行と公式 test の販促欠損・商品属性未結合はいずれも0件だった。店舗×商品×日付キーの重複はなかった。
- 検証は2017-06-29、07-15、07-31から始まる16日窓。起点前90日の観測から対象ペアを決め、各起点でラベルが確定済みの直近８つの16日窓を学習に用いる。最初の学習窓にも90日を確保するため、2016-11-23以降の履歴を保持する。分割名は `rolling-16d-v1`。提出起点は2017-08-16。
- 旧 E01 では実績行から将来の販促フラグを作り、欠行が特徴量に漏れていた。現在の特徴量生成は起点前の履歴を参照し、未来の実績はラベル専用の結合で付与する。独立した過去の販促予定表がないため、現在は将来販促を入力に使わない。
- 公式 test の210,654ペア中54,349は過去90日に未観測。通常 CV にこの区分はなく、Cold-start での精度は未検証。欠行を0と置くため、欠品と無売上も区別できない。

## P3–P4 の事前計画

| Run | E00 からの変更 | 仮説 |
|---|---|---|
| E00 | 店舗・商品・商品分類・店舗クラスタ、予測日数、曜日、7・28日の対数販売量平均 | 直近売上と商品・店舗・暦から予測できる |
| E01（旧診断） | 実績行由来の販促３区分 | 販促日の過小予測が減る |
| E02 | 直近28日の販促日数と既知日数 | 販促頻度が系列間の差を捉える |
| E03 | 同店・同ファミリーの28日間の平均日次売上 | 疎な履歴を補える |

CPU LightGBM 回帰、300ラウンド、学習率0.05、31葉、seed 42。候補順は表の順、許容差は0.001。

## 結果

当時の選定は E01 だった。レビューで将来の実績行の有無が特徴量に漏れていることを確認し、その CV を通常選定の根拠として無効とした。[是正評価](selection-corrective.json)では、入力が同一と確認した残り４候補の保存 OOF を再採点し、E02（0.649247）を選んだ。以下の Kaggle スコアは提出当時の記録。

| CV run | OOF NWRMSLE | export ID | Public | Private |
|---|---:|---|---:|---:|
| E00-external | 0.651077 | `favorita-baseline-v1` | 0.54798 | 0.58146 |
| E01-final | 0.423581 | `favorita-final-v1` | 0.89853 | 0.91168 |

検証で販促不明が欠行を示し、公式 test には販促不明がなかった。区分別評価、上位解法の調査と P6、選定記録は[実験レポート](report.md)を参照。

## 再現手順

公式 CSV ５件をコンペディレクトリの `data/raw/` に展開し、以下をリポジトリのルートで実行する。再実行のたびに、実験ログに存在しない接尾辞と保存先を選ぶ。現在の選定は E00・E02・E03・E04 の４構成で行う。前処理は検証済みファイルを世代単位で公開し、学習は開始時に読んだ世代を使い続ける。

```powershell
$d = 'competitions/020-favorita-grocery-sales-forecasting'
$ErrorActionPreference = 'Stop'
function Invoke-Favorita {
    uv run python @args
    if ($LASTEXITCODE) { throw "Favorita command failed ($LASTEXITCODE)" }
}
New-Item -ItemType Directory -Force "$d/outputs" | Out-Null
$plan = "$d/outputs/selection-repro-01.json"
$receipt = "$d/outputs/receipt-repro-01.json"
'{"candidates":["E00-repro-01","E02-repro-01","E03-repro-01","E04-repro-01"],"tolerance":0.001}' | Set-Content $plan
Invoke-Favorita "$d/src/prepare.py"
Invoke-Favorita "$d/src/train.py" cv --plan $plan
Invoke-Favorita "$d/src/train.py" select --plan $plan --receipt $receipt
Invoke-Favorita "$d/src/train.py" export --plan $plan --receipt $receipt --export-id final-repro-01

# 選定構成が E00 以外の場合のみ、比較用のベースラインを export する
$basePlan = "$d/outputs/selection-baseline-repro-01.json"
$baseReceipt = "$d/outputs/receipt-baseline-repro-01.json"
'{"candidates":["E00-baseline-repro-01"],"tolerance":0.001}' | Set-Content $basePlan
Invoke-Favorita "$d/src/train.py" cv --plan $basePlan
Invoke-Favorita "$d/src/train.py" select --plan $basePlan --receipt $baseReceipt
Invoke-Favorita "$d/src/train.py" export --plan $basePlan --receipt $baseReceipt --export-id baseline-repro-01
Invoke-Favorita "$d/src/analyze.py" oof E00-repro-01 E02-repro-01
```

旧キャッシュと旧 OOF がローカルに残っている環境では、`analyze.py oof E00-final E01-final --historical` で旧診断を確認できる。`analyze.py corrective <新規JSONパス>` は旧・現世代の入力を比較して是正評価を記録する。提出の分布比較は、保存済み export を使う `analyze.py submissions` で確認できる。
