# #020 Corporación Favorita Grocery Sales Forecasting

**Standard**。店舗×商品の日別販売量を16日先まで予測する。主指標は NWRMSLE（小さいほど良い）。返品を含む負の実績を0に丸め、商品の生鮮フラグに応じて1.25または1.0で重み付けする。

[公式データ](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/data) · [公式評価](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/overview/evaluation)

## P0–P2

- PR #58 を含む `origin/main` の `152c9bb` から `codex/comp-020-favorita-grocery-sales-forecasting` を作成した。
- 取得したアーカイブは `train.csv.7z`、`test.csv.7z`、`items.csv.7z`、`stores.csv.7z`、`sample_submission.csv.7z`。展開後の合計は約5.16 GB、取得前の C ドライブ空きは約190 GB。
- 2026-11-29 に `P0-zero.zip` を Late Submission で採点した。Public 1.33817、Private 1.30731。
- 2017年の観測は23,808,261行、返品は1,633行。公式 test は3,370,464行。観測済みの2017年行と公式 test の販促欠損・商品属性未結合はいずれも0件だった。店舗×商品×日付キーの重複はなかった。
- 検証は2017-06-29、07-15、07-31から始まる16日窓。起点前90日の観測から対象ペアを決め、各起点でラベルが確定済みの直近８つの16日窓を学習に用いる。最初の学習窓にも90日を確保するため、2016-11-23以降の履歴を保持する。分割名は `rolling-16d-v1`。提出起点は2017-08-16。
- 検証では販促予定が分かると仮定し、観測行のフラグを使う。欠行の販促フラグを不明とした結果、三つの検証窓で不明は866,082 / 867,732 / 863,775行。公式 test の210,654ペアのうち過去90日で未観測のペアは54,349。欠行を0と置くため、欠品と無売上の区別や真の需要は未検証。

## P3–P4 の事前計画

| Run | E00 からの変更 | 仮説 |
|---|---|---|
| E00 | 店舗・商品・商品分類・店舗クラスタ、予測日数、曜日、7・28日の対数販売量平均 | 直近売上と商品・店舗・暦から予測できる |
| E01 | 販促予定の３区分 | 販促日の過小予測が減る |
| E02 | 直近28日の販促日数と既知日数 | 販促頻度が系列間の差を捉える |
| E03 | 同店・同ファミリーの28日間の平均日次売上 | 疎な履歴を補える |

CPU LightGBM 回帰、300ラウンド、学習率0.05、31葉、seed 42。候補順は表の順、許容差は0.001。

## 結果

P0〜P8 を完了。保存 OOF の再採点で E01 を選定したが、Kaggle では E00 が両スコアで優位だった。

| CV run | OOF NWRMSLE | export ID | Public | Private |
|---|---:|---|---:|---:|
| E00-external | 0.651077 | `favorita-baseline-v1` | 0.54798 | 0.58146 |
| E01-final | 0.423581 | `favorita-final-v1` | 0.89853 | 0.91168 |

検証で販促不明が欠行を示し、公式 test には販促不明がなかった。区分別評価、上位解法の調査と P6、選定記録は[実験レポート](report.md)を参照。

## 再現手順

公式 CSV ５件をコンペディレクトリの `data/raw/` に展開し、以下をリポジトリのルートで実行する。再実行のたびに、実験ログに存在しない接尾辞と保存先を選ぶ。最終選定は５構成、ベースラインの外部評価は E00 単独の計画で行う。

```powershell
$d = 'competitions/020-favorita-grocery-sales-forecasting'
New-Item -ItemType Directory -Force "$d/outputs" | Out-Null
$plan = "$d/outputs/selection-repro-01.json"
$receipt = "$d/outputs/receipt-repro-01.json"
'{"candidates":["E00-repro-01","E01-repro-01","E02-repro-01","E03-repro-01","E04-repro-01"],"tolerance":0.001}' | Set-Content $plan
uv run python "$d/src/prepare.py"
uv run python "$d/src/train.py" cv --plan $plan
uv run python "$d/src/train.py" select --plan $plan --receipt $receipt
uv run python "$d/src/train.py" export --plan $plan --receipt $receipt --export-id final-repro-01

# 選定構成が E00 以外の場合のみ、比較用のベースラインを export する
$basePlan = "$d/outputs/selection-baseline-repro-01.json"
$baseReceipt = "$d/outputs/receipt-baseline-repro-01.json"
'{"candidates":["E00-baseline-repro-01"],"tolerance":0.001}' | Set-Content $basePlan
uv run python "$d/src/train.py" cv --plan $basePlan
uv run python "$d/src/train.py" select --plan $basePlan --receipt $baseReceipt
uv run python "$d/src/train.py" export --plan $basePlan --receipt $baseReceipt --export-id baseline-repro-01
```

保存 OOF の区分別評価と店舗×商品ペア単位の区間推定は `analyze.py E00-repro-01 E01-repro-01` で実行できる。第２引数は比較したい run ID に置き換える。
