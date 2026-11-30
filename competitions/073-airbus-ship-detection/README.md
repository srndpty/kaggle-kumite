# #073 Airbus Ship Detection Challenge

**Standard**。航空・衛星画像で船ごとのマスクを予測する。同じ U-Net で、船有無分類器が空画像の誤検出を減らし、小型船の見逃しを含めても平均 F2 を改善するかを比較する。

[公式概要・評価仕様](https://www.kaggle.com/competitions/airbus-ship-detection/overview) · [公式データ](https://www.kaggle.com/competitions/airbus-ship-detection/data)

## P0–P2

- PR #60 を含む `origin/main` の `9a4e534` から専用ブランチを作成した。
- 公式 ZIP は30.69 GB、対象の展開容量は31.41 GB。画像は `train_v2/` と `test_v2/`、教師と提出は v2 の CSV を使う。着手時の空きは119.78 GB。
- `#073 P0 empty masks` の全空予測は Public 0.52090、Private 0.76566。CV は双方が空の場合を1、片方だけ空の場合を0とする。この規則は実測と整合する。船は厳密な IoU > しきい値で一対一対応し、0.50〜0.95の0.05刻みと全画像で順に平均する。
- 学習画像のデコード RGB 完全一致をグループとし、船数０・１・２以上の比率を保って約30,000画像を選ぶ。３ fold の `image-group-v1`、seed 42。撮影シーンが異なる画像への汎化は未検証。

## P3–P4 の事前計画

| Run | E00 からの変更 | 仮説 |
|---|---|---|
| E00 | 384解像度の４段 U-Net、384→原寸の確率補間、0.5、８近傍 | セグメンテーションから船単位の検出を作れる |
| E01 | 船有無 CNN が0.5未満ならすべて空 | 空画像の誤検出が減る |
| E02 | 原寸で16画素未満の成分を除く | 微小な偽陽性が減る |
| E03 | 左右反転の原寸確率を平均 | 撮影方向に依存する誤差が減る |

U-Net は BCE、AdamW、学習率0.001、batch 16、８ epoch。分類器は幅16・32・64、BCE、AdamW、学習率0.001、batch 32、８ epoch。両方とも seed 42、最終 epoch を使う。E01〜E03 の U-Net は同じ評価段階の E00 の fold 重みを参照する。許容差0.001、採用順 E00、E02、E03、E01。共有した U-Net と RLE は #071 でも利用する。#071 の過去の export を再現する場合は当時のソースを参照する。

## 再現手順

公式 v2 ファイルは `data/raw/` に展開する。以下は学習から最終比較・提出ファイル生成までの手順。実験ログにない run ID と出力先を毎回選ぶ。

```powershell
$d = 'competitions/073-airbus-ship-detection'
$ErrorActionPreference = 'Stop'
function Invoke-Airbus {
    uv run python @args
    if ($LASTEXITCODE) { throw "Airbus command failed ($LASTEXITCODE)" }
}
New-Item -ItemType Directory -Force "$d/outputs" | Out-Null
$plan = "$d/outputs/selection-repro-01.json"
$receipt = "$d/outputs/receipt-repro-01.json"
$basePlan = "$d/outputs/selection-baseline-repro-01.json"
$baseReceipt = "$d/outputs/receipt-baseline-repro-01.json"
'{"candidates":["E00-repro-01","E02-repro-01","E03-repro-01","E01-repro-01","E04-repro-01"],"tolerance":0.001}' | Set-Content $plan
'{"candidates":["E00-external-repro-01"],"tolerance":0.001}' | Set-Content $basePlan
Invoke-Airbus "$d/src/prepare.py"
Invoke-Airbus "$d/src/run.py" cv --plan $plan --baseline-plan $basePlan
Invoke-Airbus "$d/src/run.py" select --plan $plan --receipt $receipt
Invoke-Airbus "$d/src/run.py" export --plan $plan --receipt $receipt --export-id airbus-repro-01
Invoke-Airbus "$d/src/analyze.py" E00-repro-01 E01-repro-01

# 採用構成が E00 以外になった場合のベースライン
Invoke-Airbus "$d/src/run.py" select --plan $basePlan --receipt $baseReceipt
Invoke-Airbus "$d/src/run.py" export --plan $basePlan --receipt $baseReceipt --export-id airbus-baseline-repro-01
```

## 結果

E02 を採用した。OOF 平均 F2 は E00 の0.793570から0.794848に上がった。船有無分類器の E01 は空画像の誤検出を240件から75件に減らし、小型船の検出も56隻から43隻に減った。採用した E02 の Kaggle スコアは Public 0.60066、Private 0.79084。詳細は [実験レポート](report.md) と [提出証跡](submission-evidence.json) を参照。

### キャッシュとチェックポイントの照合

学習キャッシュは生成時点の固定スナップショット。前処理ソースと公式 CSV は生成の開始時と公開直前に照合し、利用時はその指紋とキャッシュ成果物の指紋を照合する。選択画像の原本ハッシュは生成時に照合して記録し、学習時の画素は保存済み配列から読む。raw 画像を更新した場合は前処理を再実行する。

新規 run はデータ・分割・学習関数・モデル構成・学習設定・実行環境の契約をセグメンテーションと船有無分類で別々に封印する。重みをまたいで使う場合は、セグメンテーションを `--reuse-baseline`、分類器を `--reuse-gate` で指定する。契約導入前の run は診断に使える。過去の export を再現する場合は当時のソースを使う。

保存済み OOF の診断には `uv run python "$d/src/analyze.py" E00-final E04-final --historical` を使える。公式 CSV、保存世代、分割、OOF 証跡を照合して再採点する。
