# #089 HMS – Harmful Brain Activity Classification

**Standard**。公式スペクトログラムから専門家の６クラス投票分布を予測する。主指標は EEG 行単位の平均 KL divergence。多数決の one-hot と投票分布を同一 CNN で比べる。

[公式仕様](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/overview/citation) · [公式データ](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data)

## P0–P2

- PR #59 を含む `origin/main` の `7235fcc` から専用ブランチを作成した。
- 一様予測の非公開・インターネット無効 Kaggle Notebook `shion5/kumite-hms-p0` v1 の Late Submission は Public 1.091899、Private 1.138332。提出メッセージは `#089 P0 uniform`。
- 配布アーカイブは約19.76 GB。学習に必要なスペクトログラム11,138件は ZIP の約3.50 GB の範囲に収まり、展開後の学習用スペクトログラムは約7.31 GB。着手時の作業ドライブは約180.56 GB 空いていた。生 EEG は学習入力に含めない。
- 各 EEG の代表窓はオフセット、スペクトログラム ID、そのオフセットの順で決め、同一窓の注釈票を合算する。評価対象は各 EEG の代表窓。別窓への汎化は未検証。
- 患者と重複入力の連結成分をグループとする層化３ fold、seed 42、`patient-group-v1`。教師票と患者・注釈メタデータは推論入力に含めない。
- クロップの原点は学習時に公式オフセット、推論時に配布窓の０秒を使う。４領域の周波数座標、個別注釈票、クロップの有効値を検査する。

## 事前計画

| Run | 変更 | 仮説 |
|---|---|---|
| E00 | 最多票 one-hot、小型 2D CNN | 多数決による基準 |
| E01 | E00 のラベルを票分布に変更 | 過信を減らし、平均 KL が下がる |
| E02 | E01 に総票数の平方根の損失重みを追加 | 票の多い窓の重視が分布予測を改善する |
| E03 | E01 に30フレームの学習時マスクを追加 | 時間方向の一部への依存が減る |

公式４領域を100周波数×300時点に揃え、対数変換と fold 内標準化を行う。CNN は幅32・64・128の３ブロック、AdamW、学習率0.001、batch 32、12 epoch、seed 42。許容差は0.002。分析・実測はレポートに記録する。

## 結果

票分布を学習すると OOF KL が 0.966666 から 0.902361 に改善した。各クラスへ0.02票を足した E04-final を 0.894363 で選定し、Kaggle Private でも E00 の 0.784810 から 0.688934 に改善した。区分別の結果と証跡は[実験レポート](report.md)を参照。

## 再現手順

公式 CSV ３件と `train_spectrograms/`、`test_spectrograms/` をコンペの `data/raw/` に配置する。新規 run ID を使い、以下をリポジトリルートから実行する。

レビュー後のコードでキャッシュを再生成すると来歴の指紋が変わる。既存の選定・提出は当時の証跡を参照し、修正後の実行は新規 run ID を使う。

```powershell
$d = 'competitions/089-hms-harmful-brain-activity-classification'
$ErrorActionPreference = 'Stop'
function Invoke-Hms {
    uv run python @args
    if ($LASTEXITCODE) { throw "HMS command failed ($LASTEXITCODE)" }
}
New-Item -ItemType Directory -Force "$d/outputs" | Out-Null
$plan = "$d/outputs/selection-repro-01.json"
$receipt = "$d/outputs/receipt-repro-01.json"
$basePlan = "$d/outputs/selection-baseline-repro-01.json"
$baseReceipt = "$d/outputs/receipt-baseline-repro-01.json"
'{"candidates":["E00-repro-01","E01-repro-01","E02-repro-01","E03-repro-01","E04-repro-01"],"tolerance":0.002}' | Set-Content $plan
'{"candidates":["E00-external-repro-01"],"tolerance":0.002}' | Set-Content $basePlan
Invoke-Hms "$d/src/prepare.py"
Invoke-Hms "$d/src/train.py" cv --plan $plan --baseline-plan $basePlan
Invoke-Hms "$d/src/train.py" select --plan $plan --receipt $receipt
Invoke-Hms "$d/src/export.py" --plan $plan --receipt $receipt --export-id hms-repro-01
Invoke-Hms "$d/src/analyze.py" E00-repro-01 E01-repro-01

# 選定構成が E00 以外の場合のベースライン
Invoke-Hms "$d/src/train.py" select --plan $basePlan --receipt $baseReceipt
Invoke-Hms "$d/src/export.py" --plan $basePlan --receipt $baseReceipt --export-id hms-baseline-repro-01
```

確定した export から `notebooks/deploy.py <export ID> <Kaggle Dataset ID> <Kaggle Notebook ID> <新規出力先>` で提出用の資材を生成する。`dataset/` の fold 重みを私有 Dataset に登録し、`notebook/` を Kaggle CLI で登録する。実行環境で各重みの SHA-256 を照合してから同じ推論関数を呼ぶ。ネット接続を無効にし、実行完了後に Notebook の ID・バージョンと `submission.csv` を指定して Late Submission で採点する。Windows では Kaggle CLI の前に `$env:PYTHONUTF8 = '1'` を設定する。
