# #089 HMS – Harmful Brain Activity Classification

**Standard**。公式スペクトログラムから専門家の６クラス投票分布を予測する。主指標は EEG 行単位の平均 KL divergence。多数決の one-hot と投票分布を同一 CNN で比べる。

[公式仕様](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/overview/citation) · [公式データ](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data)

## P0–P2

- PR #59 を含む `origin/main` の `7235fcc` から専用ブランチを作成した。
- 一様予測の非公開・インターネット無効 Kaggle Notebook `shion5/kumite-hms-p0` v1 の Late Submission は Public 1.091899、Private 1.138332。提出メッセージは `#089 P0 uniform`。
- 配布アーカイブは約19.76 GB。学習に必要なスペクトログラム11,138件は ZIP の約3.50 GB の範囲に収まり、展開後の学習用スペクトログラムは約7.31 GB。着手時の作業ドライブは約180.56 GB 空いていた。生 EEG は学習入力に含めない。
- 各 EEG の代表窓はオフセット、スペクトログラム ID、そのオフセットの順で決め、同一窓の注釈票を合算する。評価対象は各 EEG の代表窓。別窓への汎化は未検証。
- 患者と重複入力の連結成分をグループとする層化３ fold、seed 42、`patient-group-v1`。教師票と患者・注釈メタデータは推論入力に含めない。

## 事前計画

| Run | 変更 | 仮説 |
|---|---|---|
| E00 | 最多票 one-hot、小型 2D CNN | 多数決による基準 |
| E01 | E00 のラベルを票分布に変更 | 過信を減らし、平均 KL が下がる |
| E02 | E01 に総票数の平方根の損失重みを追加 | 票の多い窓の重視が分布予測を改善する |
| E03 | E01 に30フレームの学習時マスクを追加 | 時間方向の一部への依存が減る |

公式４領域を100周波数×300時点に揃え、対数変換と fold 内標準化を行う。CNN は幅32・64・128の３ブロック、AdamW、学習率0.001、batch 32、12 epoch、seed 42。許容差は0.002。分析・実測はレポートに記録する。

## 再現手順

公式 CSV ３件と `train_spectrograms/`、`test_spectrograms/` をコンペの `data/raw/` に配置する。新規 run ID を使い、以下をリポジトリルートから実行する。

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
'{"candidates":["E00-repro-01","E01-repro-01","E02-repro-01","E03-repro-01"],"tolerance":0.002}' | Set-Content $plan
Invoke-Hms "$d/src/prepare.py"
Invoke-Hms "$d/src/train.py" cv --plan $plan
Invoke-Hms "$d/src/train.py" select --plan $plan --receipt $receipt
Invoke-Hms "$d/src/export.py" --plan $plan --receipt $receipt --export-id hms-repro-01
```
