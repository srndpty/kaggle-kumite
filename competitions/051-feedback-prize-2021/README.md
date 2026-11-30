# #051 Feedback Prize – Evaluating Student Writing

深さ **Standard**。作文内の７種類の談話区間を抽出する。同じ単語スコアから BIO 遷移を制約すると、区間単位 macro F1 が改善するかを検証する。

[公式概要・指標](https://www.kaggle.com/competitions/feedback-prize-2021/overview/description) · [公式データ](https://www.kaggle.com/competitions/feedback-prize-2021/data)

## P0–P2

- PR #61 のマージを含む `origin/main` の `2e32339` から専用ブランチを作成した。
- 公式 ZIP は 33,952,179 バイト、展開対象は 104,416,035 バイト。5 GiB を上限とし、本文・公式注釈・サンプルだけを使用する。
- オフライン CPU Notebook の v1 は入力マウントのパス違いでヘッダーのみを提出し、Public・Private はともに 0.000。v2 は公式テストの公開５作文すべてに先頭語の Claim を出力し、同じ形式で Late Submission に提出した。
- `predictionstring` と空白分割を使用する。正規化した本文ハッシュで作文を束ね、最多区間クラスで層化した３ fold（seed 42、`essay-group-v1`）。著者・課題単位の汎化は未検証。
- 区間一致は重複が双方向とも0.5以上。競合は大きい側の重複率、次いで小さい側の重複率を降順とし、同率は正解・予測の順に解消して一対一で照合する。公式説明は同率の順序を指定していないため、OOF は公開仕様に基づく内部近似指標として扱う。

## P3–P4 事前計画

| Run | E00 からの変更 | 仮説 |
|---|---|---|
| E00 | 現在語と前後１語、ハッシュ次元 2¹⁷、SGD log loss、５周、64作文バッチ、seed 42 | 語の出現位置と前後語で談話区間を抽出できる |
| E01 | BIO 制約付き Viterbi 復号 | 孤立した I による余分な区間が減る |
| E02 | 先頭・末尾２〜４文字を追加 | 語形が似た単語に手掛かりを広げられる |
| E03 | 文書内位置の10分位と段落境界を追加 | 冒頭・結論の区間を検出しやすくなる |

採用順は E00、E01、E03、E02、P6 候補。許容差 0.002。

## 再現手順

公式 ZIP の `train/`、`test/`、`train.csv`、`sample_submission.csv` を `data/raw/` に配置する。以下の例は既存ログで未使用の ID を学習・選定・export で使う。繰り返す場合は新しい接尾辞と出力先を指定する。

```powershell
$d = 'competitions/051-feedback-prize-2021'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
function Invoke-Essays {
    uv run python @args
    if ($LASTEXITCODE) { throw "Feedback Prize command failed ($LASTEXITCODE)" }
}
New-Item -ItemType Directory -Force "$d/outputs" | Out-Null
$plan = "$d/outputs/plan-repro-01.json"
$receipt = "$d/outputs/selection-repro-01.json"
$basePlan = "$d/outputs/plan-base-repro-01.json"
$baseReceipt = "$d/outputs/selection-base-repro-01.json"
'{"candidates":["E00-repro-01","E01-repro-01","E03-repro-01","E02-repro-01","E04-repro-01"],"tolerance":0.002}' | Set-Content $plan
'{"candidates":["E00-external-repro-01"],"tolerance":0.002}' | Set-Content $basePlan
Invoke-Essays "$d/src/run.py" prepare
Invoke-Essays "$d/src/run.py" cv --plan $plan
Invoke-Essays "$d/src/run.py" select --plan $plan --receipt $receipt
Invoke-Essays "$d/src/analyze.py" E00-repro-01 E01-repro-01 (Get-Content $receipt -Raw | ConvertFrom-Json).winner
Invoke-Essays "$d/src/run.py" cv --plan $basePlan --reuse-baseline E00-repro-01
Invoke-Essays "$d/src/run.py" select --plan $basePlan --receipt $baseReceipt
$owner = '<Kaggle ユーザー名>'
Invoke-Essays "$d/src/deploy.py" --plan $plan --receipt $receipt --export-id essay-repro-01 --kernel "$owner/kumite-feedback-writing-essay-repro-01" --dataset "$owner/kumite-essay-weights-repro-01"
# 採用構成が E00 以外の場合の比較提出
Invoke-Essays "$d/src/deploy.py" --plan $basePlan --receipt $baseReceipt --export-id essay-base-repro-01 --kernel "$owner/kumite-feedback-writing-essay-base-repro-01" --dataset "$owner/kumite-essay-base-weights-repro-01"
```

export は選定記録を再検証してから全量学習する。確定出力は `outputs/exports/outputs/runs/<export ID>/` にある。配布直前に `verify_export` で証跡を照合する。モデルと `dataset-metadata.json` を私有 Dataset に登録し（Windows の CLI には `Resolve-Path` で取得した絶対パスを渡す）、`submission.ipynb` と `kernel-metadata.json` を Notebook として登録する。Notebook はモデルの SHA-256 を確認し、公式テスト本文に対して予測区間を生成する。実行完了後に、登録時の出力に表示された Notebook ID とバージョンを使って `kaggle competitions submit feedback-prize-2021 -k <owner>/<notebook> -v <version> -f submission.csv -m <message>` で採点する。

## 結果

E03 を採用した。OOF macro F1 は E00 の 0.030258 から 0.096877 に上がった。Late Submission は E03 が Public 0.098、Private 0.099、E00 が Public 0.027、Private 0.028 だった。詳細は [実験レポート](report.md)、[最終選定](selection-final.json)、[提出証跡](submission-evidence.json) を参照。

## レビュー時の再検証

既存 OOF と fold 重みを保持した環境では、`uv run python "$d/src/review_audit.py"` で、集合演算による参照採点・BIO タグ診断・E04 の修正後の再採点を再現できる。既存選定の export 指紋は当時のソースに対応する。現在のソースで全量学習・export する場合は、上記の未使用 run ID から開始する。全量学習前に選定された CV の学習契約を照合する。検証用 Notebook でもモデルと入力 ID を検証し、実行環境を `runtime.json` に保存する。
