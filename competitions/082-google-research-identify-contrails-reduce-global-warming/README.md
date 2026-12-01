# #082 Google Research – Identify Contrails to Reduce Global Warming

深さは Standard。前後 10 分の衛星画像で細い飛行機雲の見逃しが減り、全画素の Global Dice にも改善が現れるかを検証する。作業ブランチは `codex/comp-082-google-research-identify-contrails-reduce-global-warming`。分岐元は `origin/main` の `f37ddd5`。

## データと採点

- GOES-16 の 256×256 赤外タイル。10 分間隔の 8 フレームのうち添字 4 に教師がある。入力にはバンド 11・14・15 を使う。[Kaggle データ仕様](https://www.kaggle.com/competitions/google-research-identify-contrails-reduce-global-warming/data)
- 既存スコアの分割は `official-v1`。検証側の全件を保ち、同一 ID・入力指紋の一致、観測窓内の共通時刻かつ地理的外接矩形の重なりを持つ学習タイルを除いた。矩形は各投影から WGS84 へ変換したタイル辺をサンプリングして求める。再実行用の `official-v2` では、10 分刻みから外れた学習時刻を最寄り枠に割り当てた場合の重複候補も除く。正規化は保持した学習タイルの添字 3–5 を使って求める。
- Global Dice は全タイルの TP、FP、FN を合計してから計算する。提出は `record_id,encoded_pixels`。RLE は 1 始まりの列優先で、空マスクは `-`。正規化と学習には validation の教師を使わない。[公式 RLE 例](https://www.kaggle.com/code/inversion/contrails-rle-submission)

## 事前仮説

| Run | E00 からの変更 | 事前仮説 |
|---|---|---|
| E00 | 対象フレームを 3 回複製 | BCE、閾値 0.5 の基準 |
| E01 | 実フレーム 3・4・5 | 移動する細線の識別が容易になり陽性画素の再現率が上がる。空タイル偽陽性の増減も測る |
| E02 | 温度とバンド差 | 雲との混同による偽陽性が減る |
| E03 | BCE に画像単位 soft Dice を等重みで追加 | 陽性面積の小さいタイルの Dice が改善する |

U-Net、seed 82、AdamW、学習率 0.001、入力 256×256、バッチ 16、2 エポックを共通とする。`selection.toml` に事前候補と許容差 0.001 を固定する。実データのスモークでは学習バッチと検証推論を確認する。

## 進捗

- [x] P0 公式 Late Submission の採点疎通
- [x] P1–P2 EDA と固定分割の確定
- [x] P3–P4 Baseline と単独変更 3 件
- [x] P5–P6 上位解法の調査と再現
- [x] P7–P8 最終提出と知見の記録

## 再実行手順

コンペディレクトリで実行する。通常は `dev download 82` で取得する。必要な配列だけを使う場合は、公式 ZIP を `uv run python src/extract.py <official-zip> data` で新規の `data` に展開する。展開先が存在する場合は停止する。抽出対象の一覧、CRC、元メタデータの SHA-256 は `extraction.json` に記録する。

既存 run は `official-v1`。新しい run には監査生成時の契約を記録した `official-v2` を使う。監査出力には新規パスを指定する。次の例は run ID、選定計画、選定記録、export ID に独立した接尾辞を付ける。各計画を対応する学習の前にコミットする。

```powershell
function Invoke-082 {
    uv run python @args
    if ($LASTEXITCODE -ne 0) { throw "コンペ #082 の処理が失敗しました" }
}
$manifest = 'outputs/official-v2-r2.json'
Invoke-082 src/audit.py data $manifest
Invoke-082 src/reference_audit.py data $manifest

# selection-r2.toml の candidates を E00-r2、E01-r2、E02-r2、E03-r2 にしてコミット
$p4 = 'selection-r2.toml'
$p4Receipt = 'outputs/selection-r2.json'
Invoke-082 src/train.py E01-r2 --plan $p4 --manifest $manifest --smoke
foreach ($trial in 'E00-r2', 'E01-r2', 'E02-r2', 'E03-r2') {
    Invoke-082 src/train.py $trial --plan $p4 --manifest $manifest
}
Invoke-082 src/train.py select --plan $p4 --manifest $manifest --receipt $p4Receipt

# selection-p6-r2.toml の candidates を S00-r2、S01-r2 にし、
# base_trial を $p4Receipt の勝者の trial に合わせてコミット
$p6 = @('--plan', 'selection-p6-r2.toml', '--receipt', 'outputs/selection-p6-r2.json',
    '--manifest', $manifest, '--p4-plan', $p4, '--p4-receipt', $p4Receipt)
foreach ($trial in 'S00-r2', 'S01-r2', 'select') { Invoke-082 src/train.py $trial @p6 }
Invoke-082 src/analyze.py S00-r2 S01-r2 --manifest $manifest
Invoke-082 src/export.py shion5 final-082-r2 @p6
```

既存 run のレビュー診断は以下で再現できる。出力には新規パスを使う。対照監査が不合格の場合は終了コード 1 を返す。

```powershell
Invoke-082 src/reference_audit.py data outputs/official-v1.json --output outputs/reference-audit-v1-r2.json
Invoke-082 src/reference_audit.py data outputs/official-v2.json --output outputs/reference-audit-v2-r2.json
Invoke-082 src/thresholds.py outputs/review-thresholds-r2.jsonl
```

採用 run は S01、固定検証 Global Dice は 0.423575。選定結果は `outputs/selection-p6.json`、export は `outputs/exports/outputs/runs/final-082`。重みと `dataset-metadata.json` を専用ディレクトリにコピーして非公開 Dataset に登録する。Dataset が ready になったら export ディレクトリから Notebook を push し、完了したバージョンを `kaggle competitions submit <slug> -k <owner/notebook> -v <version> -f submission.csv -m <message>` で提出する。各 run の記録は [実験ログ](experiments.jsonl)、検証の比較は [レポート](report.md) を参照。

最終 Late Submission `59211759` の Global Dice は Public 0.41574、Private 0.40533。[Kaggle 提出履歴](https://www.kaggle.com/competitions/google-research-identify-contrails-reduce-global-warming/submissions)
