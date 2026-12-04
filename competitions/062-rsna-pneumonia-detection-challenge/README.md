# #062 RSNA Pneumonia Detection Challenge

深さは **Standard**。Stage 2 の胸部 X 線 DICOM から肺炎に関連する肺陰影の矩形を検出し、スコア閾値、NMS、入力解像度が位置精度と陰性画像の誤検出に与える影響を比較する。[公式データ](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/data)

## P0–P2

Stage 2 の定数提出は Kaggle で採点され、Public・Private ともに 0.00000 だった。公式指標は画像単位の TP / (TP + FP + FN) を IoU 0.40〜0.75（0.05 刻み）で平均する。各閾値を厳密に超える候補を信頼度順に一対一照合し、真値・予測がともに空の画像は平均から除く。[公式評価仕様](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/overview/evaluation) · [主催者による空画像の扱い](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/discussion/64341)

- 公式原本は D の KaggleKumiteStorage に保持する。ZIP は 3,095,396,352 バイト。キャッシュは C に置き、展開 CSV や DICOM を別に保持せず ZIP から直接読む。
- 患者識別子と復号画素の完全一致を連結してグループ化する。患者識別子は全 29,684 画像で取得でき、すべて一意だった。復号画素の重複分は 3 枚で、テストに重なる学習 2 枚を除外した。全画像の極性は MONOCHROME2。
- 学習適格 26,682 枚のうち隔離ホールドアウトは 5,337 枚、開発は 21,345 枚。開発の各 fold は 7,115 枚、うち陽性 1,603 枚。ホールドアウト陽性は 1,203 枚。詳分類を使うグループ層化、seed 42、分割名は pneumonia-group-v1。
- 画素変換と極性処理の後に画像ごとの 1〜99 パーセンタイルで正規化する。縦横比を保持し、すべての予測を元画像座標へ戻す。

## P3–P4 事前登録

COCO 事前学習済み Faster R-CNN MobileNetV3-FPN の特徴抽出器を固定し、RPN と ROI ヘッドを学習する。病変は 1 クラス。seed 42、8 エポック、バッチ 4、SGD（学習率 0.001、momentum 0.9、weight decay 0.0001）、勾配ノルム上限 5。候補ボックスはスコア 0.01 以上の最大 100 件を保存する。

| Run | 変更 | 予測 |
|---|---|---|
| E00 | 長辺 512、スコア閾値 0.25、NMS IoU 0.50 | 位置と陰性画像の誤検出の比較基準 |
| E01 | スコア閾値 0.40 | 陰性の誤検出の減少が陽性の見逃し増加を上回る |
| E02 | NMS IoU 0.35 | 重複予測と近接病変の検出が減る |
| E03 | 長辺 768 で再学習 | 小病変の位置精度が改善し、高 IoU 側の効果が大きい |

OOF 全画像の mAP で選び、0.002 以内なら E00、E01、E02、E03 の順で採用する。IoU 閾値別に加え、陽性は最小真値矩形が画像面積の 5% 未満かどうか、陰性は詳分類ごとに集計する。陰性の採点対象件数は、後処理後に矩形が残った画像数に相当する。P5 は P4 選定後に実施する。P6 の追加候補は左右反転 TTA とし、0.002 以内なら対照を採用する。

## 再現手順

PowerShell でリポジトリ直下から実行する。公式アーカイブを $archive、公式 COCO 重みを $weights に指定する。画素キャッシュの出力先は準備コマンドが作る。[公式 COCO 重み](https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth)

~~~powershell
$comp = 'competitions/062-rsna-pneumonia-detection-challenge'
$archive = 'D:/KaggleKumiteStorage/062-rsna-pneumonia-detection-challenge/rsna-pneumonia-detection-challenge.zip'
uv run python "$comp/src/prepare.py" $archive
$weights = "$comp/outputs/coco.pth"
Invoke-WebRequest 'https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth' -OutFile $weights
foreach ($run in 'E00', 'E01', 'E02', 'E03') {
    uv run python "$comp/src/experiment.py" cv --run $run --archive $archive --weights $weights
    if ($LASTEXITCODE -ne 0) { throw "$run failed" }
}
uv run python "$comp/src/experiment.py" select --archive $archive --weights $weights
~~~

P5 の記録に合わせて P4 の採用 ID を p6-parent.txt に固定し、同じコマンドに --stage p6 を付けて S00、S01、select の順に実行する。export --stage p6 --run F00 で、隔離外部評価、適格全学習画像での再適合、保存モデルの再ロード検証を経て提出 CSV を出力する。

完了後は公式 ZIP、outputs/fixed-split の分割とキャッシュ指紋、outputs/runs の OOF と重み、選定記録、F00 のモデルと提出、Kaggle の採点記録を保持した。画素キャッシュを再生成するときは prepare.py の既定出力先を使用し、生成された指紋を outputs/fixed-split/manifest.json と照合する。[実験結果](report.md)
