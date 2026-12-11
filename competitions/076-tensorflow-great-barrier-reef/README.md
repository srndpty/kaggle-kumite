# #076 TensorFlow - Help Protect the Great Barrier Reef

深さは Standard。水中動画からオニヒトデの矩形を検出する。主な問いは、前のフレームの検出を使うと未知の動画で見逃しが減るか。[公式仕様](https://www.kaggle.com/competitions/tensorflow-great-barrier-reef/overview/description)

## P0 提出経路

2026-12-11 に公式データ一式（15,230,118,616 bytes）を取得した。非公開のダミー Notebook `kumite-076-p0-dummy` 版 1 は、Kaggle の Python 3.13 環境で `greatbarrierreef.competition` の import に失敗した。公式データ一覧の拡張は CPython 3.7 向け。版 1 の提出 API は HTTP 400 を返した。隔離動画での評価と公式サンプルのローカル再生を採用する。

公式指標は画像ごとの信頼度順の一対一マッチングを使い、IoU 0.30–0.80（0.05 刻み）の各閾値で micro F2 を計算して平均する。空フレームでの検出も FP に含める。

## P1–P2 データと分割

| 動画 | フレーム | 陽性フレーム | 矩形 | 矩形面積の中央値 |
|---|---:|---:|---:|---:|
| 0 | 6,708 | 2,143 | 3,065 | 1,798 px² |
| 1 | 8,232 | 2,099 | 6,384 | 1,766 px² |
| 2 | 8,561 | 677 | 2,449 | 1,800 px² |

最少フレームの陽性あり動画 0 を隔離し、動画 1 と 2 で leave-one-video-out CV を行う。公式アノテーションには画像右端・下端をまたぐ矩形があり得る。指標では元の矩形を保持し、学習ターゲットに変換する時点で画像内に収める。推論ボックスは元の画像境界内にあることを検査する。

## P3–P4 事前仮説

| レシピ | 基準からの変更 | 事前仮説 |
|---|---|---|
| E00 | COCO 初期化 Faster R-CNN ResNet-50 FPN | 比較基準 |
| E01 | 入力解像度を上げる | 小物体の再現率が上がる |
| E02 | 1 バッチに陽性と空フレームを 1 枚ずつ入れる | 空フレームの誤検出が減る |
| E03 | 直前の実検出を 1 フレーム補完に使う | 単発の見逃しが減る |

## 最終結果

E01-final を選定した。全 OOF F2 は 0.284087、隔離動画 0 のローカル F2 は 0.308859。結果の詳細と証跡は [実験報告](report.md) と [AnalysisManifest](analysis-final.json) にまとめた。

## 再現

CUDA 環境で実行する。画像は公式 ZIP から読み込む。ZIP を展開後に削除する `dev download` の代わりに Kaggle CLI でアーカイブを取得し、別途取得した 4 ファイルを入力に使う。初期重みの SHA-256 はコードに固定している。[初期重み](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth)

```powershell
$d = "competitions/076-tensorflow-great-barrier-reef/data"
kaggle competitions download -c tensorflow-great-barrier-reef -p $d
foreach ($file in @("train.csv", "test.csv", "example_test.npy", "example_sample_submission.csv")) {
    kaggle competitions download -c tensorflow-great-barrier-reef -f $file -p $d
    if ($LASTEXITCODE) { throw "Failed to download $file" }
}
curl.exe -fL https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth -o "$d/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"

$s = "competitions/076-tensorflow-great-barrier-reef/src"
uv run python "$s/audit.py" --holdout
uv run python "$s/experiment.py" cv --recipe E00 --attempt r2
uv run python "$s/experiment.py" cv --recipe E01
uv run python "$s/experiment.py" cv --recipe E02
uv run python "$s/experiment.py" cv --recipe E03
uv run python "$s/experiment.py" verify
uv run python "$s/experiment.py" select
```

P6 の再学習と最終評価は、同じ作業ツリーで続ける。

```powershell
uv run python "$s/experiment.py" cv --phase p6 --recipe E00 --attempt final
uv run python "$s/experiment.py" cv --phase p6 --recipe E01 --attempt final
uv run python "$s/experiment.py" cv --phase p6 --recipe E04 --attempt final
uv run python "$s/experiment.py" verify --phase p6
uv run python "$s/experiment.py" select --phase p6
uv run python "$s/export_reef.py" export --run-id final
uv run python "$s/export_reef.py" verify --run-id final
uv run python "$s/analyze_reef.py" --write E00-r2 E01 E02 E03 E00-final E01-final E04-final --export-id final --output "competitions/076-tensorflow-great-barrier-reef/outputs/analysis-reproduced.json"
```

### 公開済み証跡の読み取り専用検証

レビュー対応前の `final` と `analysis-final.json` を保持している。画素監査キャッシュの生成には全画像のデコードが一度必要で、以後は公式 ZIP とラベルの SHA-256 に結び付いたキャッシュから全 fold を再構築する。

```powershell
uv run python "$s/audit.py" --holdout
uv run python "$s/export_reef.py" verify --run-id final
$runs = @("E00-r2", "E01", "E02", "E03", "E00-final", "E01-final", "E04-final")
uv run python "$s/analyze_reef.py" --verify @runs --export-id final --output "competitions/076-tensorflow-great-barrier-reef/analysis-review.json"
uv run python "$s/analyze_reef.py" --verify --historical @runs --export-id final --output "competitions/076-tensorflow-great-barrier-reef/analysis-final.json"
```

旧版の分析は当時のコミット `c0db684` のソース指紋を照合する。レビュー版の分析は現在のソース、画素監査、サンプル入力 3 件の指紋を記録する。
