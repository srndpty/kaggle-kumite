# #079 HuBMAP - Hacking the Human Vasculature

深さは Standard。腎臓の PAS 染色組織画像から、微小血管のインスタンスを検出する。[公式ページ](https://www.kaggle.com/competitions/hubmap-hacking-the-human-vasculature)

## P0 提出経路

2026-12-10 に非公開 Notebook `kumite-079-p0-dummy` の版 2 を Code Competition に提出した。提出名は `Kumite 079 P0 dummy v2`。各テスト TIFF の ID と寸法を読み、公式サンプルのマスクを各タイルに再利用した。Kaggle CLI の提出一覧で COMPLETE、Public 0.000、Private 0.000 を確認した。

評価は単一クラスの Open Images AP。元解像度のマスク IoU 閾値は 0.60。

## P1–P2 実験設計

公式メタデータ上の Dataset 1 はスライド 1 の 270 タイルとスライド 2 の 152 タイルから成る。片方のスライド全体を検証にする 2-fold を使う。Dataset 2 を加える場合も、同じ検証スライドに由来するタイルは学習に含めない。採点対象は検証側 Dataset 1 の `blood_vessel` インスタンス。

| 検証スライド | 血管 | unsure | 血管面積の中央値 |
| --- | ---: | ---: | ---: |
| 1 | 1,182 | 489 | 2,403.5 px² |
| 2 | 2,316 | 383 | 694 px² |

アノテーションのある 1,633 タイルで、同一スライド・同一座標の重複は 0 件、RGB にデコードした画素配列の完全一致は 0 件だった。近接タイルの情報が混ざらないように元スライド全体で分ける。スライド 2 では血管が小さく密なため、全体 AP とスライド別 AP の両方を見る。

| レシピ | 基準からの変更 | 事前仮説 |
| --- | --- | --- |
| E00 | COCO 初期化 Mask R-CNN、384 px、Dataset 1 | 比較基準 |
| E01 | 512 px | 細い血管の見逃しが減る |
| E02 | 学習側の Dataset 2 を追加 | 追加アノテーションで AP が上がる |
| E03 | 学習時の水平反転を追加 | スライド間の AP の差が縮まる |

全候補で seed 42、同一分割と更新ステップ数を使う。候補順は `selection.toml` に固定し、AP が完全に同点ならその順を優先する。

初回 `E00` はバッチ正規化の epsilon を 0 にした実装で非有限損失を検出した。Torchvision の既定 epsilon に統一した `E00-r2` は分割検査の証跡と入力ハッシュの結び付けが不足し、公開時に拒否された。証跡を修正した `E00-r3` から CV を公開した。各 fold はバッチ 2 で 300 ステップ学習する。

## 再現手順

CUDA 環境と Torchvision の COCO 初期重みを使う。初期重みは Torch のチェックポイントディレクトリに置く。実行前にコード内の固定 SHA-256 と照合される。[初期重み](https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth)

```powershell
dev download 79
$s = "competitions/079-hubmap-hacking-the-human-vasculature/src"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
uv run python "$s/experiment.py" audit
uv run python "$s/experiment.py" cv --recipe E00 --attempt r3
uv run python "$s/experiment.py" cv --recipe E01
uv run python "$s/experiment.py" cv --recipe E02
uv run python "$s/experiment.py" cv --recipe E03
uv run python "$s/experiment.py" select
```

## P5–P6 上位解法と比較

1 位は RTMDet を使い、学習時にマスクを回転させてから外接矩形を計算し直した。2 位は複数モデルの予測を統合し、画素とインスタンスの支持数を使って候補を絞った。今回は 1 位の回転拡張を既存の Mask R-CNN に移す。[1 位本人の writeup](https://www.kaggle.com/competitions/hubmap-hacking-the-human-vasculature/writeups/tascj-1st-place-solution) · [2 位チームの writeup](https://www.kaggle.com/competitions/hubmap-hacking-the-human-vasculature/writeups/ql-2nd-place-solution)

`S00` は P4 のプール AP 最大だった `E02` を再学習する。`S01` は学習時の 0・90・180・270 度回転だけを加え、画像とマスクを同じ角度で回し、外接矩形を再計算する。回転用の乱数を別にして、タイルを抽出する順序は共通にする。

```powershell
uv run python "$s/experiment.py" cv --phase p6 --recipe S00
uv run python "$s/experiment.py" cv --phase p6 --recipe S01
uv run python "$s/experiment.py" select --phase p6
```

## 最終提出の再現

以下は歴史的実行 `F01` の手順。対応するソースはコミット `f8e01bf` に保存している。

P6 の選定後、`uv run python "$s/export_vessels.py" <Kaggleユーザー名> --run-id F01 --kaggle-cpu` で最終モデルを書き出す。CV では比較のため各 fold の更新回数を 300 に固定した。最終学習では選定された Dataset 1・2 の 1,633 タイルを少なくとも一巡するよう、バッチ 2 で 817 回更新する。学習は CUDA、提出時の推論は CPU で行う。学習条件と重みのハッシュは `training.json` に記録する。

F01 の出力先は `outputs/exports/outputs/runs/F01/`。重みを非公開 Dataset に登録してから、同じ出力先のスクリプトとメタデータで非公開 Notebook を実行する。公開サンプルを検査し、実行完了した版を `Kumite 079 F01 final` として提出する。

F01 の版 1 は採点完了。Public AP は **0.316**、Private AP は **0.248**。比較結果とサイズ別エラーは [レポート](report.md) にまとめた。

```powershell
uv run python "$s/analyze_vessels.py" S00 --export-id F01 --late-csv "competitions/079-hubmap-hacking-the-human-vasculature/outputs/late-F01.csv" --output "competitions/079-hubmap-hacking-the-human-vasculature/outputs/analysis-recheck.json"
```

### 予備提出の経緯

P6 の保存 OOF から選定を確定してから `uv run python "$s/export_vessels.py" <Kaggleユーザー名> --run-id F00-r2` を実行する。出力先は `outputs/exports/outputs/runs/F00-r2/`。初回 `F00` は再読込検査の対象に提出スクリプトのハッシュを含めていなかったため公開時に拒否され、証跡を修正して `F00-r2` を公開した。

`vessels.pt` と `dataset-metadata.json` をまとめて非公開 Kaggle Dataset に登録する。続いて `submission.py` と `kernel-metadata.json` をまとめて非公開 Kaggle Notebook として登録する。公開サンプル CSV を検査し、実行が完了した版を指定して `kaggle competitions submit hubmap-hacking-the-human-vasculature -k <Notebook ID> -v <版> -f submission.csv -m 'Kumite 079 F00-r2 final'` で採点する。

GPU 実行が待機列にとどまる場合は、`uv run python "$s/export_vessels.py" <Kaggleユーザー名> --run-id F00-cpu --cpu-from F00-r2` で CPU 版を別に検証できる。この操作は選定と元 export を再照合し、同じ SHA-256 の重みを再利用する。CPU 版の Notebook は元の非公開 Dataset に接続する。

## 進捗

- [x] P0. ダミー提出の採点
- [x] P1. ラベル付きタイルでの EDA、重複・座標監査
- [x] P2. スライド分割と Quality Gate v3 の事前確定
- [x] P3. Baseline CV
- [x] P4. 事前仮説の比較実験
- [x] P5. 上位解法を2件調査
- [x] P6. 回転拡張の追加検証
- [x] P7–P8. 最終提出、エラー分析、報告書と知見カード
- [x] 全リポジトリの `dev check`。[PR #111 の全体CI](https://github.com/srndpty/kaggle-kumite/actions/runs/52056227157/job/160958566832) で #079・#092 を含めて通過した。[保留解除の根拠](report.md#全体検査の確認)

## 歴史的実行の再現

保存済みの CV・選定・F01 はコミット `f8e01bf` 時点のレシピとソース指紋に対応する。正規の Quality Gate は export 時に新しい CV 証跡と実行ソースの一致を要求する。レビュー後のソースで新たに学習や export を行う場合は、事前計画と run ID を更新してそのソースで CV を確定する。旧証跡の再採点・監査には保存済みデータと成果物を使う。

レビュー後のデータ・独立採点の監査は `uv run python "$s/review_audit.py" <新規 JSON 出力先>` で再実行できる。Kaggle の提出照合は `review_submission.py <取得済みの Notebook・Dataset・SDK 応答のディレクトリ> <新規 JSON 出力先>` で行う。取得ファイルに加え、独立プロセスで再生した `isolated.csv` が必要。
