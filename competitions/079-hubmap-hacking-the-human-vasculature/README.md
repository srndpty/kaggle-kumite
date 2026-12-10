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

## 進捗

- [x] P0. ダミー提出の採点
- [x] P1. ラベル付きタイルでの EDA、重複・座標監査
- [x] P2. スライド分割と Quality Gate v3 の事前確定
- [x] P3. Baseline CV
- [ ] P4. 事前仮説の比較実験
- [ ] P5–P6. 上位解法の調査と追加検証
- [ ] P7–P8. 最終提出、エラー分析、報告書と知見カード
