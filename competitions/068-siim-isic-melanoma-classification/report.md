# #068 SIIM-ISIC Melanoma Classification の進捗

ダミー提出は Public 0.5000、Private 0.5000 で採点された。公式訓練 CSV には33,126画像と584陽性があり、訓練とテストに共通する患者 ID は0件だった。公式 JPEG を取得し、患者と重複集合で層化した5分割を確定した。取得経路、事前仮説、分割条件は [README](README.md) に記録した。

## P3–P4 事前登録した候補の比較

| Run | 構成 | OOF ROC AUC | E00 差 |
|---|---|---:|---:|
| E00 | 画像のみ | 0.838256 | 0 |
| E01 | メタデータのみ | 0.677288 | −0.160968 |
| E02 | 画像とメタデータの融合 | 0.855601 | +0.017345 |
| E03 | 画像のみ、陽性重み5倍 | 0.861592 | +0.023337 |

陽性・陰性の年齢中央値はそれぞれ60歳・50歳で、患者当たり画像数の中央値は12枚だった。患者・重複グループ単位のペア bootstrap 2,000回で、E02 の E00 比 AUC 差の95%区間は [0.007468, 0.027858]。P4 は保存 OOF の再採点で E03 を選んだ。融合と陽性重みの組み合わせは今回の候補に含めていない。

## P5 上位解法

- 1位は過年度データを含め、解像度やバックボーンの異なる画像モデルを組み合わせた。一部のモデルにはメタデータを加え、公開推論コードは変換ビューを平均する。[本人の writeup](https://www.kaggle.com/competitions/siim-isic-melanoma-classification/writeups/all-data-are-ext-1st-place-solution) · [本人の公開コード](https://github.com/haqishen/SIIM-ISIC-Melanoma-Classification-1st-Place-Solution/blob/master/predict.py)
- 3位は複数解像度の画像モデルと独立した軽量メタデータモデルを組み合わせた。メタデータを推論時にスコアとして合成する構成で、E02 の特徴融合と比較できる設計だった。[本人の公開コードと概要](https://github.com/Masdevallia/3rd-place-kaggle-siim-isic-melanoma-classification)

## P6 事前登録

E03 の学習済み fold 重みを共通入力にする。S00 は元画像のみで再推論し、S01 は元画像と水平反転の確率を等重みで平均する。水平反転への依存を弱めて AUC が改善することを予想する。両候補を同じ新規の選定計画で記録し、許容差0.001以内では S00 を優先する。
