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

## P6 水平反転の比較

| Run | 推論 | OOF ROC AUC | AP | Log loss |
|---|---|---:|---:|---:|
| S00 | 元画像 | 0.861592 | 0.162560 | 0.103073 |
| S01 | 元画像と水平反転の等重み平均 | 0.867003 | 0.166372 | 0.100016 |

S00 の OOF は E03 と全要素一致した。S01 の AUC 差は +0.005410 で、患者・重複グループ単位のペア bootstrap 95%区間は [0.001779, 0.009330]。保存 OOF の再採点で許容差0.001を超えた S01 を選定した。1回の固定分割での比較で、別 seed と別データでの再現は未検証。

## P7 最終評価とエラー分析

S01 の設定で訓練全33,126件を再学習した。選定記録を参照した F00 の export が検証された後、10,982件の CSV を2026-12-03に提出した。Late Submission は **Public 0.8923、Private 0.8650**。Private は選定 OOF より0.0020低かった。学習量と評価集合が異なるため、外部スコアを水平反転単独の効果の測定には使っていない。初回の公式疎通は定数提出で行い、実モデル提出は選定済みの F00 に限定した。

OOF 確率0.5を診断閾値にした場合、陽性584件中380件を見逃し、陰性32,542件中855件を陽性と判定した。下肢は陽性124件中97件、体幹は257件中159件を見逃した。患者当たり画像数1〜5枚では162陽性中96件、21枚以上では178陽性中134件の見逃しがあった。身体部位・画像数ごとの陽性数と構成が異なるため、群間差は記述的な診断として扱う。

陽性重みだけを変えた E03 は E00 に対して AUC が +0.023337、グループ単位のペア bootstrap 95%区間は [0.011772, 0.035168]。AP は0.149579から0.162560に上がり、log loss は0.083538から0.103073に悪化した。#069 の知見カード K058 は陰性抽出の比較であり、今回の重み付けの観測は順位と確率を分けて扱う K014 に追記した。[K014](../../knowledge/K014-ranking-vs-probabilities.md) · [K058](../../knowledge/K058-negative-subsampling-for-rare-positives.md)

## P8 再現用の証跡

- 分割と重複監査は [固定分割](outputs/patient-duplicate-v1.csv)・[目視対象](outputs/duplicate-review/pairs.csv) に保存した。
- 実験は [実験ログ](experiments.jsonl)、選定は [P4](outputs/selection.json) と [P6](outputs/selection-p6.json)、最終評価は [Kaggle の採点一覧](outputs/kaggle-submissions-final.csv) に保存した。
- F00 の提出ファイル SHA-256 は 1e698bc95562eb92037fe1feb3c3ec292898b2e443b0a90651ae101eddacdbba。保存した [export 証跡](outputs/exports/outputs/runs/F00/export_evidence.json) から、提出ファイル・採用重み・選定記録と CV の依存成果物を照合できる。
- D に保持した公式 ZIP の SHA-256 は訓練 22fd8c88daf3b1f34d821230f5c6c11cbd0d3dff3c51718fe541c53b3fe5552f、テスト 14bfd32c049e5009fa3c227ad27cde1ccd39446edd47e1b52c286677f5796740。
- ZIP の目録と公式 CSV を再照合し、F00 の export 証跡を再検証した後、C で展開した JPEG 約33.3 GB と候補抽出の作業ファイルを整理した。分割・OOF・CV 重み・最終重み・選定・提出証跡を保持した。
