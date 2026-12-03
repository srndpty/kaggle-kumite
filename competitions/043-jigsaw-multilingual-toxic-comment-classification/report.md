# #043 の実験報告

実験設計と P0 の採点疎通は [README](README.md) に記録した。

## P3–P4 固定3分割の結果

| Run | OOF ROC AUC | E00との差 |
|---|---:|---:|
| E00 凍結 XLM-R、英語 Wikipedia | 0.893942 | 0 |
| E01 文字 TF-IDF | 0.706107 | −0.187834 |
| E02 英語ソースの半分を Civil Comments に交換 | 0.897420 | +0.003479 |
| E03 外側学習 fold の対象言語ラベルで適応 | 0.908150 | +0.014209 |

保存 OOF の再採点で E03 を選定した。埋め込み分類器で LBFGS の上限300反復到達を観測したため、結果は固定した反復予算での比較として扱う。

## P5 上位解法

- 1位の公開実装には、Transformer 系と FastText を使った BiGRU などの異なる分類器がある。[本人の公開コード](https://github.com/leecming82/jigsaw-multilingual)
- 3位は複数の翻訳コーパスから XLM-R のマスク言語モデルを追加学習し、単言語モデルなどと組み合わせた。原文を重くした翻訳ビューの平均も実装している。[本人の公開コードと概要](https://github.com/moizsaifee/kaggle-jigsaw-multilingual-toxic-comment-classification-3rd-place-solution)
- 10位は原言語の予測を重くする8:2の混合を報告している。[本人の writeup](https://www.kaggle.com/competitions/jigsaw-multilingual-toxic-comment-classification/writeups/up-10th-place-solution)

## P6 事前登録

事前に固定した同じ3分割で、S00 は P4 勝者 E03、S01 は E03 80% と最良の英語ラベルのみの候補 E02 20% の確率平均とする。少量の対象言語ラベルへの依存を弱め、順位が改善する可能性を検証する。P4 の OOF を再利用し、P4 の選定・学習契約と両 OOF の指紋を照合する。同点幅0.001以内は S00 を選ぶ。
