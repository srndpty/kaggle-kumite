# #051 Feedback Prize – Evaluating Student Writing

## データと評価

公式 ZIP 33,952,179 バイトと展開対象 104,416,035 バイトを使用した。15,594 作文のうち、単語区間が重なる注釈を含む1,015作文を BIO 学習・内部評価から除外した。除外 ID と理由は再現時に `outputs/eda.json` へ保存する。文字オフセット比較では、空白で区切った語の先頭・末尾と異なる注釈が82,172件あった。この件数は除外作文の検査途中に観測した差も含む。正解は有効な公式単語番号とした。

評価対象は14,579作文。本文正規化で見つかった重複は1件で、グループ内を同じ fold に置いた。固定３ fold は4,860・4,859・4,860作文。文書長の中央値は382語、90パーセンタイルは685語。区間長は中央値28語、90パーセンタイル99語。最多クラスを使った層化ラベルには1作文だけのクラスがあり、層化は近似になる。

| クラス | 区間数 |
|---|---:|
| Claim | 46,478 |
| Concluding Statement | 12,601 |
| Counterclaim | 5,338 |
| Evidence | 42,379 |
| Lead | 8,692 |
| Position | 14,399 |
| Rebuttal | 3,986 |

内部評価は区間競合のある作文を除いた範囲。未知の著者・課題への汎化は未検証。

本文と注釈の SHA-256 集約値は `9d0ed86355f96dbc3a3cbf344e51b2726e86a168216ce32d5e379ca4e7cbbe56`。

## P4 実測と P5 調査

| P4 Run | OOF macro F1 |
|---|---:|
| E00 | 0.030258 |
| E01 | 0.008357 |
| E02 | 0.033848 |
| E03 | 0.096877 |

- ２位は区間予測を融合し、作文ごとに Lead、Position、Concluding Statement を最大１つに制限するなどの後処理を行った。[２位チーム本人の解説](https://www.kaggle.com/competitions/feedback-prize-2021/writeups/feedforward-2nd-place-weighted-box-fusion-and-post)
- ３位は開始スコアとクラス別長さで候補区間を生成し、GBDT で区間を評価した。[３位チーム本人の解説](https://www.kaggle.com/competitions/feedback-prize-2021/writeups/bestoverfitting-3rd-place-solution-w-code-and-note)

## P6 事前計画

E04 は２位の談話種別ルールのうち、Lead・Position・Concluding Statement の出現数を作文ごとに最大１区間にする変更を E00 に適用する。同じクラスの候補が複数あれば各語の BIO 生スコアの平均が最大の区間を残し、同率は先に出現した区間を残す。他クラスと区間境界はそのまま。重複出力が多いクラスで適合率の改善を見込む。E01 と E04 は E00-final の同じ重みを検証して使う。
