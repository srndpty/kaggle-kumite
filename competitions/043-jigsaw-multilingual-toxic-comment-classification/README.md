# #043 Jigsaw Multilingual Toxic Comment Classification

深さは Standard。英語から他言語への毒性分類の転移を、公式の開発集合で比較する。分岐元は c261b24、作業ブランチは codex/comp-043-jigsaw-multilingual-toxic-comment-classification。

## P0〜P2 評価とデータ

2026-12-03 に [定数 Notebook](https://www.kaggle.com/code/shion5/kumite-043-dummy) で Kaggle の採点を確認した。ROC AUC は Public 0.5000、Private 0.5000。提出は id,toxic。公式テストラベルは D の原本側に隔離し、学習・選定の入力に含めない。[公式データ](https://www.kaggle.com/c/jigsaw-multilingual-toxic-comment-classification/data)

公式生 CSV 6本の取得サイズは計約360.3 MB。原本は D:/KaggleKumiteStorage/043-jigsaw-multilingual-toxic-comment-classification、非テストラベルの展開は C の data に行った。生 CSV 6本の公式一覧は計約0.99 GB。モデル・中間物を含め D 2 GB、C 33 GB の予算を使う。

英語 Wikipedia は223,549件、Civil Comments は1,902,194件。Civil Comments の連続ラベルは0.5以上を陽性とする。開発は es 2,500、it 2,500、tr 3,000件。テストは es、it、tr、fr、pt、ru の63,812件。正規化本文の完全一致と、順方向・逆方向の辞書順で近い長文候補を照合した。近似チェックの Civil Comments は各クラス最大10万件の候補プール。テストと同一グループまたは空の開発行354件を除き、7,646件を使用した。公式テストは全行保持した。この近似検索の再現率は未計測。

seed 42 の lang-text-group-v1 は本文グループを固定し、言語×ラベルで層化した3分割。全 fold に3言語それぞれの陽性と陰性がある。128トークンを超えた開発コメントは es 398件、it 436件、tr 671件だった。原本・整形済み行順・分割・サンプル選択とキャッシュをマニフェストで照合する。XLM-R は e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 を固定した。

## P3〜P4 事前登録

| Run | 構成 | 事前仮説 |
|---|---|---|
| E00 | 英語 Wikipedia 10万件、凍結 XLM-R、平均埋め込みと L2 ロジスティック回帰 | 比較基準 |
| E01 | 同じ英語で文字3–5 gram TF-IDF とロジスティック回帰 | 表記を共有する言語では識別できるが、全体 AUC は E00 より低い |
| E02 | 英語の半分を Civil Comments に置換し、件数と陽性数を固定 | 一部言語は改善しうるが、全体の差は小さい |
| E03 | E00 に外側学習 fold の対象言語ラベルを追加、両ドメインの重み総和は1:1 | 全体 AUC は上がるが言語別の効果は異なる |

全体 OOF ROC AUC を主指標とし、実質同点幅0.001、優先順は E01、E00、E02、E03。P6 は P4 選定対照を優先する。
