# #035 WSDM – KKBox’s Music Recommendation Challenge

深さは **Standard**。初回観測から１か月以内に同じユーザーが同じ楽曲を再生する確率を予測する。主指標は ROC-AUC。 [Kaggle 公式概要](https://www.kaggle.com/competitions/kkbox-music-recommendation-challenge/overview) · [主催者の仕様](https://sdlinpaper.csie.ntu.edu.tw/publications/Conference/Music%20Recommendation%20and%20Churn%20Prediction..pdf)

作業ブランチは `codex/comp-035-kkbox-music-recommendation-challenge`。分岐元は #036 をマージ済みの `origin/main`（`ff0498a`）。

## P0–P2　採点と固定分割

- 公式 `train`、`test`、`songs`、`sample_submission` の４アーカイブは計 256,619,109 バイト。作業ドライブの空き約224 GBを確認して取得した。配布ファイルはコンペの `data/` に展開する。
- 定数 0.5 の `#035 P0 constant probability` は Public・Private ともに 0.50000。
- train は 7,377,418 行、test は 2,556,790 行。train の陽性率は 50.35%。全 train 行でユーザー・楽曲ペアは一意。再生経路の欠損はタブ 18,371 行、画面 414,804 行、経路種別 21,539 行。
- train のユーザーは 30,755 件、楽曲は 359,966 件。出現件数の中央値／95%点はユーザー 128／831、楽曲 2／49。test で train 未出現のユーザーを含む行は 184,018、未出現の楽曲を含む行は 320,125。
- `pair-group-v1` は seed 42 のラベル層化３ fold。同一ペアを分割せず、一意の場合は通常の層化分割と等価。異なるペア間でユーザーや楽曲は共有される。行順は時刻に使わない。公式 test との時間差は Late Submission で評価する。

## P3–P4　事前登録

E00 は３つの再生経路カテゴリ、曲長、言語、ジャンル数。CPU LightGBM の設定は binary objective、300 rounds、learning rate 0.05、31 leaves、seed 42。生 ID は集約にだけ使う。

| Run | E00 への追加 | 仮説 |
|---|---|---|
| E01 | 学習内のユーザー出現件数 | 活動量が再聴取の順位を補う |
| E02 | 学習内の楽曲出現件数 | 人気が再聴取の順位を補う |
| E03 | ユーザーごとの同一経路利用比率 | 普段使う経路が再聴取の順位を補う |

集約・カテゴリ辞書には学習 fold の行だけを使う。学習行を変換するときは同じユーザー・楽曲ペアの全行を集約から除く。未出現キーは件数０、分母０の比率は欠損。AUC が最良値から 0.001 以内であれば E00、E01、E02、E03、P6 候補の順に採用する。
