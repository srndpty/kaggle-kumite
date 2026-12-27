# Phase 2A　残り2枠の再開判定と差し替え案

2026-12-27 JST。分岐元は `origin/main` の `66bff55`、作業ブランチは `chore/remaining-competition-selection`。
**#018 は Mercari、#061 は Statoil を推奨する。** 両方とも参加済みで、公式の学習・テスト・提出見本を全件読み取れた。公式採点はどちらも未確認。
現行[カタログ](../catalog/kaggle100_catalog.csv)の100 slug と重複しない。選定時点ではカタログ、進捗、旧 P0 記録に変更なし。実験済み98件、完了95件のまま。

## 再開判定

Kaggle CLI 2.2.6 の認証済みアカウントで両方とも参加済みを確認した。2026-11-23 の記録と今回の観測は一致した。

| 枠 | 公式データを再確認した結果 | 判断 |
|---|---|---|
| [#018 2019 Data Science Bowl](https://www.kaggle.com/competitions/data-science-bowl-2019/data) | 一覧0件。一括取得と train.csv、train_labels.csv、test.csv、sample_submission.csv の個別取得がすべて HTTP 404 | イベント・正解・評価入力が揃わず再開困難。[旧記録](../competitions/018-data-science-bowl-2019/README.md)の #010 はすでに実験済み。 |
| [#061 Planet](https://www.kaggle.com/competitions/planet-understanding-the-amazon-from-space/data) | 一括 ZIP の CRC 検査に成功。一覧・ZIP とも CSV 3件と TIFF 用 torrent 2件のみ。学習40,479 ID・17タグ、提出見本61,191 ID、対応表20,522行。JPEG 0件。train-jpg.tar.7z、test-jpg.tar.7z、test-jpg-additional.tar.7z は各404 | ラベルと画像の対応を確認できず、公式 JPEG を使う計画は再開困難。[旧記録](../competitions/061-planet-understanding-the-amazon-from-space/README.md)の定数提出は採点済み。#059 はすでに実験済み。 |

今回の障害は容量不足ではなく、公式 CLI で必要な原本が見つからないこと。Notebook で縮小する対象も一覧にない。Notebook 内だけの配布や恒久的な配布停止までは確認していない。TIFF の P2P 取得や第三者の再配布は試していない。

## 候補比較

以下はすべて終了済みの賞金付き Featured。金額は開催時の米ドル。計算量は計画上の目安。規約未承諾の可能性がある403はアクセス待ちとして扱う。

| 枠・候補 | 終了・賞金 | 公式データと評価経路 | 比較する原理・計算量・リスク |
|---|---|---|---|
| A **[Mercari](https://www.kaggle.com/competitions/mercari-price-suggestion-challenge/data)** | 2018-02-21・10万 | 全5ファイル取得。RMSLE、Notebook 限定 | 同じ疎な価格回帰で符号付きハッシュの衝突を検証。CPU・M。Stage 2 の現行採点環境が不確実。 |
| A [Prudential](https://www.kaggle.com/competitions/prudential-life-insurance-assessment/data) | 2016-02-15・3万 | 3ファイル掲載、一括403・未参加。QWK、ファイル提出 | 順序を保つ累積リンクと通常の多クラス分類を比較。CPU・S。元の順序分類を維持できるが規約確認が必要。 |
| A [Predict Student Performance](https://www.kaggle.com/competitions/predict-student-performance-from-game-play/data) | 2023-06-28・5.5万 | train_labels.csv が403・未参加。Macro F1、Notebook 限定 | ゲームの累積履歴と直近区間を比較。CPU・M。教育ドメインを維持。#017 と履歴集約が近く、段階別推論環境にも依存。 |
| E **[Statoil/C-CORE](https://www.kaggle.com/competitions/statoil-iceberg-classifier-challenge/data)** | 2018-01-23・5万 | 全3ファイル取得。Log Loss、ファイル提出 | 衛星レーダー2バンドの差と入射角の追加効果を分離。小型 CNN・S。少数標本と入射角欠損に注意。 |
| E [Camera Model Identification](https://www.kaggle.com/competitions/sp-society-camera-model-identification/data) | 2018-02-08・2.5万 | 参加済み。提出見本取得、画像全量は未検証。Weighted Categorization Accuracy、ファイル提出 | RGB と高周波残差で撮影機種を識別。GPU・M。加工有無による性能差と同一画像の切り出し混入を要検査。 |

## 推奨する実験の焦点

### #018　Mercari Price Suggestion Challenge

ゲームの順序分類から、商品属性と自由記述を使う価格回帰へ変更する。表形式・ビジネス予測の枠を維持する。
[#051](../competitions/051-feedback-prize-2021/src/sequence.py) は符号なし FeatureHasher を使用済み。[K016](../knowledge/K016-character-features-in-text.md) は文字特徴、[K054](../knowledge/K054-field-specific-text-features.md) は入力欄の区別を扱う。
今回は同じトークン・属性・正則化・分割で、符号の有無とハッシュ次元の大小を2×2で比較する。次元を絞るほど符号の有無で RMSLE の差が広がるかを調べる。疎行列のまま処理し、テストは分割推論する。

- 学習1,482,535行、train_id は一意。価格は全件有限、最小0、ゼロ874件。ゼロ価格の扱いと類似出品の分割を P2 までに固定する。
- 通常テスト693,359行、Stage 2 は3,460,725行。それぞれ test_id が一意で対応する提出見本と順序まで一致。両ステージを合算しない。
- P0 で現行 Notebook の入力と採点対象ステージを確認する。過去の2段階開催のため、配布されたテストだけで現行の採点可否は判断しない。

### #061　Statoil/C-CORE Iceberg Classifier Challenge

衛星画像の枠を維持し、多ラベルの F2 閾値から氷山の二値確率推定に変更する。
[K102](../knowledge/K102-stroke-order-as-image-channels.md) の描画順チャネルとは異なる物理観測を扱う。2バンドを基準に、バンド差の明示と入射角情報の有無を2×2で比較する。差は入力から計算可能なので、同じ幅のモデルで表現の効果を測る。入射角のみの対照も置く。

- 学習1,604件、陽性753件、テスト8,424件。各集合で ID は一意、テストと提出見本の ID 順は一致。全件で両バンドが各5,625要素、75×75 に復元でき、float32 で全画素が有限。
- 入射角の `na` は学習133件、テスト0件。重複・近似重複を調べ、補完値は学習 fold 内で決める。角度欠損の有無別にも診断する。
- P0 で公式サンプルと同順の定数確率 CSV の採点を確認する。

両枠とも Standard を提案する。外部採点不能時は理由を記録し、選定から隔離した holdout とローカル提出再生で代替する。公式採点率には含めない。上位解法は未調査。候補選定段階で提出・学習は行っていない。

## 再確認方法と承認後の作業

公式 CLI の `kaggle competitions list -s <検索語> -v` と公式 Python API の `evaluation_metric`、`is_kernels_submissions_only` を照合した。ファイル一覧は `kaggle competitions files <slug> -v`、取得は `kaggle competitions download <slug> -p <保存先>`、個別指定は `-f <ファイル名>`。7z を展開して TSV・CSV を読み、JSON の各バンドを検査した。以下は取得時の圧縮ファイルのローカル観測 SHA-256。

| 枠 | ファイル | SHA-256 |
|---|---|---|
| Planet | 一括 ZIP | `47d94227bb9e527951078f5b976a6b97d0e423d78b2153ae09f8627902323f3a` |
| Mercari | train.tsv.7z | `7eda9f14751d48447cf7caf5e8de04388124b2cbe9e00dd8fad5164d2fd0aa2e` |
| Mercari | test.tsv.7z | `9e6e00bafde9e619aa74355a859c8515c8026946db7dac53da35e9124c102ba6` |
| Mercari | sample_submission.csv.7z | `124c427bfc23a9b6e1b1795bd80d66fa66d3d719bc80c1e7b89e9e5b919a9ddc` |
| Mercari | test_stg2.tsv.zip | `098ffcac5a51d56777ac04ccf50950be6d641ba7298423dc24dc1d5dc971f425` |
| Mercari | sample_submission_stg2.csv.zip | `886055770cc0edc1b2a714126b98e1f0ec5f64189134918a0e9b7c98fc0ae5eb` |
| Statoil | train.json.7z | `990c8c1ffe4f54208eed042264056d03501ba1ff081ba3279efe3d5a9a4ba06d` |
| Statoil | test.json.7z | `5ff4b958eeaee8d949ad1aa06985a9acddeeae6e28a2a32bd93e6886b0d1e01f` |
| Statoil | sample_submission.csv.7z | `4db3036e75cb681700b35bc8f3d5163c8c885d4cdf6fd9b31a7b9108e35c08c3` |

2026-12-27 に両枠の差し替えを承認。カタログ両形式と進捗は Phase 2B で2枠同時に更新し、#061 の実装は Phase 2C に残す。各着手時の最新 `origin/main` から `feature/comp-018-mercari-price-suggestion-challenge`、`feature/comp-061-statoil-iceberg-classifier-challenge` を順に作る。各枠で旧ディレクトリを保存し、新しい slug で実装する。番号と slug の組で集計し、旧枠の二重計上と旧契約の改変を検査する。新規は Quality Gate v3 とし、それぞれ P2 レビューで学習前に停止する。
