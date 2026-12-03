# #068 SIIM-ISIC Melanoma Classification

- 深さは Standard。患者をまたいだ皮膚鏡画像の悪性度分類で、画像にメタデータを加える効果を比較する。
- 分岐元は origin/main の 25e52bc。作業ブランチは codex/comp-068-siim-isic-melanoma-classification。
- 評価は画像単位 ROC AUC。提出は image_name,target の CSV。[Kaggle 公式ページ](https://www.kaggle.com/competitions/siim-isic-melanoma-classification)

## P0 採点疎通とデータ取得

2026-12-03 に公式サンプルと同順の10,982行、確率0.5のダミーを提出した。Kaggle の採点は COMPLETE、Public と Private はともに 0.5000。公式の train.csv、test.csv、sample_submission.csv と ISIC の重複一覧を取得した。Kaggle CLI が train.csv を ZIP として返したため、内部の同名 CSV を取り出した。

Kaggle 一括 ZIP の応答待ちを受け、共同主催者 ISIC の JPEG 専用 ZIP に取得元を変更した。HEAD の Content-Length は訓練 24,707,698,022 バイト、テスト 7,201,949,446 バイト。合計約31.9 GB の ZIP を D:/KaggleKumiteStorage/068-siim-isic-melanoma-classification に保存し、C の data/jpeg に展開する。展開上限120 GB、作業用20 GBを合わせた予算は約172 GB。取得時点で C 約674 GB、D 約563 GB の空きがあった。展開対象の実容量は ZIP の目録から確定する。[ISIC 公式配布](https://challenge.isic-archive.com/data/#2020)

一括取得と単一接続での再開が停滞したため、地域別 S3 エンドポイントで64 MiBずつ応答範囲を照合して取得した。ZIP 2本の実測は31,909,647,468バイト、展開後は33,252,541,670バイト。公式 CSV と訓練33,126件、テスト10,982件の JPEG ID が全件一致した。

## P1 CSV の確認と事前仮説

| 対象 | 画像数 | 患者数 | 陽性数 | 性別欠損 | 年齢欠損 | 部位欠損 |
|---|---:|---:|---:|---:|---:|---:|
| train | 33,126 | 2,056 | 584 | 65 | 68 | 527 |
| test | 10,982 | 690 | — | 0 | 0 | 351 |

訓練の陽性率は1.76%。公式 CSV 上で train/test の患者 ID の重なりは0件。テストの画像 ID は提出サンプルと同順で全件一致した。入力候補は JPEG、age_approx、sex、anatom_site_general_challenge。diagnosis と benign_malignant はラベル由来のため除外する。

| Run | 構成 | 事前仮説 |
|---|---|---|
| E00 | EfficientNet-B0、224 px、無重み BCE | 比較基準 |
| E01 | メタデータのみのロジスティック回帰 | 単独でも識別できるが画像単独より AUC は低い |
| E02 | E00 の分類ヘッドにメタデータを追加 | 年齢・性別・部位が画像を補い AUC が上がる |
| E03 | E00 の BCE の陽性重みを5倍 | 陽性順位が上がる一方で log loss は悪化しうる |

## P2 分割の確定

JPEG ZIP が揃ったら、コンペの src/prepare_data.py に訓練・テスト ZIP を順に渡して目録を検査する。Kaggle の画像 ID と JPEG の過不足を照合した後、同じコマンドに --extract を付けて展開する。src/duplicate_candidates.py で dHash のハミング距離4以下、16×16 RGB の平均絶対差2.5以下、中央8×8の平均絶対差3.5以下を列挙し、目視で確認した近似重複を image_a,image_b の CSV にまとめ、src/create_split.py にその CSV と分割出力先を渡す。公式重複一覧と画像バイトの SHA-256 一致を結合し、同一患者と重複の連結成分を保つ seed 42 の層化グループ5分割を作る。重複集合内でラベルが矛盾した対象行の fold は -1 とする。

dHash 単独では背景や病変位置が似ただけの候補が232万組に達した。RGB の照合を追加した439組には公式重複425組がすべて含まれた。既知の連結成分をまたいだ2組は並べて目視し、追加で統合する組は0件だった。全訓練 JPEG の SHA-256 を併用して確定した分割は2,056グループ、除外0件。検証 fold の陽性数は順に116、117、117、117、117件。分割 CSV の SHA-256 は ab6f0b291928e0001004948bc9595edc19b7e320d0a5982247ccd1fbccd3e6e0。分割バージョンは patient-duplicate-v1。全体 OOF ROC AUC の同点幅は0.001で、P4 の優先順は E01、E00、E02、E03。比較前に [P4 選定計画](selection.toml) を登録した。

## 進捗

- [x] ダミー提出の採点疎通、公式 CSV の取得と初期 EDA
- [x] 公式 JPEG の取得、画像 ID の照合、重複監査と分割確定
- [x] P3–P4 の学習、CV 証跡と仮説検証
- [x] P5–P6 の上位解法調査と再現
- [x] P7–P8 の選定、最終評価、知見の保存


## 学習・選定・export の入口

復元した全 JPEG と固定分割を用意したら、リポジトリルートから competitions/068-siim-isic-melanoma-classification/src/experiment.py を uv run python で実行する。位置引数は cv、select、export。cv --run E00 から各候補を実行し、select で再採点した証跡を確定する。export --run F00 は同じ証跡を検証して全量学習し、検査済みの submission.csv を公開する。既定の設定は selection.toml、分割は outputs/patient-duplicate-v1.csv、選定記録は outputs/selection.json。

画像モデルは3 epoch、batch size 32、AdamW 学習率0.0001で固定した。年齢の中央値補完・標準化とカテゴリの補完・符号化は各学習 fold の中で適合する。合成 JPEG によるメタデータ候補の CV・選定・export と、公式訓練 JPEG 1枚を使った画像の前処理、CUDA での融合モデル学習、重み保存と推論を確認した。


固定分割の OOF は src/analyze.py に基準 run ID と候補 run ID を渡して比較できる。ROC AUC 差のグループ単位ペア bootstrap、AP、log loss、病変部位・患者当たり画像数別の誤りを出す。

## 最終結果

陽性重み5倍と水平反転の推論平均を採用した。S01 の OOF ROC AUC は0.867003、F00 の Late Submission は Public 0.8923、Private 0.8650。比較と証跡の詳細は [実験報告](report.md)。
