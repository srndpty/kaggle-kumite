# #081 Happywhale - Whale and Dolphin Identification

- URL: https://www.kaggle.com/competitions/happy-whale-and-dolphin
- カテゴリ: E / 難度: 5 / 計算負荷: L
- 今回の比較実験テーマ: 既知個体への割り当てと、未知個体の拒否を分ける
- 深さ: Standard
- 作業ブランチ: `cursor/comp-081-happy-whale-and-dolphin-837e`（分岐元は `origin/main`）

## コンペ概要

背びれなどの写真から個体 ID を最大 5 件順位付けし、学習に無い個体は `new_individual` とする。

- 分野: 画像
- 主催: Happywhale
- 背景: 個体識別で、再捕獲の調査に使う
- 予測するもの: 各画像の個体 ID。学習に無い個体は `new_individual`
- 入力: 写真。学習 CSV は `image`, `species`, `individual_id`
- 開催期間: 提出期限は 2022-04-18T23:59:00Z（`GetCompetition`）
- 参考スコア: 2 位の発表資料では、最終アンサンブルが Public 0.89758 / Private 0.87262

## 基本情報（P0 で記入）

- 評価指標: MAP@5。1 画像の正解は 1 件なので、順位 r で当たれば 1/r、5 位以内に無ければ 0
- 提出形式: File。`image,predictions`。予測は空白区切りで最大 5 件。`fileBasedSubmissions` は true。Notebook 必須ではない（`onlyAllowKernelSubmissions` は応答に無い）
- Late Submission 可否: 2026-12-08 JST の `GetCompetition`（competition id 22962）に `disableSubmissions` は無い。提出上限は 20480 MB
- データ概要: 認証付きの一括ダウンロード（`competitions/data/download-all`）の圧縮サイズは 61,912,404,733 バイト（61.9 GB、80 GB 未満）、78,991 ファイル。zip の SHA-256 は `b1e02042…7962002e`（ローカル観測）。学習 51,033 枚・15,587 個体・30 種（`bottlenose_dolpin`・`kiler_whale` などの表記揺れを含む）、テスト 27,956 枚。個体の 9,258 は 1 枚だけ、最多は 400 枚。1 個体に複数の種が付いた例は無い
- ダミー提出: 全行 `new_individual` は Public 0.11280 / Private 0.13692。1 画像 1 正解なので、テストの未知個体の割合に等しい
- 取得の注意: kaggle CLI（Python クライアント）は一括 zip をメモリに溜める（6.8 GB を超えたので止めた）。`curl -L -C -` で再開可能に取得した

実行は `data/train.csv`、`data/sample_submission.csv`、`data/train_images/`、`data/test_images/` を揃えて `uv run python competitions/081-happy-whale-and-dolphin/src/experiment.py`（E00〜E03・E00R・F00）。P6 は `data/external/fullbody/fullbody_{train,test}.csv` を置いて `--p6`。集計は `src/analyze.py`（`analysis/p7.json` を書いて再計算で照合する）。埋め込みは CPU で、読み込みを 16 スレッドにして 1 回約 40 分。重み `data/weights/resnet18.pth` が無ければ ImageNet の ResNet-18 を取得する。データと埋め込みキャッシュは git に入れない。

## 進捗

CV の公開は Quality Gate v3。`quality-gates.toml` は学習前に確定してある。画像タスクで、ImageNet 重み、埋め込みキャッシュ、上位 5 件と閾値の後処理を使う。実行経路は 1 つ。外部評価は Late Submission。ホールドアウト代替は使わない。

- [x] P0. 参加・評価環境の確認（認証済み。ダミー提出 Public 0.11280 / Private 0.13692）
- [x] 学習前に `quality-gates.toml` の特性・不変条件・外部評価を実験設計に合わせて確定する
- [x] P1. 問題設定・EDA（個体・種の分布。クエリの未知割合は CV 0.905、テスト約 0.11〜0.14）
- [x] P2. 検証分割の設計（リーク経路の洗い出し、fold の確定）
- [x] P3. Baseline の固定（E00 の CV 0.01131、F00 の Late Public 0.09117 / Private 0.04969）
- [x] P4. 自力の仮説検証（E01〜E03・E00R。選定は E00）
- [x] P5. 上位解法の調査（1 位のコード、2 位の発表資料、4 位は 2 位資料内の要約）
- [x] P6. 上位解法の着眼点の再現（P6A 割合規則、P6B 全身クロップ、P6AB）
- [x] P7. 最終評価・エラー分析（`analysis/p7.json`）
- [x] P8. 知見の保存（K074・K075 を新設、K011 に追記）

## 検証

ギャラリーは外側 fold の学習画像だけ。クエリ画像自身はギャラリーに入れない。個体がギャラリーに 1 枚でもあれば正解はその個体 ID、1 枚も無ければ `new_individual`。

- 主分割 `individual-open-v1`: 個体を単位に、種で層化した seed 42 の 3 fold。複数枚の個体は既知と未知を交互に割り当てる。未知の個体はその画像をすべて同じ fold のクエリにし、既知の個体は最後の画像だけをクエリにする。選定はこの分割だけ
- 診断 `image-random-v1`: 同じ E00 を、画像単位の種で層化した 3 fold でも採点する。run は `E00R`。選定候補に入れない
- 報告は全体 MAP@5 に加え、既知個体クエリと未知個体クエリを分ける。選定に使うのは全体だけ

選定は開発クエリを結合した MAP@5（`score_basis = pooled`）。許容差は 0.005。優先順は E00、E01、E02、E03。`selection.toml` は公式画像での学習より前に置く。

埋め込みは全実験で共通にする。torchvision の ResNet-18（ImageNet、224px、L2 正規化した GAP）を凍結し、重みの SHA-256 と前処理をキャッシュのマニフェストに残す。クエリの種は CSV のラベルを使わず、同じ埋め込みの種重心で予測する。種ラベルを知ったときの MAP は診断に残し、選定候補にしない。

## 仮説

向きは公式画像で測る前に書いた。結果は凍結 ResNet-18 の主分割（クエリ 33,190 件、うち未知 30,032 件）で、既知・未知の MAP は `analysis/p7.json`。

| # | 仮説 | 根拠 | 出所 | 結果 |
|---|---|---|---|---|
| H1 | 最良類似度が、外側学習個体の内側分割だけで決めた閾値未満なら 1 位を `new_individual` にする（E01）。未知個体では上がり、既知個体では下がる | 未知個体はギャラリーに近い個体が無い | 自力 | 向きは合ったが小さい。未知 0 → 0.0016、既知 0.1189 → 0.1188。閾値は 3 fold とも格子の上限 0.8 で、類似度の分布に格子が届いていない |
| H2 | 予測した種の個体だけをギャラリーにする（E02）。全体が上がる | 別種の個体は正解にならない | 自力 | 外れ。既知 0.1189 → 0.0855。種重心の予測の誤りで正解の個体を落としたと推測するが、種予測の正解率は測っていない |
| H3 | 最大類似度の代わりに、その個体の画像類似度の上位 3 件の平均を使う（E03）。差は小さい | 枚数が少ない個体では最大とほぼ同じになる | 自力 | 外れ。既知 0.1189 → 0.0980 と下がった |
| H4 | 画像単位のランダム分割で採点した E00 は、個体分割より楽観になる | 同じ個体の別画像がギャラリーに残る | 自力。K011 の再確認 | 向きは合った。既知 MAP 0.1529 と 0.1189、結合 0.11759 と 0.01131。ただしクエリの構成（未知 0.231 と 0.905）が違うので、差を記憶だけに帰属しない |

候補を固定した再ランキングは、この比較に入れない。

## 実験ログ

全 run は同じ埋め込み（凍結 ResNet-18、ImageNet1K_V1、224px、L2 正規化した GAP。P6B・P6AB だけ全身クロップ）と同じ主分割。OOF は結合 MAP@5。Late は Public / Private。E00〜E03・E00R は、`rank.py` を行列演算に書き換えた未 commit のコードで実行した（`code_version` は `25a9c40…+<差分ハッシュ>`、ソースのハッシュは証跡にある）。書き換え前後で順位が一致することはテストで確かめてある。

| run | 変更点（1つだけ） | OOF | 既知 / 未知 | Late | 判定 |
|---|---|---|---|---|---|
| E00 | 個体ごとの最大コサイン類似度で上位 5 個体。`new_individual` は出さない | 0.01131 | 0.1189 / 0.0000 | 0.09117 / 0.04969（F00） | 選定 |
| E01 | 最良類似度が内側分割の閾値未満なら 1 位を `new_individual` | 0.01272 | 0.1188 / 0.0016 | — | E00 との差 0.0014 は許容差 0.005 内。優先順で E00 |
| E02 | 予測した種の個体だけをギャラリーにする | 0.00814 | 0.0855 / 0.0000 | — | 不採用 |
| E03 | その個体の画像類似度の上位 3 件の平均 | 0.00932 | 0.0980 / 0.0000 | — | 不採用 |
| E00R | 同じ E00 を画像単位の分割で採点する | 0.11759 | 0.1529 / 0.0000 | — | 診断。選定に使わない |
| P6A | E00 に 1 位の割合規則で `new_individual` を差し込む | 0.19969 | 0.1118 / 0.2089 | 0.10162 / 0.06572 | 診断（P6） |
| P6B | 全身 bbox で切り出してから埋め込む | 0.01204 | 0.1265 / 0.0000 | 0.10672 / 0.06201 | 診断（P6） |
| P6AB | P6B の埋め込みに P6A の規則 | 0.20339 | 0.1184 / 0.2123 | 0.11472 / 0.07625 | 診断（P6） |

クエリ行の bootstrap（2,000 回、seed 42）の 95% 区間: E01−E00 は [0.0010, 0.0018]、P6B−E00 は [−0.0001, 0.0015]、P6AB−P6A は [0.0009, 0.0068]。fold は学習データが重なるので、fold 間の一貫性は独立な再現として扱わない。

## 上位解法

出典の優先順に、本人の公開コード > 本人の発表資料 > 第三者の要約。Kaggle の discussion の本文は取得できなかった。

- 1 位 Preferred Dolphin（[本人のコード](https://github.com/knshnb/kaggle-happywhale-1st-place)、`src/ensemble.py`・`config/default.yaml` の master。競技時のコードは `kaggle-submission` タグで、読んだのは競技後に更新した版）
  - 全身（2 種）・背びれ・Detic などの bbox を学習時に確率で混ぜる。EfficientNet-B6/B7、768px、GeM。個体と種の 2 つの頭に sub-center（`n_center = 2`）の ArcFace で、マージンは枚数の冪で決める設定
  - 予測は、KNN（学習の埋め込みとの、個体ごとの最大コサイン類似度）と logit の平均（`knn_ratio = 0.5`）。2 ラウンドの疑似ラベル
  - `new_individual` は定数の列として足す。テストのうち 1 位が `new_individual` になる割合が `new_ratio = 0.165` 以下になる最大の値を、[0, 1] の 30 回の二分探索で決める。挿入位置は 1 位に限らない
- 2 位 Rist（[本人の発表資料](https://speakerdeck.com/rist/2nd-place-solution-happywhale-whale-and-dolphin-identification)）
  - YOLOv5、最終日に YOLOX の全身クロップ。`tf_efficientnet_l2_ns`、768px、adaptive margin の ArcFace。cosine の KNN で上位 5 個体
  - 疑似ラベル 5 ラウンド（確信度 0.8 で採用）。単体で round1 の Public 0.84642 / Private 0.81233 から、round5 と全身微調整で 0.89176 / 0.87028
  - `new_individual` は cosine 0.5 の固定閾値で、スコア順の位置に挿入する（資料の例は 0.4 で、資料の中で値が揃っていない）
- 4 位（2 位の資料にある要約で、第三者の解説）: DOLG × ConvNeXt、YOLOv5 の bbox の補正

共通するのは、対象を切り出すこと、ArcFace 系の距離学習、未知の挿入をスコア順にすること。凍結特徴の上の決定規則で確かめられるのは、切り出しと挿入の規則の 2 つなので、P6 はこの 2 つにした。距離学習（ArcFace）と疑似ラベルは試していない。

## P6 の計画（実行前に固定）

E00 からの単独変更を 2 件と、その組み合わせ 1 件。選定はやり直さない。最終モデルは事前登録どおり F00（E00）で、P6 の run は主分割の CV と Late Submission で差を見る診断とする。

- P6A（1 位のコード `ensemble.py` の `binary_search_threshold`）: E00 の順位に、定数スコアの `new_individual` 列を足す。閾値は [0, 1] を 30 回二分探索し、最良類似度が閾値未満のクエリの割合が `new_ratio = 0.165`（1 位の既定値）以下になる最大値。閾値はクエリの類似度だけから決め、ラベルを読まない。`new_individual` は、閾値以上の候補の後ろに入る（同点は既存個体が先）。予想: 既知クエリは少し下がり、テストの未知割合に近い Late では上がる
- P6B（上位解法に共通する全身クロップ）: `jpbremer/fullbodywhaleannotations` の `fullbody_{train,test}.csv`（CC0、全画像に bbox 1 個）で切り出してから同じ ResNet-18 で埋め込む。順位の規則は E00。予想: 既知クエリの MAP が上がる
- P6AB: P6B の埋め込みに P6A の規則。P6A・P6B のそれぞれと比べる

外部の bbox CSV は取得元を固定できない（Kaggle のデータセットは版を指定して取っていない）ので、ローカルで観測したハッシュを記録する。

## P6 の結果

- P6A: 予想どおり既知は 0.1189 → 0.1118 に下がり、未知は 0 → 0.2089。閾値は 0.8937〜0.8957 で、E01 の格子（上限 0.8）より高い。Late は F00 より Public +0.0105・Private +0.0160
- P6B: 予想どおり既知は 0.1265 に上がった。結合 CV の差は区間が 0 をまたぐ（未知が 9 割で薄まる）。Late は Public +0.0156・Private +0.0123
- P6AB: P6A・P6B のどちらよりも Late が高い（Public 0.11472 / Private 0.07625）。Public はダミー 0.11280 を上回ったが、Private はダミー 0.13692 に届かない
- 画像全体の埋め込みは、E00 の実行と P6 の実行で別々に作り、値が完全に一致した（最大差 0.0）

## P7 最終評価・エラー分析

事前登録の最終モデルは F00（E00）。Late は Public 0.09117 / Private 0.04969 で、全行 `new_individual` のダミーを下回った。

- CV とテストで未知の割合が違う（CV 0.905、テスト約 0.11〜0.14）。結合 CV は未知の扱いでほぼ決まり、E00〜E03 の選定は実質的に既知 MAP の比較と E01 の小さな未知の改善になった（K074）
- 既知・未知の MAP をテストの未知割合で重み付けしても、E00 は 0.1054 / 0.1026 で、Late の 0.09117 / 0.04969 より高い。F00 は `new_individual` を出さないので、Late ÷（1 − 未知割合）がテストの既知クエリの MAP にあたる。Public 約 0.103、Private 約 0.058 で、CV の 0.1189 より低く、特に Private で低い。テストの種の構成や撮影条件の違いが候補だが、切り分けていない
- 種別の既知 MAP（クエリ 50 件以上の種）は、killer_whale 0.234・false_killer_whale 0.222・humpback_whale 0.216 が高く、melon_headed_whale 0.008・fin_whale 0.016・spinner_dolphin 0.015・short_finned_pilot_whale 0.016 がほぼ当たらない。同じ種で表記の揺れた bottlenose_dolphin 0.067 と bottlenose_dolpin 0.169 は値が違う（撮影元の違いと推測するが確かめていない）
- 凍結した ImageNet 特徴は、上位解法（Private 0.87 前後）と比べて桁が違う。距離学習を入れていないことが最大の差である
