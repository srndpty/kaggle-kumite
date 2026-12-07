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
- 参考スコア: 未計測のため書かない

## 基本情報（P0 で記入）

- 評価指標: MAP@5。1 画像の正解は 1 件なので、順位 r で当たれば 1/r、5 位以内に無ければ 0
- 提出形式: File。`image,predictions`。予測は空白区切りで最大 5 件。`fileBasedSubmissions` は true。Notebook 必須ではない（`onlyAllowKernelSubmissions` は応答に無い）
- Late Submission 可否: 2026-12-08 JST の `GetCompetition`（competition id 22962）に `disableSubmissions` は無い。提出上限は 20480 MB
- データ概要: 公式のファイル一覧は、認証なしでは取れなかった。`GetCompetitionDatabundleVersion`（`competitionId=22962`, `COMPETITION_DATABUNDLE_TYPE_PUBLIC`）は `databundleVersionId` 3171193 を返した。ファイルサイズを返す `GetDataViewExternal` と `GetDatasetMetadata` は 403、ホスト向けの databundle 情報は 401 だった。第三者のミラーには 61.9 GB という記載があるが、公式一覧ではないので 80 GB の停止判定には使わない。ダウンロードは開始していない。この環境に Kaggle 認証は無く、全行 `new_individual` のダミー CSV も提出していない

公式画像を置いたあとの実行は `data/train.csv`、`data/sample_submission.csv`、`data/train_images/`、`data/test_images/` を揃えて `src/experiment.py` を起動する。重み `data/weights/resnet18.pth` が無ければ ImageNet の ResNet-18 を取得する。データと埋め込みキャッシュは git に入れない。

## 進捗

CV の公開は Quality Gate v3。`quality-gates.toml` は学習前に確定してある。画像タスクで、ImageNet 重み、埋め込みキャッシュ、上位 5 件と閾値の後処理を使う。実行経路は 1 つ。外部評価は Late Submission。ホールドアウト代替は使わない。

- [ ] P0. 参加・評価環境の確認（提出は開いている。公式一覧の容量は認証なしでは未確認。ダミー提出は未実施）
- [x] 学習前に `quality-gates.toml` の特性・不変条件・外部評価を実験設計に合わせて確定する
- [ ] P1. 問題設定・EDA（仮説は下に書いた。画像の分布は未確認）
- [x] P2. 検証分割の設計（リーク経路の洗い出し、fold の確定。公式画像での分割ハッシュは未作成）
- [ ] P3. Baseline の固定（コードと選定計画は固定した。公式画像の CV と Late Submission は未実施）
- [ ] P4. 自力の仮説検証（上位解法を読む前。公式画像では未実施。合成データでの経路はテストが通る）
- [ ] P5. 上位解法の調査（P4 の公式比較の前には読まない）
- [ ] P6. 上位解法の着眼点の再現（P5 の後に、学習前の計画へ最大 2 件。GPU が無い間は ArcFace を入れない）
- [ ] P7. 最終評価・エラー分析
- [ ] P8. 知見の保存（公式の計測が無いので `knowledge/` のカードは作っていない）

## 検証

ギャラリーは外側 fold の学習画像だけ。クエリ画像自身はギャラリーに入れない。個体がギャラリーに 1 枚でもあれば正解はその個体 ID、1 枚も無ければ `new_individual`。

- 主分割 `individual-open-v1`: 個体を単位に、種で層化した seed 42 の 3 fold。複数枚の個体は既知と未知を交互に割り当てる。未知の個体はその画像をすべて同じ fold のクエリにし、既知の個体は最後の画像だけをクエリにする。選定はこの分割だけ
- 診断 `image-random-v1`: 同じ E00 を、画像単位の種で層化した 3 fold でも採点する。run は `E00R`。選定候補に入れない
- 報告は全体 MAP@5 に加え、既知個体クエリと未知個体クエリを分ける。選定に使うのは全体だけ

選定は開発クエリを結合した MAP@5（`score_basis = pooled`）。許容差は 0.005。優先順は E00、E01、E02、E03。`selection.toml` は公式画像での学習より前に置く。

埋め込みは全実験で共通にする。torchvision の ResNet-18（ImageNet、224px、L2 正規化した GAP）を凍結し、重みの SHA-256 と前処理をキャッシュのマニフェストに残す。クエリの種は CSV のラベルを使わず、同じ埋め込みの種重心で予測する。種ラベルを知ったときの MAP は診断に残し、選定候補にしない。

## 仮説

数値は公式画像で測る前なので書かない。予想する向きだけを先に書く。

| # | 仮説 | 根拠 | 出所 | 結果 |
|---|---|---|---|---|
| H1 | 最良類似度が、外側学習個体の内側分割だけで決めた閾値未満なら 1 位を `new_individual` にする（E01）。未知個体では上がり、既知個体では下がる | 未知個体はギャラリーに近い個体が無い | 自力 | 公式画像では未計測 |
| H2 | 予測した種の個体だけをギャラリーにする（E02）。全体が上がる | 別種の個体は正解にならない | 自力 | 公式画像では未計測 |
| H3 | 最大類似度の代わりに、その個体の画像類似度の上位 3 件の平均を使う（E03）。差は小さい | 枚数が少ない個体では最大とほぼ同じになる | 自力 | 公式画像では未計測 |
| H4 | 画像単位のランダム分割で採点した E00 は、個体分割より楽観になる | 同じ個体の別画像がギャラリーに残る | 自力。K011 の再確認 | 公式画像では未計測 |

候補を固定した再ランキングは、この比較に入れない。

## 実験ログ

公式画像の run は無い。`experiments.jsonl` はまだ作っていない。合成の直交埋め込みと、重みを学習していない ResNet-18 で、CV・選定・export の経路はテストが通る。そのスコアは Happywhale の結果ではない。

| run | 変更点（1つだけ） | OOF | Late | 判定 |
|---|---|---|---|---|
| E00 | 個体ごとの最大コサイン類似度で上位 5 個体。`new_individual` は出さない | | | 基準。公式画像では未実施 |
| E01 | 最良類似度が内側分割の閾値未満なら 1 位を `new_individual` | | | 未実施 |
| E02 | 予測した種の個体だけをギャラリーにする | | | 未実施 |
| E03 | その個体の画像類似度の上位 3 件の平均 | | | 未実施 |
| E00R | 同じ E00 を画像単位の分割で採点する | | | 診断。選定に使わない |

## 上位解法

P5 までは読まない。

## P6 の計画（実行前に固定）

E00 からの単独変更を 2 件と、その組み合わせ 1 件。選定はやり直さない。最終モデルは事前登録どおり F00（E00）で、P6 の run は主分割の CV と Late Submission で差を見る診断とする。

- P6A（1 位のコード `ensemble.py` の `binary_search_threshold`）: E00 の順位に、定数スコアの `new_individual` 列を足す。閾値は [0, 1] を 30 回二分探索し、最良類似度が閾値未満のクエリの割合が `new_ratio = 0.165`（1 位の既定値）以下になる最大値。閾値はクエリの類似度だけから決め、ラベルを読まない。`new_individual` は、閾値以上の候補の後ろに入る（同点は既存個体が先）。予想: 既知クエリは少し下がり、テストの未知割合に近い Late では上がる
- P6B（上位解法に共通する全身クロップ）: `jpbremer/fullbodywhaleannotations` の `fullbody_{train,test}.csv`（CC0、全画像に bbox 1 個）で切り出してから同じ ResNet-18 で埋め込む。順位の規則は E00。予想: 既知クエリの MAP が上がる
- P6AB: P6B の埋め込みに P6A の規則。P6A・P6B のそれぞれと比べる

外部の bbox CSV は取得元を固定できない（Kaggle のデータセットは版を指定して取っていない）ので、ローカルで観測したハッシュを記録する。
