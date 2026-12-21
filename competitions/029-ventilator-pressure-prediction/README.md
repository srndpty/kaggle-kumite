# #029 Google Brain - Ventilator Pressure Prediction

- URL: https://www.kaggle.com/competitions/ventilator-pressure-prediction
- カテゴリ: B / 難度: 4 / 計算負荷: M
- 今回の比較実験テーマ: 呼吸の系列回帰・MAE・呼気区間の除外
- 深さ: **Standard**（比較実験 3〜6 件）
- 作業ブランチ: `feature/comp-029-ventilator-pressure-prediction`（分岐元 `origin/main` の `a24759b`）

## コンペ概要

**人工呼吸器の制御入力（吸気弁の開度 `u_in`・呼気弁の開閉 `u_out`）と肺の特性（`R`・`C`）の時系列から、各時刻の気道内圧 `pressure` を予測する。**

- 分野: 時系列（系列回帰）、テーブルデータ
- 主催: Google Brain
- 背景: 呼吸器の制御をシミュレータで学習・検証するため、入力系列から圧力の応答を正確に再現したい
- 予測するもの: breath（1 回の呼吸、80 時刻）の各時刻の `pressure`。採点は吸気区間（`u_out == 0`）だけ
- 入力: `R`（気道抵抗 5/20/50）、`C`（コンプライアンス 10/20/50）、`time_step`、`u_in`（0〜100）、`u_out`（0/1）
- 開催期間・参加チーム数: 締切 2021 年 11 月 3 日、2,605 チーム（Public Leaderboard の行数）
- 参考スコア（Public LB、MAE・小さいほど良い）: 1 位 0.0573・上位 10% 0.1336・中央値 0.1608（Kaggle CLI で 2026-12-21 に取得。Private LB はファイルで取得できないため Public を記録）

## 基本情報（P0）

- 評価指標: 吸気区間（`u_out == 0`）の行だけで取った `pressure` の MAE。`src/metric.py` の `masked_mae`（マスクを必須の引数にし、全行 MAE と混同しない）
- 提出形式: File（`id,pressure` の CSV、4,024,000 行）。`id` は `sample_submission.csv` を正本とし、test.csv の行順の `id` と一致することを読み込み時に確かめる（`data.parse_sample_ids`）。提出 CSV は列・id の並び・有限性を検査する（`data.read_submission`）
- Late Submission 可否: 可。公式 `sample_submission.csv`（全 0）をそのまま提出し、Public 17.6501 / Private 17.6387 で採点された（2026-12-21）。提出番号・日時・状態・ファイルの SHA-256 は `p0_submission.json`
- Rules 承諾・データ取得: `dev download 29` で 3 ファイルを取得できた（2026-12-21）
- 原本の固定: 3 ファイルの SHA-256 を `data.EXPECTED_SHA256` に固定した。読み込むたびにハッシュを確かめ、確かめたバイト列そのものを解析する（data_hash `66451f37…`）
- データ概要（`src/eda.py` の出力）:
  - train 75,450 breath（6,036,000 行）、test 50,300 breath（4,024,000 行）。どの breath もちょうど 80 行で、`time_step` は breath 内で狭義単調増加、`R`・`C` は breath 内で一定（`data.to_breaths` が読み込み時に検査）
  - breath_id は train と test で重ならず、合わせると 0〜125,749 の連番になる。train と test は breath 単位で交互に混ざっている
  - `R`×`C` の 9 組の構成比は train と test でほぼ同じ（最多は R50_C10 で train 18.1%・test 18.1%）
  - `u_out` はどの breath も「0 が続いた後に 1 が続く」形で、切り替えはちょうど 1 回。吸気区間は 25〜32 時刻（中央値 30）、全行の 38.0%
  - 時刻間隔の中央値 0.0334 秒（最大 0.251 秒）。最終時刻の中央値 2.66 秒
  - **`pressure` は 950 種類の値しか取らず、間隔 0.070302 の等間隔格子に乗る**（格子からの最大のずれは間隔の 5.9e-11 倍）。範囲 −1.90〜64.82、吸気区間の中央値 15.8
  - 吸気区間での相関: `pressure` と `u_in` 0.099、`u_in` の時間積分（容積の代理）0.572、`time_step` 0.416
  - 参考（train 全体の in-sample、CV ではない）: 吸気区間の中央値の定数 7.516、R・C・時刻ごとの中央値 6.065

## 進捗

CV run の公開には Quality Gate v3 が必須である。`quality-gates.toml` の初期値は未確認であり、学習前にこのコンペの特性へ合わせて確定する。手順は [Quality Gate 仕様](../../docs/agent/experiment-quality-gates.md)。

- [x] P0. 参加・評価環境の確認（Rules 承諾、データ取得、ダミー提出で採点されることを確認）
- [x] 学習前に `quality-gates.toml` の特性・不変条件・外部評価を実験設計に合わせて確定する
- [x] P1. 問題設定・EDA（予測仮説を3件以上。予想する結果も先に書く）
- [x] P2. 検証分割の設計（リーク経路の洗い出し、fold の確定）
- [x] P3. Baseline の固定（seed・fold・指標・前処理。可能なら初回の Late Submission）
- [x] P4. 自力の仮説検証（上位解法を読む前に 3〜6 実験）
- [x] P5. 上位解法の調査（アプローチの異なる上位解法を 2〜3 件。出典の種類を記録）
- [x] P6. 上位解法の着眼点の再現（1〜3 件をアブレーション）
- [x] P7. 最終評価・エラー分析（事前に決めたモデルの外部評価と CV との整合性）
- [x] P8. 知見の保存（`report.md`、`knowledge/` のカード）

## 仮説（P1 で事前登録。予想は学習前に書いた）

| # | 仮説 | 根拠（EDA） | 出所 | 予想 | 結果 |
|---|---|---|---|---|---|
| H1 | 損失を吸気区間（`u_out == 0`）の時刻だけに入れると、評価 MAE が下がる | 採点は全行の 38% だけ。呼気区間の誤差に容量を割く必要がない | 自力 | 小〜中の改善 | **モデルで向きが逆**。LightGBM は −0.0247（E00→E01）、BiLSTM は +0.0048（E03→E04） |
| H2 | breath 単位の系列モデル（双方向 LSTM）が、行単位 LightGBM＋breath 内ラグ・累積特徴を大きく上回る | 圧力は容積（`u_in` の時間積分、相関 0.57）と過去の入力に依存し、行単位の特徴では履歴を表しきれない | 自力 | 大差（MAE で半分以下） | **支持**。全時刻 L1 で 0.6303 → 0.1969（E00→E03、−0.433）。吸気だけでも 0.6056 → 0.2017 |
| H3 | 予測を学習 breath の pressure 格子へ丸めると、MAE がわずかに下がる | pressure は間隔 0.0703 の 950 値の格子に厳密に乗る | 自力 | 微小な改善。誤差が間隔より大きいうちは効かない | **小さく改善**（E03→E05、−0.00140、5 fold とも改善）。誤差 0.197 は間隔の約 2.8 倍でも効いた。許容差 0.002 未満なので選定では E03 を採った |
| H4 | L1 損失が L2 損失より評価 MAE で有利（K031・K040 の再確認） | 指標が MAE | 自力 | 小さい改善 | **反対の結果**。吸気だけの LightGBM で L2 が L1 より −0.0211 良い（E01→E02）。ただし両方とも木の数の上限 3000 に達しており、収束の速さの違いと切り分けていない |

## 検証分割（P2）

- 分割: **breath 単位の層化 5-fold（層は R×C の 9 組、seed 42）**。`split_version = breath-rc-strat5-s42-v1`（`src/split.py`）
  - 理由: train と test の breath_id が交互に混ざっており、主催者は breath を無作為に振り分けたとみられる。時間順の分割で再現すべき構造はない。R×C の構成比は train・test で同じなので、層化して fold 間の差を減らす
  - 各 fold 学習 60,360 / 検証 15,090 breath。R×C の構成比の全体との差は最大 0.005 ポイント
- 学習・推論は breath 単位の配列 (n, 80) で扱うので、breath が学習と検証に割れることは構造上起こらない
- リーク経路と対策:

| 経路 | 対策 | 検査（不変条件） |
|---|---|---|
| 行単位の分割で、同じ breath の時刻が学習と検証に入る | breath の添字で分割し、正規の分割と完全一致を要求 | `split_breath_group_disjoint`（`split.verify_breath_group_split`） |
| 特徴量に pressure が混ざる | 特徴量は入力 5 列だけから作る（`features.build_features` は pressure を受け取らない） | `feature_label_independence` |
| 特徴量が他の breath の値（全体統計など）に依存する | breath 内で閉じた量だけを使う。breath 内の未来の入力は test でも与えられるので使ってよい | `feature_breath_locality`（先頭・中間・末尾に散らばる breath について、前後の他の breath の入力を壊しても特徴量が不変。さらに単独・逆順の部分集合で作った特徴量が全体のものと一致） |
| 標準化・格子・early stopping が外側検証 breath を見る | どれも fold の学習 breath だけで決める。early stopping は学習 breath から切った内側 holdout（10%）で行う | `train_state_validation_independence`（学習 breath 以外の入力と pressure を壊しても状態の指紋が不変） |
| 丸めで NaN・範囲外の予測が隠れる | 丸める前の生予測を検査する | `pre_postprocess`（`postprocess.check_raw_predictions`） |

- 原本データでの検査結果（`src/audit_p2.py`、2026-12-21。レビュー対応後に再実行し、出力は `outputs/audit_p2.json`）: 4 つの不変条件はすべて通った。格子は 5 fold とも同じ（原点 −1.8957、間隔 0.070302、950 点）で、どの fold でも検証 breath の pressure の値はすべて学習 breath の値に含まれる。test の breath でも特徴量の局所性を確かめた
- 正常対照と異常対照（`src/test_comp029.py`）: breath を割る分割・fold の入れ替え・他の breath を混ぜる特徴量（入力 5 項目それぞれ）・学習入力が学習 breath 以外の入力に依存する経路（5 項目それぞれ）・格子を全 breath から作る経路・外側検証 breath で early stopping する経路・丸めで隠れる範囲外の生予測を、それぞれ本番の入口に通して検査が落ちることを確かめた

### P0〜P2 レビューへの対応（2026-12-21）

| 指摘 | 対応 |
|---|---|
| P1-1 摂動検査が R・C・u_out への依存を検出できない | `pipeline.perturb_field` で入力 5 項目（u_in・time_step・R・C・u_out）を 1 項目ずつ、および全項目を同時に壊す。R・C は有効なカテゴリの別の値、u_out は切り替え位置を 25 か 32 に動かす（0→1 の 1 回切り替えを保つ）。局所性と学習状態の独立性の両方で、5 項目それぞれに依存する異常対照が落ちることを確かめた。**対応中に見つけた穴**: 最初はカテゴリを巡回置換（5→20→50→5）、切り替え位置を巡回シフトにしたが、R×C が均等な集合では全体の平均が変わらず、平均への依存を見逃した（R・C・u_out の異常対照 3 件が通過）。置換にならない写像に変えた |
| P1-1 付記: ラベル独立性の検査が学習経路を通っていない | `check_feature_label_independent` は、各 fold の `prepare_fold` が作る特徴行列（fit・内側 holdout）と、検証・test の特徴行列を比べる。P3 以降の学習はこの `prepare_fold` の出力だけを使う |
| P2-1 CV の集約と early stopping の指標 | 下の「評価の契約」に固定した |
| P2-2 提出 CSV の各行の列数 | `data.csv_body` で全データ行が 2 列であることを確かめる（`read_submission`・`parse_sample_ids` の両方）。行数・id の一意性も確かめる。余分な列・欠損列・id 重複・並び替え・行数不一致・NaN・Inf の回帰テストを追加 |
| P2-3 丸めの clip・適用順序 | 下の「評価の契約」に固定した。`PressureGrid` に `clip`（範囲だけ）と `round_only`（丸めだけ）を分け、E05 では同じ生予測から 4 通り（生・clip のみ・丸めのみ・両方）の MAE と clip で動いた件数を記録する |

### P3〜P8 レビューへの対応（2026-12-21）

モデルの再選定・再学習・再提出はしていない。どれも保存済み成果物の再検証で対応した。

| 指摘 | 対応 |
|---|---|
| P1-1 局所性検査が先行 breath への依存を見逃す（先頭 200 breath だけを保持していた） | `check_feature_breath_locality` の保持対象を、先頭・中間・末尾に散らばる等間隔の breath（`locality_sample`）に変え、前後どちらの breath も摂動する。さらに各保持 breath を単独で作った特徴量と、保持 breath を逆順に並べた部分集合で作った特徴量が、全体で作った特徴量と一致することを確かめる（単離検査）。異常対照に、直前の breath の R・直後の breath の u_in・breath 方向の累積統計・並び順（位置）に依存する特徴量の 4 種（数値・one-hot の両方）を追加し、どれも落ちることを確かめた。原本データでも train・test とも通った（`outputs/audit_p2-r2.json`、2026-12-21） |
| P1-2 export の最終予測と選定 run の `test_pred.npy` を直接照合していない | export の生成時に、最終予測が選定 run の `test_pred.npy` と一致しなければ止め（許容差 1e-9）、検査 `export_selected_prediction`（境界 `export_reload`）で保存した提出 CSV と選定 run の `test_pred.npy` を比べて、そのハッシュと最大差を証跡に残す。異常対照: 丸めの境界をまたいで 1 要素だけ格子 1 つ分ずらした後処理は、生予測の一致・再読込との一致では通るが、この照合で止まる。公開済みの F00 は、提出 CSV が P04 の `test_pred.npy` と最大差 0.0 で一致することを `analysis/p7-late-receipt.json` で事後に確かめた |
| P2-1 P 制御の照合精度を分析 Manifest に残す | `analysis/p7-pmatch-verification.json`（P05→P04 の節を参照）。照合を「候補ごとの一致判定」（`p_controller_hits`）と「先の候補の採用」に分け、複数の候補に一致した breath と、そのうち照合値が異なる breath を数える。照合の結果は分ける前と同じ（P03 の生予測から P04 を作り直して保存値と一致） |
| P2-2 Late receipt と元成果物の紐付け | `late_submissions.json` を receipt_version 2 にし、E00・F00 の提出に `artifact_links`（E00・P04 の `test_pred.npy`、P03 の `test_raw.npy`、F00 の `export_evidence.json`・`selection.json`・提出 CSV、`selection-p6.json` のハッシュと値の最大差）を追加した。値は `analysis/p7-late-receipt.json` の結果を写したもの |

再監査（2026-12-21、レビュー対応後のコード）:

- CV run: P6 の 6 件と E05 は `semantic_reverified`。E00〜E04 は `sealed_identity`（封印証跡・成果物ハッシュ・OOF の再採点）。E00〜E04 は P6 で `models.py`・`features.py` を変えたため、今のコードの成果物契約の指紋が公開時と一致しない。これはレビュー対応前からで、公開時の判定は変えていない
- export F00: `semantic_reverified`
- 分析 Manifest 5 件（p4-bootstrap・p6-bootstrap・p7-errors-P04・p7-pmatch-verification・p7-late-receipt）: すべて `analysis_reproduced`
- 局所性検査を変えたのは公開後なので、P3〜P6 の run の証跡に残る `feature_breath_locality` は旧検査（先頭 200 breath を保持）の結果。新しい検査は原本データで別に実行して通った（上記）

### 評価の契約（P3 の学習前に固定、`selection.toml`）

| 用途 | 指標 |
|---|---|
| モデル選定 | pooled OOF masked MAE（全 fold の採点時刻を等しく重み付け。`metric.pooled_mae`） |
| fold 別の安定性確認 | 各 fold の masked MAE（選定には使わない） |
| 反復回数の選択（early stopping） | 内側 holdout（学習 breath の 10%）の採点時刻 MAE。学習損失が L1 か L2 か、全時刻か吸気だけかによらず共通 |
| エラー分析（P7） | R×C 別・時刻別・breath 別の MAE |
| 小さい差の確認 | breath 単位の bootstrap（採点時刻の絶対誤差を breath で再標本化。`kumite.bootstrap.group_bootstrap_diff`） |

- fold モデルは内側 holdout を除いた 90% の breath で学習し、選んだ反復回数のまま使う（全量で学習し直さない）。export も選定 run の fold モデルをそのまま使う
- 後処理の順序: test は 5 fold の生予測を平均してから 1 回だけ丸める（丸めてから平均しない）。OOF は各 fold の生予測を、その fold の学習 breath の格子で丸める。test は train 全 breath の格子で丸める（5 fold と同じ格子）。選定に使った後処理と export の後処理は同じ関数（`PressureGrid.snap`）
- 範囲の検査: 丸める前の生予測は全時刻で有限であることを、採点時刻だけで [-20, 100] に収まることを検査する（吸気だけで学習するモデルは呼気区間の出力が最適化されないため）。丸めの clip は採点時刻で動いた件数を記録する
- H3（E05）は再学習せず、E00〜E04 のうち pooled MAE 最小の run（規則は学習前に固定）の生予測に丸めを足す

## Baseline と自力の仮説検証（P3〜P4）

計画は `selection.toml`（学習前に固定）。5 fold・seed 42・内側 holdout 10% で反復回数を選ぶ。pooled OOF masked MAE（小さいほど良い）。

| run | 変更点（1 つだけ） | pooled OOF | fold の範囲 | 学習時間 |
|---|---|---|---|---|
| E00 | Baseline: 行単位 LightGBM（breath 内の特徴 19 列）、全時刻・L1 | 0.63026 | 0.6254〜0.6334 | 40 分 |
| E01 | E00 の学習行を吸気区間だけにする（H1） | 0.60561 | 0.6029〜0.6114 | 19 分 |
| E02 | E01 の損失を L2 にする（H4） | 0.58449 | 0.5811〜0.5911 | 14 分 |
| E03 | breath 単位の 4 層 BiLSTM（同じ 19 列を標準化）、全時刻・L1（H2） | **0.19694** | 0.1936〜0.1994 | 69 分 |
| E04 | E03 の損失を吸気区間だけにする（H1） | 0.20171 | 0.1984〜0.2053 | 65 分 |
| E05 | E03 の生予測を格子へ丸める（H3。親は事前の規則 best_pooled で E03） | 0.19554 | 0.1922〜0.1981 | 再学習なし |

- ペア比較（breath 単位の bootstrap 2,000 回、`analysis/p4-bootstrap.json`。差は後者 − 前者、負が改善）:

| 比較 | 差 | 95% 区間 |
|---|---|---|
| E00 → E01（H1、GBDT） | −0.02465 | [−0.02586, −0.02345] |
| E01 → E02（H4） | −0.02112 | [−0.02286, −0.01937] |
| E00 → E03（H2、全時刻） | −0.43332 | [−0.43731, −0.42916] |
| E01 → E04（H2、吸気だけ） | −0.40390 | [−0.40773, −0.39983] |
| E03 → E04（H1、BiLSTM） | +0.00477 | [+0.00305, +0.00644] |
| E03 → E05（H3） | −0.00140 | [−0.00143, −0.00138] |

- 選定（`outputs/selection-p4.json`、保存 OOF を再採点）: 最小は E05（0.19554）だが E03 との差 0.0014 が許容差 0.002 未満なので、計画の順で前にある E03 を P4 の勝者とした
- E05 の丸めの内訳（fold 0〜4）: 生予測に clip だけを当てても MAE はほぼ変わらず（差 2e-5 以下）、丸めだけで E05 と同じ改善。clip で動いた採点時刻は 1 fold あたり 40〜84 件（全体の 0.02% 以下）。改善は範囲の clip ではなく、格子への丸めから来ている
- 反復回数: LightGBM の 3 レシピは 5 fold とも木の数の上限 3000 で止まった（early stopping が効く前に上限に達した）。BiLSTM は 200 エポック中 177〜196 エポック目が最良で、学習の終わり（OneCycle の学習率が 0 に近づく区間）まで改善が続いた。どちらも、もっと長く学習すれば下がる余地がある
- P3 の初回 Late Submission（E00 の test 予測 = 5 fold の生予測の平均。`--submission-from-cv`）: **Public 0.5876 / Private 0.5920**（提出番号 60200613、2026-12-21）。CV 0.6303 より 0.04 良いのは、提出が 5 モデルの平均で、OOF は 1 モデルの予測だからと考えている（K001 と同じ形。切り分けはしていない）

## 上位解法の調査（P5）

P4 の計画（`selection.toml`）を固定して学習を始めた後に読んだ。P4 のレシピは読む前に決まっている。
出典はすべて本人の Kaggle writeup（アプリ内ブラウザで 2026-12-21 に閲覧）。1 位チームの技術ブログ（Towards Data Science）は取得が HTTP 403 で読めなかった。

| 解法 | 出典 | 要点 | P6 での扱い |
|---|---|---|---|
| 1 位（Gilles Vandewiele ほか） | Kaggle writeup「Winner's Writeup!」（discussion 285256） | (1) 生データ 9 列（u_in・u_out・time_step・R と C の one-hot）だけの LSTM を非常に長いエポック数で学習（AdamW・ReduceLROnPlateau、吸気と呼気を別々に回帰する二重の損失）。LB 0.1209。(2) LSTM の後に 1D CNN＋Transformer Encoder を重ねたモデル（面積 `cumsum(diff(time_step)*u_in)`・前後 4 個のラグ・u_in の最大値・差分・R×C の one-hot）。LB 0.1250。2 系統の blend で MAE が 0.01 以上下がり 0.1107。(3) **PID 制御器の照合**: pressure が 950 値の格子に乗ることを使い、`pressure = kt − u_in/kp`（P 制御）が格子に厳密に乗る (kt, kp) を総当たりで探すと、約 2.5% のデータを誤差 0 で当てられ LB が 0.004 改善。さらに積分項（I）を加えた照合と、主催者が入れた三角形のノイズの除去で、吸気区間の 66% を誤差 0 で当てた | (3) の最も単純な形（P 制御の照合）を P04 で再現。積分項を含む照合は行わない（未検証）。(1) の R・C の one-hot を P01 で検証 |
| 2 位（AmbrosM） | Kaggle writeup「#2 Solution: The inverse of a PID controller」（discussion 285283） | 物理系の因果（pressure は過去の u_in の関数、u_in は過去の pressure を入力にした制御器の出力）から、**PID 制御器の逆関数**で u_in から pressure を求める。P 制御は 20×6 の係数の総当たり、PI 制御は時定数 T=0.5 を固定して p[0] を 950 通り総当たり。公開 Notebook の 7 モデルの「中央値よりよい」blend の上に、照合できた値を上書き（4,024,000 値のうち 915,437 値を更新） | 1 位と同じ原理（制御器の構造と格子の利用）。P04 の P 制御の照合で原理を確かめる |
| 3 位（UPSTAGE、Wonho Song ほか） | Kaggle writeup「[3rd Place] Single model scored 0.0975 w/o PID controller」（discussion 285330） | PID 照合なしの純粋な系列モデル。R×C で層化した 12-fold。Conv1d＋多層 LSTM（TensorFlow 流の初期化）。特徴 8 列（u_in・u_out・R と C の one-hot・u_in の最小値・差分・吸気量 `time_diff*u_in`・time_diff）。**Mixup**（2 系列を半分ずつ混ぜ、R・C は one-hot のまま混ぜる）で単一モデルの Public LB が 0.117→0.1004。R か C のマスク、窓内の時刻の入れ替えも使う。**pressure の差分（1〜4 時刻）も同時に予測する多タスク MAE 損失**で CV が 0.14x→0.127x。中央値のアンサンブルと丸めの後処理、2 段の疑似ラベルで Private 0.0970 | P02（Mixup）と P03（差分の多タスク損失）で再現 |

- 3 つの解法に共通する着眼点: R・C は数値ではなくカテゴリ（one-hot）として入れる。予測を 950 値の格子に丸める（3 位も「round post-processing」を使い、1・2 位の照合は格子が前提）
- 自力の仮説との関係: H2（系列モデル）と H3（格子）は上位解法と同じ方向。H1（吸気だけの損失）は 1 位が「吸気と呼気を別々に回帰」と書いており、呼気区間を学習から外してはいない

## 上位解法の着眼点の再現（P6）

計画は `selection-p6.toml`（P5 の後、P6 の学習前に固定）。基準は P4 の勝者 E03。P6 でコードを変えたので、E03 と同じ設定を新しいコードで学習し直した P00 を対照にした（**P00 の OOF・test の生予測は E03 とビット単位で一致**）。

| run | 変更点（P00 から 1 つだけ。P04・P05 は親の生予測に後処理だけ） | pooled OOF | P00 との差（95% 区間） |
|---|---|---|---|
| P00 | 対照（E03 の再実行） | 0.19694 | 0 |
| P01 | R・C を one-hot の 6 列にする（1 位・3 位） | 0.19925 | +0.00231 [+0.00059, +0.00394] |
| P02 | Mixup（確率 0.5。3 位） | 0.21043 | +0.01350 [+0.01195, +0.01511] |
| P03 | pressure の 1〜4 時刻の差分も予測する多タスク L1 損失（3 位） | 0.17862 | **−0.01831** [−0.01995, −0.01670] |
| P05 | P03（事前の規則 best_pooled で選ばれた親）の生予測を格子へ丸める | 0.17716 | P03 から −0.00146 [−0.00149, −0.00143] |
| P04 | P05 の後に P 制御の照合で置き換える（1 位・2 位） | **0.17180** | P05 から **−0.00536** [−0.00585, −0.00488] |

- bootstrap は breath 単位 2,000 回（`analysis/p6-bootstrap.json`。`--audit` で再生成して一致を確認）
- 選定（`outputs/selection-p6.json`）: P04 が最小で、計画の順で前にある候補（P00・P01・P05・P03）はどれも P04 との差が許容差 0.002 を超えるので、P04 が勝者
- P 制御の照合: 吸気区間の 2 時刻目以降で `kt − u_in/kp`（kt 6 通り × kp 20 通り）が格子に厳密に乗る breath を探す。**pressure は使わず、u_in・u_out と学習 breath の格子だけで決まる**。OOF では 1 fold あたり 212〜265 breath（採点時刻の約 1.5%、5 fold 合計 1,185 breath。P04 の `fold_states.json`）を置き換えた。test では 773 breath（1.49%）。照合の精度は `analysis/p7-pmatch-verification.json`（`src/verify_p7.py --pmatch`、保存済み成果物から再生成して一致）に残した。OOF で照合した 34,882 時刻（採点時刻の 1.52%）で、照合値と真の pressure の差は MAE 8.7e-13・最大 2.3e-12、1e-6 を超える誤照合は 0 件。複数の候補（kt, kp）に一致した breath は OOF・test とも 0 件で、照合値は一意だった。置き換え前（P05）のその時刻の MAE は 0.352（fold 別 0.332〜0.385）で全体平均の約 2 倍なので、P 制御の breath は系列モデルにとって難しい部類だった。照合しなかった時刻の P04 と P05 の値は全 fold で一致し、P03 の保存生予測から P04・P05 の OOF と test 予測を作り直すと保存値と一致した
- 差分の多タスク損失（P03）は、追加の出力を 4 つ足すだけで MAE を 9% 下げた。3 位の writeup の改善（CV 0.14x → 0.127x）と同じ向き
- R・C の one-hot（P01）と Mixup（P02）は悪化した。上位解法では、one-hot は Mixup（R・C も混ぜる）と組み合わせ、より長い学習・別の構造（Conv1d、Transformer）と一緒に使われており、条件は揃っていない。Mixup は 1 標本の半分を別の breath と混ぜるので、200 エポックでは学習が足りなかった可能性がある（未検証）
- P02 の最初の学習は、P03 と GPU を共有して並行で動かしている途中、fold 2 のエポック 120 付近で止まった（ログが 35 分進まず、GPU 使用率 1%）。自分で起動したそのプロセスを止め、残ったロックファイルを確かめてから消し、同じ run_id で単独で学習し直した（公開前だったので記録は残っていない）。やり直しの fold 0・1 は止まる前の値（0.20949・0.21184）と一致した

## 最終評価・エラー分析（P7）

- 最終モデル: `selection-p6.toml` の事前の規則どおり、P6 の選定の勝者 **P04**（P03 の BiLSTM fold モデル 5 本の test 生予測の平均 → 格子へ丸め → P 制御の照合）。export `F00`（`outputs/exports/outputs/runs/F00`）は CV run の fold モデルをハッシュ照合して読み込み、test の生予測が CV run と一致（最大差 0.0）、提出 CSV も CV run の `test_pred.npy` と一致した（P04 の `test_pred.npy` との最大差 0.0。`analysis/p7-late-receipt.json`）
- **Late Submission（F00）: Public 0.1493 / Private 0.1513**（提出番号 60217426、2026-12-21）。Leaderboard の参考値（Public）は 1 位 0.0573・上位 10% 0.1336・中央値 0.1608
- 提出記録: `late_submissions.json`（Kaggle API で取った提出一覧を `outputs/late/kaggle_observation.json` に保存し、そのハッシュと、提出ファイルの SHA-256・バイト数・元の成果物との対応を記録。E00 の提出 CSV は CV run から作り直して同じバイト列になることを確かめた）
- CV と Late の差: P04 の CV 0.1718 に対し Private 0.1513（−0.021）。E00 も CV 0.6303 に対し Private 0.5920（−0.038）。どちらも提出は 5 fold のモデルの平均で、OOF は 1 モデルの予測なので、アンサンブルの分だけ提出のほうが良いと考えている（K001 と同じ形。fold 平均の効果を CV の中で測る実験はしておらず、切り分けていない）。Public と Private の差は 0.002 で、breath_id は train と test で交互に並ぶ（P1）ので、test の時期のずれは考えにくい
- エラー分析（P04 の OOF、`analysis/p7-errors-P04.json`）:
  - R×C 別: R50（気道抵抗が最大）で C20・C50 の 2 組が 0.247・0.260 と、他の組（0.106〜0.169）より大きい。R5_C20・R5_C50 が最も小さい（0.106・0.113）
  - 吸気内の時刻別: 吸気の始め（0.13〜0.15）から中盤（14〜20 時刻目で 0.186）に向けて大きくなり、吸気の終わり（29〜31 時刻目で 0.19〜0.23）で再び大きくなる。終わりの時刻は吸気が長い breath にしかないので、件数が少ない
  - breath 別: breath ごとの MAE の中央値 0.102、90% 点 0.320、99% 点 1.27、最大 14.4。誤差の合計の 13.6% が上位 1% の breath に集中している
  - breath_id の 5 分位別: 0.168〜0.174 で差は小さい（breath_id の範囲で誤差は変わらない）

## 知見の保存（P8）

- 振り返りは `report.md`
- 新しいカード: [K090](../../knowledge/K090-masked-loss-by-model-family.md)（採点区間だけの損失はモデルで向きが逆）、[K091](../../knowledge/K091-sequence-model-vs-row-gbdt-for-history-dependence.md)（系列モデル vs 行単位 GBDT）、[K092](../../knowledge/K092-snap-to-discrete-target-grid.md)（格子への丸め）、[K093](../../knowledge/K093-invert-known-controller-on-grid.md)（制御器の照合）、[K094](../../knowledge/K094-multitask-target-differences-for-sequences.md)（差分の多タスク損失）
- 既存カードへの追記: [K031](../../knowledge/K031-absolute-loss-for-mae.md)（L1 vs L2 の反対向きの観測）、[K013](../../knowledge/K013-categorical-splits-vs-numeric.md)（数値 vs one-hot）

## 実験ログ

詳細は `experiments.jsonl`（`kumite.runs.RunStore` で追記。記録は書き換えず、やり直しは別の run_id）。主要な結果のみ抜粋する。

| run | 変更点（1つだけ） | OOF | Late（Public / Private） | 判定 |
|---|---|---|---|---|
| E00 | Baseline（行単位 LightGBM＋breath 内特徴、L1） | 0.63026 | 0.5876 / 0.5920 | 基準 |
| E01 | 吸気だけで学習 | 0.60561 | | H1 改善（GBDT） |
| E02 | L2 損失 | 0.58449 | | H4 反対（反復の上限に到達） |
| E03 | BiLSTM | 0.19694 | | H2 支持。P4 の勝者 |
| E04 | BiLSTM を吸気だけで学習 | 0.20171 | | H1 悪化（系列モデル） |
| E05 | E03 を格子へ丸める | 0.19554 | | H3 小さく改善（許容差内） |
| P00 | E03 の再実行（P6 の対照） | 0.19694 | | E03 とビット単位で一致 |
| P01 | R・C を one-hot | 0.19925 | | 悪化 |
| P02 | Mixup | 0.21043 | | 悪化 |
| P03 | 差分 1〜4 の多タスク損失 | 0.17862 | | 改善 |
| P05 | P03 を格子へ丸める | 0.17716 | | 改善 |
| P04 | P05 ＋ P 制御の照合 | 0.17180 | 0.1493 / 0.1513（F00） | 改善。最終モデル |
