# #096 Open Problems – Single-Cell Perturbations

- URL: https://www.kaggle.com/competitions/open-problems-single-cell-perturbations
- カテゴリ: G / 難度: 5 / 計算負荷: XL（`de_train.parquet` 中心の実験は軽量）
- 今回の比較実験テーマ: 摂動の外挿・細胞型一般化（非対称ブロック欠損下の未知細胞型×化合物外挿と 18,211 次元超多出力回帰）
- 深さ: Standard
- 作業ブランチ: `feature/comp-096-single-cell-perturbations`（分岐元: `origin/main`）

## コンペ概要

ヒト末梢血単核球（PBMC）の 6 細胞型に低分子化合物を投与したときの遺伝子発現変化（18,211 遺伝子の differential expression）を入力・学習し、未観測の細胞型（B cells / Myeloid cells）×化合物ペアに対する発現変化を予測する。

- 分野: バイオ・テーブルデータ（超多出力回帰・ドメイン外挿）
- 主催: Open Problems in Single-Cell Analysis（NeurIPS 2023 Competition Track）
- 背景: 実験コストの高い全細胞型×全化合物の網羅的スクリーニングを、一部細胞型での観測から未知細胞型へ外挿予測する
- 予測するもの: 255 件の `(cell_type, sm_name)` ペアそれぞれに対する 18,211 遺伝子の発現変化値
- 入力: `de_train.parquet`（614 行 × メタ 5 列 + 遺伝子 18,211 列）、`id_map.csv`（255 行 × 3 列）、`sample_submission.csv`、および単一細胞メタ・カウントデータ（`adata_*`, `multiome_*`）
- 開催期間: 2023 年秋（NeurIPS 2023、提出期限 2023-11-30）

## 基本情報（P0 で記入）

- 評価指標: **MRRMSE**（Mean Row-wise Root Mean Squared Error、小さいほど良い）。各テスト行 $i$ の 18,211 遺伝子にわたる RMSE を求め、全行で平均する。
- 提出形式: **File 提出**（`submission.csv`, 255 行 × `id` + 18,211 遺伝子列）。`id_map.csv` の `id` 順および `sample_submission.csv` の列順と完全一致が必要。
- Late Submission 可否: **可**（2026-12-08 に `dev submit 96` で採点完了を確認）。
- ダミー提出（全行・全遺伝子 `0.0`、`outputs/p0-dummy.csv`）: **Public 0.666 / Private 0.902**（MRRMSE）。
- データ概要（ローカル観測 SHA-256 先頭 16 桁）:
  - `de_train.parquet`: 92,135,550 B (`b5fa2f763dd98b76…`)、614 行 × 18,216 列（メタ 5 列 `cell_type`, `sm_name`, `sm_lincs_id`, `SMILES`, `control` + 遺伝子 18,211 列、NaN/Inf なし）
  - `id_map.csv`: 6,723 B (`ea9ee2c41591d85f…`)、255 行（`B cells` 128 行、`Myeloid cells` 127 行、ユニーク化合物 129 種。全化合物が `de_train` の他 4 細胞型に存在、学習との `(cell_type, sm_name)` 重複は 0 件）
  - `sample_submission.csv`: 18,711,844 B (`c3856712c870eb28…`)、255 行 × 18,212 列（遺伝子列順は `de_train.parquet` と完全一致）
  - 付属ファイル: `adata_train.parquet` (1,679.9 MB), `adata_obs_meta.csv` (35.5 MB), `adata_excluded_ids.csv` (96.3 MB), `multiome_train.parquet` (2,437.2 MB), `multiome_obs_meta.csv` (0.9 MB), `multiome_var_meta.csv` (12.5 MB)

## 再現コマンド

- P3〜P4: `uv run python competitions/096-open-problems-single-cell-perturbations/src/experiment.py --recipe E00`（`E00`〜`E04`、診断は `--recipe E00 --split random-kfold-v1`、再実行は `--attempt r2`、選定 `--select`、export `--export F-P4 --receipt outputs/selection-p4.json`）
- P4 診断対照（K076 因果切り分け）: `uv run python competitions/096-open-problems-single-cell-perturbations/src/diag_e04d.py`（`E04D`: `E04` 同型 MLP + MSE 損失）
- P6（厳密内側 5-fold OOF 版 `P6-r2`）: `uv run python competitions/096-open-problems-single-cell-perturbations/src/p6_experiment.py --recipe P6A-r2`（`P6A-r2` / `P6B-r2` / `P6AB-r2`、選定 `--select`、export `--export F-P6-r2 --receipt outputs/selection-p6-r2.json`）
- P7 集計（既定は非上書きの検証専用）:
  - 検証（既定）: `uv run python competitions/096-open-problems-single-cell-perturbations/src/analyze.py --verify`
  - 初回生成・明示更新: `uv run python competitions/096-open-problems-single-cell-perturbations/src/analyze.py --write`
- 再現性の注意: 異なる実行環境（CPU vs CUDA・PyTorch/CUDA バージョン差）では再学習結果のビット一致は保証されないため、保存済み成果物の意味的再検証（`semantic_reverified`）と原始入力からの再学習再現は区別して扱う。新規 run（`E04D` 以降）には学習デバイス・PyTorch/CUDA/NumPy 版・deterministic 設定を `params.runtime_env` へ記録する。

## P1 EDA の主な観測

1. **非対称ブロック欠損構造**:
   - 学習データの細胞型別件数: `NK cells` 146、`T cells CD4+` 146、`T regulatory cells` 146、`T cells CD8+` 142（4 化合物欠損）、`B cells` 17、`Myeloid cells` 17。
   - `B cells` と `Myeloid cells` は同一の **17 アンカー化合物**（うち 2 種が `control=True`、15 種が `control=False`）を観測しており、残りの非アンカー化合物（128 / 127 種）がテストとなっている。
2. **陽性対照（`control=True`）の極端な振幅とテスト不在**:
   - `control=True` は `Belinostat` と `Dabrafenib` の 2 化合物 × 6 細胞型 = 12 行で、テスト（`id_map.csv`）には **0 件**。
   - 全 0 予測 MRRMSE は `control=True` が **6.6748**、`control=False` が **1.1739** と **5.7 倍**の差がある。
   - 4 細胞型の `control=False` の中でも、15 アンカー化合物は非アンカー化合物より平均振幅が大きい（例: `NK cells` でアンカー 2.7948 vs 非アンカー 1.1553）。
3. **行単位 RMSE の強い右裾歪み**:
   - 全 614 行のゼロ予測行 RMSE は最小 0.4647・中央値 0.6605・75% 点 0.9208・95% 点 4.3626・最大 20.8164。値域は `[-180.52, +179.32]`。
4. **強い低ランク構造（SVD 寄与率）**:
   - 18,211 遺伝子の中心化済み分散のうち、上位 5 主成分で **80.85%**（`control=False` 602 行でも 79.06%）、上位 32 主成分で **93.26%**（同 91.22%）、上位 64 主成分で **94.93%** を説明する。
5. **細胞型間の強い非一様相関**:
   - 共通 15 アンカー化合物上での相関は `B cells`↔`NK cells` が **0.751**、`Myeloid`↔`B` が **0.622**、`Myeloid`↔`NK` が **0.597** と高い一方、`T cells CD8+` は `B` (`-0.138`)・`Myeloid` (`-0.194`) と負相関で振幅（std 1.66 vs Myeloid 4.76）も大きく異なる。

## 進捗

CV run・export の公開には Quality Gate v3 を適用し、全 run で `semantic_reverified`、全 export で `export_reload` パリティ＋`semantic_reverified`、`analysis/p7.json` で正本データハッシュ照合込みの `analysis_reproduced` を確認済み。

- [x] P0. 参加・評価環境の確認（データ取得、全 0 ダミー提出 Public 0.666 / Private 0.902）
- [x] 学習前に `quality-gates.toml` の特性・不変条件・外部評価を実験設計に合わせて確定する
- [x] P1. 問題設定・EDA（観測構造・分布・SVD・細胞型相関を確認、仮説 H1〜H5 を登録）
- [x] P2. 検証分割の設計（`celltype-anchor-v1`・`random-kfold-v1` 確定、正常・異常対照テスト 13 件 PASS、学習前コミット `2b9ee0c`）
- [x] P3. Baseline の固定（`E00` CV 1.526703）
- [x] P4. 自力の仮説検証（`E01`〜`E04` + 診断 `E00R` + 因果切り分け診断 `E04D`。選定は `E04` 1.167209、`F-P4` Late Public 0.658 / Private 0.885）
- [x] P5. 上位解法の調査（1 位・2 位・3 位の本人公開 GitHub リポジトリを確認）
- [x] P6. 上位解法の着眼点の再現（`P6A` 0.933250・`P6B` 1.195503・`P6AB` 0.929976。許容差 0.005 内で単純さ順により `P6A` を選定、`F-P6` Late Public 0.623 / Private 0.839）
- [x] P7. 最終評価・エラー分析（`analysis/p7.json` `analysis_reproduced` 検証完了）
- [x] P8. 知見の保存（`report.md`、`K011` 追記、`K076`・`K077` 新設）

## 検証設計（P2）と CV・本番の構造差

- **主分割 `celltype-anchor-v1`**（4-fold Leave-Cell-Type-Anchor 分割、選定に使用）:
  - 4 つの完全観測細胞型（`NK cells`, `T cells CD4+`, `T cells CD8+`, `T regulatory cells`）を fold 0〜3 に 1 つずつ割り当て、担当細胞型の非アンカー化合物行（129, 129, 127, 129 行、計 **514 行**、`control=True` なし）を検証、残り全行（担当細胞型の 17 アンカー行＋他 5 細胞型の全行）を学習とする。
  - 選定は 514 検証行のプール MRRMSE（`score_basis = "pooled"`）、実質同点許容差 `0.005`、優先順は単純さ順（P4: `E00`→`E01`→`E02`→`E03`→`E04`、P6: `P6A`→`P6B`→`P6AB`）。
- **主 CV と本番テストの構造差（留保事項）**:
  - **化合物側の観測細胞型数の差**: `P6A` の `sm_name` 別ターゲット統計量は、外側 CV では通常 **3 細胞型**（担当細胞型を 1 つ隠すため）から算出されるのに対し、本番推論（B cells / Myeloid cells）では通常 **4 細胞型**（NK・T 細胞 4 種すべて）から算出される。
  - **評価対象細胞型ドメインの差**: 主 CV の評価対象は NK・T 細胞系 4 種である一方、本番テストは B cells・Myeloid cells の 2 種であり生物学的な応答分布が異なる。実際、`E04→P6A` の改善率は主 CV で 20.0%、Late Private で 5.2% であり（`zero→P6A` は主 CV 7.3%、Late Private 7.0%）、主 CV の改善幅をそのまま本番へ外挿することはできない。
  - **Bootstrap の推定範囲**: 化合物クラスタ bootstrap（129 化合物クラスタ）は同一化合物内の細胞型間相関を考慮しているが、未知細胞型への一般化不確実性までは推定していない（評価対象細胞型は 4 種のみ）。
- **診断分割 `random-kfold-v1`**（選定外・`E00R` 専用）:
  - 同一の 514 非アンカー行を seed=42 でランダム 4-fold に分割（アンカー・B/Myeloid 計 100 行は常時学習側）。
- **リーク防止と保証範囲**:
  - `split_no_target_celltype_compound_overlap` で検証/テスト対象 `(cell_type, sm_name)` の学習非混入を検査。
  - `feature_label_independence`（`kumite.checks.check_label_independence`）で各 fold の外側検証ラベル改変時に特徴量が `atol=0.0` で不変であることを検査。
  - **P6 ターゲット統計量の保証範囲（旧 `P6A` vs 新 `P6A-r2`）**:
    - 旧 `P6A`/`P6AB`（historical verdict）は外側検証ラベルからは独立（`atol=0.0`）である一方、学習 fold 全体で中心化・SVD 射影・標準化を行ってからグループ集計時のみ自身を除外していたため、学習行自身のターゲットが 3 経路で間接影響していた。
    - Codex レビュー対応後の `src/p6_experiment.py`（`P6-r2`）では、中心化・SVD・決定的符号正規化・グループ統計量・標準化のすべてを内側 5-fold OOF（$T_m = T \setminus I_m$）で完全分離し、外側検証ラベル独立性に加えて学習行自身のラベル改変に対する `atol=0.0` 不変性も `feature_label_independence` および `test_p6_strict_inner_oof_is_invariant_to_self_and_outer_labels` で検証している。

## 仮説と検証結果

| # | 仮説 | 根拠（EDA） | 出所 | 結果 |
|---|---|---|---|---|
| H1 | `E00` の学習から `control=True`（12 行）を除外すると MRRMSE が改善する（`E01`） | テストに 0 件かつゼロ予測 MRRMSE 6.67（通常の 5.7 倍）で MSE の細胞型主効果を歪める | 自力 | **的中**。1.526703 → **1.393504**（差 −0.133198、化合物クラスタ 95% CI `[-0.1673, -0.0961]`）。T 細胞 3 種で改善、NK は +0.104 悪化 |
| H2 | 18,211 出力を fold-local `TruncatedSVD(k=32)` 低ランク空間で予測すると改善する（`E02`） | 上位 32 主成分で分散 93.3% を説明しノイズ過適合を抑えられる | 自力 | **的中**。1.526703 → **1.511278**（差 −0.015424、95% CI `[-0.0172, -0.0136]`、全 4 fold 一貫改善） |
| H3 | One-Hot に fold-local `SMILES` 文字 2–5 gram TF-IDF を追加すると改善する（`E03`） | 類似構造化合物間の情報共有で外挿分散が減る | 自力 | **外れ**。1.526703 → **1.543934**（差 +0.017232、95% CI `[+0.0138, +0.0209]`）。NK のみ改善し他 3 細胞型で悪化（2,048 次元追加と固定 `alpha=1.0` の影響は未切り分け） |
| H4 | MSE Ridge（`E00`）から行単位 MRRMSE 損失の PyTorch MLP（`E04`）に変えると MRRMSE が改善する | 行 RMSE の右裾が重く（中央値 0.66、最大 20.8）MSE と不整合 | 自力 | **複合変更として的中、さらに診断 `E04D` で損失関数の主寄与を実証**。`E00` 1.526703 → `E04` **1.167209**（総差 −0.359493）。同型 MLP+MSE 対照 `E04D` は **1.401888** であり、モデル族変更（`E00→E04D`: −0.124814、95% CI `[-0.1853, -0.0639]`）と純粋な損失関数変更（`E04D→E04`: **−0.234679**、95% CI `[-0.2590, -0.2098]`、全改善の 65.3%）の両方が有意に寄与。Late Public 0.658 / Private 0.885 |
| H5 | 同一 514 行のランダム分割（`E00R`）は主分割（`E00`）より楽観的に見える | 同一細胞型の他非アンカー化合物の応答分布が学習側に入る | 自力（K011 発展） | **的中**。主分割 1.526703 vs ランダム分割 **1.070667**（−0.456036 の大きな楽観バイアス） |

## 上位解法（P5 調査）

出典はすべて本人の公開 GitHub リポジトリ（検索結果に基づく構成要約、第三者ブログより本人コード・README を優先）。

1. **1 位**（[Jean-KOUAGOU/1st-place-solution-single-cell-pbs](https://github.com/Jean-KOUAGOU/1st-place-solution-single-cell-pbs)、本人リポジトリ）:
   - `cell_type`・`sm_name` の One-Hot に加え、グループ別のターゲット統計量（mean / std / 25% / 50% / 75% 分位点）とテキスト・化学埋め込み（SMILES / ChemBERTa 等）を結合。
   - 1D-CNN・LSTM・GRU など複数 NN アーキテクチャを 5-fold CV で学習し、MSE / MAE / BCE / LogCosh 等の複合損失と重み付きアンサンブルを採用。
2. **2 位**（[Eliorkalfon/single_cell_pb](https://github.com/Eliorkalfon/single_cell_pb)、本人リポジトリ）:
   - Target Encoding、K-Means による分布変換、PyTorch Transformer 系モデル＋Lion オプティマイザを用いた設定駆動パイプライン。
3. **3 位**（[okon2000/single_cell_perturbations](https://github.com/okon2000/single_cell_perturbations)、本人リポジトリ）:
   - 2 段階構成（Stage 1 の基本 NN モデル → Stage 2 で `id_map.csv` に対する疑似ラベルを用いた微調整）とマルチモデル重み付きアンサンブル。

## P6 計画と結果

P4 勝者 `E04`（One-Hot + MLP + MRRMSE 損失、CV 1.167209）を起点とし、事前計画 `selection-p6.toml`（コミット `99c8a12`、historical verdict）と、Codex レビュー指摘を受けて中心化・SVD・グループ統計量・標準化をすべて内側 5-fold OOF で完全分離した新計画 `selection-p6-r2.toml`（コミット `12c39cd` / `3508842`）の 2 系統でアブレーションした。

- **旧構成（`selection-p6.toml`、fold-local SVD＋グループ集計時 LOO、historical verdict）**:
  - `P6A`: **0.933250**（`E04` から **−0.233959**、化合物クラスタ 95% CI `[-0.2591, -0.2085]`）、`P6B`: **1.195503**、`P6AB`: **0.929976**（2×2 交互作用対比 −0.031568、95% CI `[-0.0385, -0.0246]`）。許容差 0.005 内で `P6A` を選定し、`F-P6` Late は **Public 0.623 / Private 0.839**（`F-P4` 0.658 / 0.885 から Public −0.035・Private −0.046）。
- **厳密内側 5-fold OOF 版（`selection-p6-r2.toml`、学習行自己ラベル完全独立 `atol=0.0`）**:
  - `P6A-r2`: **1.309242**（`E04` から **+0.142033** 悪化、化合物クラスタ 95% CI `[+0.0999, +0.1855]`。旧 `P6A` から +0.375992、95% CI `[+0.3416, +0.4169]`）。
  - `P6B-r2`（ターゲット統計量なし・対照）: **1.195503**（旧 `P6B` とビット一致）。
  - `P6AB-r2`（組み合わせ）: **1.289542**（`P6A-r2` から −0.019700、95% CI `[-0.0232, -0.0163]`）。
  - `selection-p6-r2.toml` の 3 候補中では **`P6B-r2` が選定**され、`F-P6-r2` の Late は **Public 0.657 / Private 0.881**（`F-P4` 0.658 / 0.885 とほぼ同等）。
  - **差の解釈（未切り分け）**: 旧 `P6A`（CV 0.9333・Late Private 0.839）と新 `P6A-r2`（CV 1.3092）の差には、(1) 学習行の自己ラベル間接依存の除去と、(2) 内側 5-fold ごとに独立に 32 次元 SVD 基底を学習したことによる主成分の回転・座標系非整合（および推論時全体 SVD との座標ズレ）の 2 要因が同時に変わっており、個別寄与は未切り分けである。

## 実験ログ抜粋

全 run は Quality Gate v3（`semantic_reverified`）で公開済み。数値は `analysis/p7.json`（`analysis_reproduced`）と完全一致。

| run | 変更点（1つだけ） | OOF MRRMSE | 細胞型別（NK / CD4+ / CD8+ / Treg） | Late (Public / Private) | 判定 |
|---|---|---|---|---|---|
| zero（参考） | 全 0 定数予測（514 非アンカー行 / P0 ダミー提出） | 1.006599 | 1.1553 / 1.0389 / 0.7933 / 1.0356 | 0.666 / 0.902（P0） | 疎通基準 |
| E00 | Baseline: One-Hot + Multi-Output Ridge (`alpha=1.0`) | 1.526703 | 1.9745 / 1.4939 / 1.2313 / 1.4026 | — | 基準 |
| E01 | `E00` から `control=True`（12 行）を学習除外 | 1.393504 | 2.0787 / 1.2544 / 0.9767 / 1.2578 | — | 改善（不採用） |
| E02 | `E00` の出力を fold-local `TruncatedSVD(k=32)` 圧縮 | 1.511278 | 1.9651 / 1.4931 / 1.2050 / 1.3772 | — | 改善（不採用） |
| E03 | `E00` に fold-local `SMILES` char 2–5 gram TF-IDF 追加 | 1.543934 | 1.9357 / 1.5129 / 1.3088 / 1.4147 | — | 悪化（不採用） |
| E04 | `E00` と同入力で行単位 MRRMSE 損失 PyTorch MLP | 1.167209 | 1.6623 / 1.1071 / 0.8908 / 1.0044 | 0.658 / 0.885（`F-P4`） | **P4 選定** |
| E04D | 診断対照: `E04` 同型 MLP で損失関数のみ MSE へ変更 | 1.401888 | 2.0823 / 1.2529 / 1.0712 / 1.1961 | — | 診断（K076 因果検証） |
| E00R | 診断: `E00` を同一 514 行の `random-kfold-v1` で評価 | 1.070667 | 1.2005 / 1.0292 / 0.9050 / 1.1453 | — | 診断（選定外） |
| P6A | `E04` + fold-local SVD＋グループ集計時 LOO ターゲット統計量 | **0.933250** | 1.0294 / 0.9667 / 0.7859 / 0.9487 | **0.623 / 0.839**（`F-P6`） | **P6 選定（historical）** |
| P6B | `E04` の損失を `0.5*MRRMSE + 0.5*LogCosh` に変更 | 1.195503 | 1.7253 / 1.1477 / 0.8811 / 1.0231 | — | 悪化（不採用） |
| P6AB | `P6A` + `P6B` の組み合わせ | 0.929976 | 1.0294 / 0.9586 / 0.7854 / 0.9443 | — | 許容差 0.005 内で `P6A` 優先 |
| P6A-r2 | `E04` + 厳密内側 5-fold OOF（中心化/SVD/統計/標準化を全分離） | 1.309242 | 1.9574 / 1.1181 / 1.0093 / 1.1475 | — | 悪化（不採用） |
| P6B-r2 | `P6-r2` 対照: ターゲット統計量なし + `MRRMSE+LogCosh` | 1.195503 | 1.7253 / 1.1477 / 0.8811 / 1.0231 | 0.657 / 0.881（`F-P6-r2`） | **P6-r2 選定** |
| P6AB-r2 | `P6A-r2` + `P6B-r2` の組み合わせ | 1.289542 | 1.8189 / 1.1141 / 1.0444 / 1.1770 | — | 悪化（不採用） |

## レビュー後の修正（2026-12-08）

レビュー指摘および PR 上の Codex 指摘を受け、既存の 9 件の CV run・`F-P4`・`F-P6`・Late スコア・historical verdict はそのまま維持したうえで、以下を修正・追加した。

- **P1-1 および PR Codex 指摘（厳密な内側 fold OOF 化と別 run 再評価）**: `src/p6_experiment.py` で中心化・SVD（グラム行列 `eigh`）・決定的符号正規化・グループ統計量・標準化のすべてを内側 5-fold OOF（$T_m = T \setminus I_m$）で完全分離する `fit_target_stats_inner_oof()` へ刷新し、学習行自己ラベル改変に対する `atol=0.0` 不変性テストと旧構成（全行中心化・SVD）の異常対照テストを追加。新計画 `selection-p6-r2.toml` で `P6A-r2`（1.309242）・`P6B-r2`（1.195503、`F-P6-r2` Late Public 0.657 / Private 0.881）・`P6AB-r2`（1.289542）を公開・再検証し、旧 `P6A` との差と未切り分け要因を `report.md`・`K077`（状態: 条件付き）へ記録。
- **P2-1（`E04` 因果切り分け診断 `E04D`）**: `src/diag_e04d.py` により `E04` と同型 MLP・同一設定で損失関数だけを MSE に変更した診断 run `E04D`（OOF 1.401888）を追加実行し、モデル族変更（−0.1248）と損失関数変更（−0.2347）を切り分けて K076 を補強。
- **P2-2 / P2-3（P7 入力データ固定と検証モード分離）**: `src/analyze.py` に正本データの `data_hash`・`data_file_hashes` 固定と再検証時一致照合を追加し、CLI を既定の検証専用（`--verify`）と明示生成（`--write`）へ分離。
- **P2-4（CV・本番構造差の明記）**: `sm_name` 統計量の参照細胞型数（CV 3 種 vs 本番 4 種）、評価対象ドメイン差、および化合物クラスタ bootstrap の推定範囲を明記。
- **P3-1 / P3-2（提出 ID の整数型厳密検査・実行環境証跡）**: `read_submission_matrix()` で小数・非整数 ID を拒否する検査と異常対照テストを追加し、`runtime_environment_info()` でデバイス・ライブラリ版・deterministic 設定を実行証跡へ記録するよう拡張。
