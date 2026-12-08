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
- 参考スコア: P5 で上位解法と合わせて確認する（P4 完了まで未調査）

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

## P1 EDA の主な観測

1. **非対称ブロック欠損構造**:
   - 学習データの細胞型別件数: `NK cells` 146、`T cells CD4+` 146、`T regulatory cells` 146、`T cells CD8+` 142（計 4 化合物欠損）、`B cells` 17、`Myeloid cells` 17。
   - `B cells` と `Myeloid cells` は同一の **17 アンカー化合物**（うち 2 種が `control=True`、15 種が `control=False`）を観測しており、残りの非アンカー化合物（128 / 127 種）がテストとなっている。
2. **陽性対照（`control=True`）の極端な振幅とテスト不在**:
   - `control=True` は `Belinostat` と `Dabrafenib` の 2 化合物 × 6 細胞型 = 12 行で、テスト（`id_map.csv`）には **0 件**。
   - 全 0 予測 MRRMSE は `control=True` が **6.6748**、`control=False` が **1.1739** と **5.7 倍**の差がある。
   - また 4 細胞型の `control=False` の中でも、15 アンカー化合物は非アンカー化合物より平均振幅が大きい（例: `NK cells` でアンカー 2.7948 vs 非アンカー 1.1553）。
3. **行単位 RMSE の強い右裾歪み**:
   - 全 614 行のゼロ予測行 RMSE は最小 0.4647・中央値 0.6605・75% 点 0.9208・95% 点 4.3626・最大 20.8164。
   - 値域は `[-180.52, +179.32]`。MSE 損失では最大行が中央値行の約 900 倍の二乗誤差重みを持つ。
4. **強い低ランク構造（SVD 寄与率）**:
   - 18,211 遺伝子の中心化済み分散のうち、上位 5 主成分で **80.85%**（`control=False` 602 行でも 79.06%）、上位 32 主成分で **93.26%**（同 91.22%）、上位 64 主成分で **94.93%** を説明する。
5. **細胞型間の強い非一様相関**:
   - 6 細胞型共通 15 アンカー化合物上での相関は `B cells`↔`NK cells` が **0.751**、`Myeloid`↔`B` が **0.622**、`Myeloid`↔`NK` が **0.597** と高い一方、`T cells CD8+` は `B` (`-0.138`)・`Myeloid` (`-0.194`) と負相関であり、細胞型ごとの応答振幅（std）も `T cells CD8+` 1.66 〜 `Myeloid` 4.76 と大きく異なる。

## 進捗

CV run の公開には Quality Gate v3 を適用する。`quality-gates.toml` と `selection.toml` は学習前に確定済み。

- [x] P0. 参加・評価環境の確認（データ取得、全 0 ダミー提出 Public 0.666 / Private 0.902）
- [x] 学習前に `quality-gates.toml` の特性・不変条件・外部評価を実験設計に合わせて確定する
- [x] P1. 問題設定・EDA（観測構造・分布・SVD・細胞型相関を確認、仮説 H1〜H5 を登録）
- [ ] P2. 検証分割の設計（リーク経路の洗い出し、fold 確定、コア実装・正常/異常対照テスト）
- [ ] P3. Baseline の固定（E00 の CV と初回 Late Submission F00）
- [ ] P4. 自力の仮説検証（上位解法を読む前に E01〜E04 + 診断 E00R）
- [ ] P5. 上位解法の調査（アプローチの異なる上位解法を 2〜3 件。出典の種類を記録）
- [ ] P6. 上位解法の着眼点の再現（1〜3 件をアブレーション）
- [ ] P7. 最終評価・エラー分析（選定モデルの外部評価、`analysis/p7.json`、CV との整合性）
- [ ] P8. 知見の保存（`report.md`、`knowledge/` のカード）

## 検証設計（P2）

- **主分割 `celltype-anchor-v1`**（4-fold Leave-Cell-Type-Anchor 分割、選定に使用）:
  - テストの非対称欠測構造（対象細胞型では 17 アンカー化合物のみ学習し、残り非アンカー化合物を予測、`control=True` は検証に含まれない）を学習データ内で再現する。
  - 4 つの完全観測細胞型（`NK cells`, `T cells CD4+`, `T cells CD8+`, `T regulatory cells`）を fold 0〜3 に 1 つずつ割り当てる。
  - fold $k$ の検証行は「担当細胞型のうち B/Myeloid の 17 アンカー集合に含まれない非アンカー化合物行」（各 fold 129, 129, 127, 129 行、計 **514 行**）。学習行はそれ以外の全 614 − $|V_k|$ 行（担当細胞型のアンカー行＋他 5 細胞型の全行）。
  - 選定は 514 検証行をプールした全体 MRRMSE（`score_basis = "pooled"`）、実質同点許容差 `0.005`、優先順は単純さ順（`E00` → `E01` → `E02` → `E03` → `E04`）。
- **診断分割 `random-kfold-v1`**（選定外・`E00R` 専用）:
  - 同一の 514 非アンカー行を seed=42 でランダム 4-fold に分割（アンカー・B/Myeloid 計 100 行は常時学習側）。主分割と同じ評価対象 514 行で比較し、非対称外挿を無視したランダム分割の楽観バイアスを定量化する。
- **リーク防止**:
  - 検証対象 `(cell_type, sm_name)` ペアは学習側に一切存在しないことを不変条件 `split_no_target_celltype_compound_overlap` で検査する。
  - SVD・TF-IDF・スケーラー・NN 学習など全変換は外側学習 fold のみで fit し、`feature_label_independence`（`kumite.checks.check_label_independence`）で外側検証ラベル改変時の入力不変性を検証する。

## 仮説（学習前に登録）

| # | 仮説 | 根拠（EDA） | 出所 | 結果 |
|---|---|---|---|---|
| H1 | `E00` の学習データから `control=True` の 12 行（`Belinostat`, `Dabrafenib`）を除外すると MRRMSE が改善（低下）する（`E01`） | `control=True` はテストに 0 件かつゼロ予測 MRRMSE が 6.67（通常の 5.7 倍）で、MSE 学習時の細胞型主効果を極端に歪める | 自力 | 未実施 |
| H2 | 18,211 出力を外側学習行の `TruncatedSVD(k=32)` 低ランク空間で予測して逆変換すると MRRMSE が改善（低下）する（`E02`） | 上位 32 主成分だけで分散の 93.3% を説明し、高周波ノイズへの小標本過適合を抑制できる | 自力 | 未実施 |
| H3 | One-Hot 入力に fold-local の `SMILES` 文字 2–5 gram TF-IDF を追加すると MRRMSE が改善（低下）する（`E03`） | One-Hot では化合物間が直交するが、部分構造類似性を共有することで未知細胞型への外挿分散が減る | 自力 | 未実施 |
| H4 | MSE ではなく行単位 MRRMSE 損失を直接最適化する PyTorch MLP に変えると MRRMSE が改善（低下）する（`E04`） | 行 RMSE の右裾が極めて重く（中央値 0.66、最大 20.8）、MSE は大振幅行に約 900 倍の重みを与えるため指標と不整合 | 自力 | 未実施 |
| H5 | 同一 514 行のランダム分割（`E00R`）は主分割 `celltype-anchor-v1`（`E00`）より楽観的（MRRMSE が低く）に見える | 同一細胞型の他非アンカー化合物の応答分布が学習側に入り、未知細胞型外挿の難しさを過小評価する | 自力（K011 発展） | 未実施 |

## 実験ログ

詳細は `experiments.jsonl`（`kumite.runs.RunStore` で追記）。

| run | 変更点（1つだけ） | OOF MRRMSE | Late (Public / Private) | 判定 |
|---|---|---|---|---|
| P0-dummy | 全 0 定数予測（疎通確認・選定外） | — | 0.666 / 0.902 | 疎通確認 |
| E00 | Baseline（One-Hot + Multi-Output Ridge） | 未実施 | 未実施 | 基準 |
