# #098 NeurIPS 2024 - Predict New Medicines with BELKA

- URL: https://www.kaggle.com/competitions/leash-BELKA
- カテゴリ: G / 難度: 4 / 計算負荷: L
- 今回の比較実験テーマ: 分子表現・ECFP vs SMILES 系列 vs GNN（ビルディングブロック OOD 汎化）
- 深さ: **Standard**
- 作業ブランチ: `feature/comp-098-leash-belka`（分岐元: `main` / `61f4c76`）

## コンペ概要

**トリアジン骨格に 3 つのビルディングブロックを結合した低分子化合物（SMILES）から、3 種類のタンパク質（BRD4 / HSA / sEH）への結合有無を予測するマルチラベル二値分類コンペ。**

- 分野: 科学・バイオ（ケモインフォマティクス・分子表現学習）
- 主催: Leash Biosciences（NeurIPS 2024 Dataset & Benchmark Track）
- 背景（なぜこの予測が必要か）: DNA-Encoded Chemical Library（DEL）スクリーニングの大規模データから、未合成・未知構成要素の低分子の結合性を仮想スクリーニングで高精度に予測し、創薬探索を高速化するため。
- 予測するもの: テスト分子×対象タンパク質ペアごとの結合確率 `binds ∈ [0, 1]`（1,674,896 行）。
- 入力: 3 つのビルディングブロック SMILES（`buildingblock1_smiles`, `buildingblock2_smiles`, `buildingblock3_smiles`）、完成分子 SMILES（`molecule_smiles`、全分子に DNA リンカー `[Dy]` を含む）、対象タンパク質名（`BRD4`, `HSA`, `sEH`）。

## 基本情報（P0 で記入）

- 評価指標: Mean Average Precision（mAP、3 タンパク質ごとの Average Precision の平均）
- 提出形式: File 提出（`id,binds`、1,674,896 行）
- Late Submission 可否: **可能**（P0 ダミー定数 `0.005` 提出で採点確認済み: Public `0.02346` / Private `0.01501`、選定候補外）
- データ概要:
  - `train.parquet`（3.76 GB）: 295,246,830 行 = **98,415,610 分子 × 3 タンパク質**（欠損ゼロ、`id % 3` で `0: BRD4`, `1: HSA`, `2: sEH` に厳密整列）。陽性率は `BRD4: 0.4643%`（456,964 件）、`HSA: 0.4150%`（408,410 件）、`sEH: 0.7362%`（724,532 件）。
  - `test.parquet`（30.2 MB）: 1,674,896 行（ユニーク分子 878,022 件）。
  - **BB 構成と OOD 構造（EDA の重要発見）**:
    - 学習データの BB ユニーク数は `BB1 = 271`, `BB2 = 693`, `BB3 = 872`。**BB2 と BB3 は 691 種が重複する共通プール**（`BB2 ∪ BB3 = 874` 種、BB1 との重複は 0）。
    - テストデータは「3 BB すべて学習既出（`share`: 1,107,117 行, **66.10%**）」と「3 BB すべて学習未知（`non-share`: 567,779 行, **33.90%**）」に完全に二分され、中間（1〜2 BB のみ既出）は **0 行**。
    - `molecule_smiles` の長さは最小 36・最大 142 文字、出現文字種は 36 文字。

## 進捗

CV run の公開には Quality Gate v3 が必須である。手順は [Quality Gate 仕様](../../docs/agent/experiment-quality-gates.md)。

- [x] P0. 参加・評価環境の確認（Rules 承諾、データ取得、ダミー提出で採点確認: Public `0.02346` / Private `0.01501`）
- [x] 学習前に `quality-gates.toml` の特性・不変条件・外部評価を実験設計に合わせて確定する
- [x] P1. 問題設定・EDA（予測仮説を 5 件設定、DerivedAssetStore による 60 万分子スナップショット構築完了）
- [x] P2. 検証分割の設計（BB1 + BB2∪BB3 共通プール 5-fold `bb-group-v1`、`share 66.7% : non-share 33.3%`、事前選定計画 `selection.toml` 固定）
- [ ] P3. Baseline の固定（`E00` 実行と初回 Late Submission）
- [ ] P4. 自力の仮説検証（`E01`〜`E05` + 診断ランダム分割比較）
- [ ] P5. 上位解法の調査（アプローチの異なる上位解法を 2〜3 件。出典の種類を記録）
- [ ] P6. 上位解法の着眼点の再現（1〜2 件をアブレーション）
- [ ] P7. 最終評価・エラー分析（事前に決めたモデルの外部評価と CV との整合性、`analysis/p7.json`）
- [ ] P8. 知見の保存（`report.md`、`knowledge/` のカード）

## 仮説（実験前に設定）

| # | 仮説 | 根拠（EDA） | 出所（自力 / 上位解法） | 結果 |
|---|---|---|---|---|
| H1 | BB 単位 ECFP4（`E00`）に対し、完成分子 ECFP4（`E01`）は結合部周辺の局所環境を表現できるため、`share` と `non-share` の双方で mAP が改善する | 3 つの BB がトリアジン骨格に結合する反応部位周辺の構造が結合親和性に寄与する | 自力 | 未検証 |
| H2 | 同一の完成分子 ECFP4 入力でも、3 タンパク質独立 GBDT（`E01`）より 3 出力同時学習 MLP（`E02`）の方が共有表現と連続補間により `non-share` mAP が改善する | 3 タンパク質間で共通の化学骨格・同時陽性分子が存在し、樹形モデルの軸平行分割は未知 BB 空間で外挿が弱い | 自力 | 未検証 |
| H3 | 固定ハッシュの ECFP4（`E02`）に比べ、SMILES 文字トークン列を直接学習するマルチスケール 1D-CNN（`E03`）は部分構造の順序・大域パターンを捉え全体 mAP が向上する | SMILES 長は最大 142 文字・語彙 36 文字とコンパクトで、長距離の部分構造配置が直接入力可能 | 自力 | 未検証 |
| H4 | 文字列順序に依存しない分子グラフ MPNN（`E04`）は、未知 BB（`non-share`）で SMILES 記法揺れの影響を受けにくく、ECFP4 / 1D-CNN との異種表現ブレンド（`E05`）で全体 mAP が単体最良を上回る | テストの 33.9% が全 BB 未知の OOD であり、表現バイアスの異なるモデル統合が有効になりやすい | 自力 | 未検証 |
| H5 | ランダム分子分割（`random-mol-v1`）は BB 共有により `bb-group-v1` より大きく楽観的な CV を示し、特に `non-share` 性能の差を覆い隠す（K011 の再検証） | ランダム分割ではほぼ全 BB が train/val に重複出現するため | 自力 | 未検証 |

## 実験ログ

詳細は `experiments.jsonl`（`kumite.runs.RunStore` で追記）。主要な結果のみ抜粋する。

| run | 変更点（1つだけ） | OOF mAP | share mAP | non-share mAP | Late (Pub/Priv) | 判定 |
|---|---|---|---|---|---|---|
| E00 | Baseline: BB 対称 ECFP4 + LightGBM | - | - | - | - | 基準 |
