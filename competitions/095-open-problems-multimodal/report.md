# #095 Open Problems - Multimodal Single-Cell Integration 実験レポート

## 1. 要約

単一細胞マルチモーダル予測（CITE-seq: RNA→140 表面タンパク質、Multiome: ATAC-seq→23,418 遺伝子中 1 細胞 3,512 遺伝子）に対し、ドナー単位 3-fold GroupKFold＋3,512 遺伝子固定マスク（主選定指標）と Forward Temporal 検証（補助診断指標）の 2 軸評価を構築し、Quality Gate v3 の下で P0〜P8 を完遂した。

- **Baseline (`E00`: SVD-128 + Ridge)**: Donor CV `0.825253` / Temporal `0.805202` / Late Public `0.802509` / Private `0.747338`
- **最終選定モデル (`S01`: TF-IDF + CITE 直接対応・高分散遺伝子 + 細胞レベル行統計 5 特徴 + ResidualMLP)**: Donor CV **`0.832882`**（`+0.007629`） / Temporal **`0.813802`**（`+0.008599`） / Late Public **`0.810046`**（**`+0.007537`**） / Private **`0.761257`**（**`+0.013919`**）
- **監査・独立再検証水準**: 勝者 CV（`S01`）・最終 Export（`EXP-FINAL`）ともに `semantic_reverified`、エラー分析（[error_analysis_v1.json](analysis/error_analysis_v1.json)）は `analysis_reproduced`、既存 SVD キャッシュ全 9 ファイルのキャッシュなし独立再計算（[svd_cache_reverification_v1.json](analysis/svd_cache_reverification_v1.json)）は全件 `diff = 0.0`（ビット完全一致）を確認済み。

## 2. 問題構造と検証設計の妥当性

1. **評価遺伝子集合とモダリティ重みの整合**: `evaluation_ids.csv`（65,744,180 行）の全件 EDA により、評価細胞比率は CITE-seq 74.36%（48,663 細胞）：Multiome 25.64%（16,780 細胞）、Multiome の全評価細胞が厳密に 3,512 遺伝子（一様非復元抽出相当）であることを実測した。固定 3,512 遺伝子マスク付き Pearson を主指標としつつ、全 23,418 遺伝子 Pearson を監視した結果、全実験で両者の差は約 `+0.00022` で一貫しており、順位逆転は生じなかった。
2. **2 軸分布シフトと CV–LB 整合性**:

| 評価軸 | `E00` Baseline | `S01` 最終勝者 | 改善幅 (`S01 - E00`) |
|---|---:|---:|---:|
| Donor 3-fold CV（未知ドナー） | 0.825253 | 0.832882 | **+0.007629** |
| Forward Temporal 診断（未来日付） | 0.805202 | 0.813802 | **+0.008599** |
| Kaggle Late Public LB | 0.802509 | 0.810046 | **+0.007537** |
| Kaggle Late Private LB | 0.747338 | 0.761257 | **+0.013919** |

未知ドナー CV・未来日付 Temporal・Public LB・Private LB の 4 軸すべてで改善方向が一致した。P3 の Baseline 提出（`outputs/p3_baseline/e00_submission.csv.zip`）は、`selection-p3.toml`（単独 P3 用の `E00-p3`）での重複学習（約 100 分）を避け、P4 計画で登録・検証済みの `E00` テスト予測成果物から直接生成した（`publish_export` / `audit_export` の `semantic_reverified` は P7 最終提出 `EXP-FINAL` のみで実施しており、P3 Baseline の保証水準とは明確に区別している。ハッシュ対応は [evidence_index_v1.json](analysis/evidence_index_v1.json) に記録）。

## 3. 仮説検証とアブレーションの知見（P4・P6）

- **最大の寄与は非線形モデル構造（H3a: `E02`→`E03`, `+0.005248`, 支持）**: 同じ MSE 損失のまま線形 Ridge を ResidualMLP へ変更するだけで、CITE-seq（`+0.005446`）・Multiome（`+0.004674`）の双方が全 3 fold で大幅に改善した。
- **CITE-seq の直接対応・高分散遺伝子特徴（H2: `E01`→`E02`, `+0.001892`, 方向的中・改善幅未達）**: 140 タンパク質と名前一致する 34 遺伝子＋高分散 128 遺伝子の生発現量を SVD 特徴に結合し、全 3 fold で改善した。ただし CITE 改善幅は `+0.002545` であり、事前基準（`+0.003` 以上）にはわずかに届かなかった。
- **損失関数の単独分離（H3b: `E03` MSE vs `E04` Correlation Loss, `+0.000252`, 支持・小幅）**: 同一 ResidualMLP 上で CITE-seq のみ行単位相関損失へ変えると CITE `+0.000339` と全 3 fold で一貫改善したが、事前契約の許容差 `tolerance = 0.0005` 内のため P4 では単純な `E03` を選定した。
- **TF-IDF（H1: `E00`→`E01`, `+0.000478`, 部分支持・主要予測未達）**: CITE では `+0.000866` 改善した一方、事前予測（`+0.002` 以上・特に Multiome で効果大）に反し、既に正規化済みの Multiome では `-0.000651` と逆方向の変化を観測した。
- **細胞レベル行統計 5 特徴（S1: `S00`→`S01`, `+0.000011`, 部分支持）**: 単一 seed の実験では、超スパースな Multiome（非ゼロ率 2.2%）で全 3 fold 一貫した改善（`+0.000583`、`0.666554`）を観測した一方、CITE では `-0.000186`、統合 OOF 差は `+0.000011`（fold 1 は微減）にとどまった。細胞統計量がバッチシフト耐性を改善したという仮説や、入力次元変化に伴う MLP 初期化・最適化の変動との切り分けは未検証である。
- **低ランクターゲット基底のブロック結合ブレンド（H4: `E05` 不支持 / S2: `S02` 支持・tolerance 内）**:
  - 異なる fold 基底 $(V_1, \mu_1), (V_2, \mu_2)$ を原空間へ展開せずブロック結合で表現する設計により、省容量かつ原空間ブレンドと数値的に厳密一致する実装を検証できた（[K085](../../knowledge/K085-low-rank-target-basis-blend.md)）。
  - 固定等重み（0.5:0.5）ブレンドは、単体差が `0.0055` ある `E02 + E04`（`E05`）では `-0.000499` 低下した一方、単体差が `0.000011` の `S00 + S01`（`S02`）では `+0.000501`（`S01` 比 `+0.000490`、全 3 fold 改善、`0.833372`）を観測した。
  - 事前契約（[selection-p6.toml](selection-p6.toml), `tolerance = 0.0005`）の「最高スコアから許容差以内の先頭候補を採用」規則により、`S02 - S01 = 0.000490 <= 0.0005` かつ `S02 - S00 = 0.000501 > 0.0005` から単体モデル `S01` を最終勝者とした。

## 4. エラー分析（`error_analysis_v1.json` / `analysis_reproduced`）

勝者 `S01` の保存済み OOF 予測から再計算した群別 Pearson 相関は以下の通り。

| 軸 | CITE-seq OOF (`0.8902`) | Multiome OOF 3512 (`0.6666`) |
|---|---|---|
| **Donor 別** | `13176`: 0.8897 / `31800`: **0.8869** / `32606`: 0.8941 | `13176`: 0.6695 / `31800`: **0.6634** / `32606`: 0.6668 |
| **Day 別** | day 2: 0.8914 / day 3: 0.8962 / day 4: **0.8849** | day 2: 0.6819 / day 3: 0.6676 / day 4: 0.6848 / **day 7: 0.6228** |
| **Cell Type 別** | 最高: `HSC` (0.9045), `NeuP` (0.8970)<br>最低: **`EryP` (0.8612)**, `BP` (0.8715) | 最高: `EryP` (0.6861), `MkP` (0.6774)<br>最低: **`BP` (0.6409)**, `MasP` (0.6590) |

- **時間方向の精度低下（特に Multiome day 7）**: 同一ドナー分割内でも Multiome の day 7 で顕著な精度低下（`0.6228`、day 2–4 の `0.668〜0.685` から約 `-0.06`）を観測した。Forward Temporal 診断の Multiome day 7 も `0.6038` と同様の傾向があり、時間方向の分布シフトが Private LB 低下の一因である可能性がある。ただし、細胞種構成比の変化、ドナーと日付の交互作用、バッチ効果、評価遺伝子の違い等との寄与の切り分けは未実施である。
- **細胞種ごとのモダリティ反転**: `EryP` は Multiome では最高精度（`0.6861`）だが CITE-seq では最低精度（`0.8612`）であり、分化系統によるモダリティ間関係の差が示唆される（因果の切り分けは未検証）。

## 5. Quality Gate v3 証跡・独立再検証と未検証事項

- **品質ゲート・証跡一覧**（全ハッシュ・パス・Kaggle 採点記録は [evidence_index_v1.json](analysis/evidence_index_v1.json) に集約）:
  - 派生キャッシュ `sparse_v3`: `evaluation_ids.csv` 全 65,744,180 行を逆変換で独立照合（`verified_csv_rows = 65744180`）。
  - 勝者 CV `S01`・最終 Export `EXP-FINAL`: `verify` / `audit_export` ともに **`semantic_reverified`**（CITE fold 別生予測からの導出一致検査・Multiome `.6f` 提出精度での定数行検査・勝者基底ハッシュ照合を含む）。
  - 分析証跡 [error_analysis_v1.json](analysis/error_analysis_v1.json): **`analysis_reproduced`**。
  - **SVD キャッシュの品質保証強化と独立再検証（P1-1 / P1-2）**:
    - 学習高速化のために導入した `svd_fold_v1` の全 9 ファイル（CITE 入力 3 fold・Multiome 入力 3 fold・Multiome ターゲット 3 fold）を `cache_dir=None` で外側学習行からゼロから独立再計算し、全 9 ファイルおよび `S01/multi_basis.npz` と **`diff = 0.0`（ビット完全一致）** を確認した（[svd_cache_reverification_v1.json](analysis/svd_cache_reverification_v1.json)）。これにより既存 9 実験の成果物にリーク基底が混入していないことを独立に裏付けた。
    - 今後の実行経路（`svd_fold_v2`）は `DerivedAssetStore` 契約へ移行し、入力 CSR ハッシュ・`train_indices_hash`・`n_iter` を含む全実効設定・`SourceSpec`（`src/kumite/*.py` を含む共通基盤と `import_roots=("src", ...)`）・出力 NPZ と `provenance.json` のハッシュを fail-closed 照合する設計へ強化した。
- **未検証・今後の余地**:
  - 複数 seed による再現性確認（特に `S01` の細胞統計量追加と初期化変動の切り分け）。
  - Multiome のみ細胞統計を追加し CITE では除外するモダリティ別特徴最適化、および Multiome 原空間での直接 Correlation Loss 最適化。
  - `S02`（および GBDT・1D-CNN 等との異族アンサンブル）の外部評価。
