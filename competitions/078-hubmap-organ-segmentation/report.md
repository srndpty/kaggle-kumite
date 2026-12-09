# #078 HuBMAP + HPA - Hacking the Human Body 振り返りレポート

## 1. 問題設定とデータ構造

5 臓器（`kidney`, `prostate`, `largeintestine`, `spleen`, `lung`）の高解像度病理組織切片画像（`.tiff`、主に 3000×3000）から、機能組織単位（FTU）の二値マスクを予測するセマンティックセグメンテーション課題。公式評価指標は画像単位 Mean Dice Coefficient（両空 = 1.0）、提出形式は 1 始まり列優先（`order="F"`）RLE。

P0〜P1 の確認で判明した重要特性は以下の 3 点である。

1. **Code Competition による外部評価制約**: P0 で Kaggle CLI 直接提出が `400 Client Error: Bad Request` で拒否されることを確認した。Quality Gate v3 規約に従い `external_evaluation = "unavailable"`・`uses_holdout = true` として、ドナー代理グループ単位の隔離ホールドアウト（76 枚・8 ドナー代理グループ）とローカル `test.csv`（`10078.tiff`）の提出 CSV 再生検証で代替評価した（隠しテスト検証済みとは明確に区別する）。
2. **ドナー代理グループ構造（リーク経路）**: 学習 351 枚に対し `(organ, age, sex)` の組は **37 グループ**（各臓器 7〜8 グループ、最大 23 枚/グループ）のみである。真のドナー ID ではなく代理変数（異なるドナーの偶発一致や同一ドナーの別臓器分離の可能性はある）だが、同一ドナーの複数コア切片によるリークを抑制するため、全 351 枚をこのグループ単位で CV 開発セット（275 枚・29 グループ、5-fold 層化グループ CV）と隔離ホールドアウト（76 枚・8 グループ）へ厳密に直和分割した（`split_version = "donor-group-holdout20-cv5-v1"`）。
3. **臓器間の極端な前景面積差とドメインシフト**: 学習は全件 `HPA`（`pixel_size = 0.4` μm）である一方、公開テストサンプル `10078` は `Hubmap`（`pixel_size = 0.4945` μm, `2023×2023`）。さらに前景画素率は `lung` 2.08%（最小 0.073%）〜 `largeintestine` 19.34% と約 10 倍の開きがある。

## 2. 実験設計・Quality Gate v3 証跡対応

- **ゲート契約**: [quality-gates.toml](quality-gates.toml)（`version = 3`, `task_family = "vision"`, `uses_pretrained_model = true`, `uses_derived_cache = true`, `has_postprocessing = true`, `uses_holdout = true`, `external_evaluation = "unavailable"`）。
- **事前選定計画**:
  - P3〜P4: [selection.toml](selection.toml)（比較開始前に `bc1cea4` で commit、勝者 `E04`、選定記録 `outputs/selection-p4.json`）。
  - P6: [selection-p6.toml](selection-p6.toml)（比較開始前に `a3d2666` で commit、勝者 `P6C`、選定記録 `outputs/selection-p6.json`）。
- **最終 export・監査**:
  - Export ID: `F00`（勝者 `P6C`、CV OOF 512px **0.738703** / 原寸 RLE **0.738361** → 隔離ホールドアウト 512px **0.747087** / 原寸 RLE **0.746570**）。
  - `audit_cv_run(P6C)` および `audit_export(F00)` はともに `semantic_reverified` を達成。さらにレビュー対応として `src/experiment.py` の `run_export` に、保存モデル＋臓器別閾値からローカル `test.csv` を再推論・原寸拡大・二値化・RLE 復号して `submission.csv` とマスク一致を検証するパリティ検査を追加し、既存 `F00` に対する読み取り専用の実データ RLE パリティ診断（`id=10078`、`exact_mask_equal: true`, `mask_dice = 1.0`, 前景 1,118 画素・SHA-256 完全一致）も実施・記録した。
  - エラー分析・原寸 Dice 診断・同一 checkpoint 4-way geometric TTA 診断・ドナー代理グループ単位 cluster bootstrap・既存 `F00` 実データ RLE パリティ診断は [analysis_p7_v3.json](analysis_p7_v3.json) に統合保存し、`src/analyze.py --verify --output analysis_p7_v3.json --historical-export-audit`（書き換えなし・`input_runs` および `parameters` 入力契約の完全再照合付き）で `analysis_reproduced` を達成した（旧 [analysis_p7.json](analysis_p7.json)・[analysis_p7_v2.json](analysis_p7_v2.json) も履歴証跡として保持）。ホールドアウト採点には `verify_selection` + `audit_export` + 候補証跡一致による意味的ガードを強制している。

## 3. 実験結果と段階的アブレーション

全 9 実験の OOF Mean Dice（512px 評価グリッドおよび提出経路と同一の原寸拡大→二値化→RLE 往復評価、275 枚）と、ドナー代理グループ単位 paired cluster bootstrap 95% CI（臓器内グループ復元抽出・2,000 回）は以下の通り（数値は [analysis_p7_v3.json](analysis_p7_v3.json) から再現可能）。

| run | 変更点（学習条件差を含む） | OOF 512px | OOF 原寸 RLE | Cluster 95% CI (512px) | kidney | largeint. | lung | prostate | spleen |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `E00` | Baseline (`resnet34` 512px, bs=8, lr=4e-4) | 0.6652 | 0.6650 | 基準 | 0.8029 | 0.7948 | 0.0656 | 0.7651 | 0.6428 |
| `E01` | 512px → 768px (`bs: 8→4`) | 0.6907 | 0.6906 | +0.0256 `[+0.0116, +0.0411]` | 0.8640 | 0.8274 | 0.1155 | 0.7841 | 0.5856 |
| `E02` | 色空間・染色拡張追加 | 0.6703 | 0.6701 | +0.0051 `[-0.0038, +0.0156]` | 0.8033 | 0.7861 | 0.0945 | 0.7746 | 0.6424 |
| `E03` | `E00` + 臓器別閾値 | 0.6721 | 0.6718 | +0.0070 `[-0.0013, +0.0183]` | 0.8212 | 0.7998 | 0.1126 | 0.7504 | 0.6327 |
| `E04` | `convnext_small` 512px (`lr: 4e-4→2e-4`) | 0.7095 | 0.7093 | +0.0443 `[+0.0263, +0.0644]` | 0.8590 | 0.8304 | 0.1310 | 0.7753 | 0.7156 |
| `E05` | `E00 + E04` 等重みブレンド | 0.7080 | 0.7078 | −0.0015 vs `E04` | 0.8571 | 0.8300 | 0.0929 | 0.7910 | 0.7167 |
| `P6A` | `E04` → 768px (`bs: 8→4`) | 0.7308 | 0.7306 | +0.0213 `[+0.0083, +0.0330]` vs `E04` | 0.8998 | 0.8551 | 0.1197 | 0.7965 | 0.7275 |
| `P6B` | `P6A` + 4-way geometric TTA（独立再学習） | 0.7364 | 0.7361 | +0.0056 `[+0.0001, +0.0116]` vs `P6A` | 0.9054 | 0.8595 | 0.1203 | 0.8041 | 0.7351 |
| `P6C` | `P6B` + 臓器別閾値 | **0.7387** | **0.7384** | +0.0023 `[-0.0030, +0.0078]` vs `P6B` | **0.9099** | **0.8601** | **0.1641** | 0.7937 | 0.7202 |

総合改善（`P6C vs E00`）は 512px で **+0.07353**（cluster 95% CI `[+0.05775, +0.09260]`）、原寸 RLE 評価で **+0.07333**（cluster 95% CI `[+0.05758, +0.09233]`）。全 9 run で 512px 評価と原寸 RLE 評価の差は `−0.00052 〜 −0.00004` と小さく、順位・選定結果は完全に一致した。

## 4. 上位解法の調査（P5）とアブレーション考察（P6）・交絡の整理

出典は Nature Communications Biology 公式総括論文（査読付き論文）および 1st・2nd・上位の Kaggle writeup・GitHub 公開コード（本人 writeup・公開コード・公式論文を優先）。主な着眼点は (1) 768px 以上の高解像度入力 × 大域文脈バックボーン（ViT / ConvNeXt 系）+ 軽量 CNN デコーダ、(2) 幾何 TTA、(3) 臓器別閾値調整、(4) `pixel_size` 正規化と染色ドメイン拡張であった。

- **解像度 × バックボーン（学習条件交絡の明記、K063）**: `E00 → E01`（`resnet34`）および `E04 → P6A`（`convnext_small`）の 768px 化では、GPU メモリ制約のため `batch_size` を 8 → 4 へ半減しており（同一 epoch 数で更新ステップ数が約 2 倍、BN 統計にも影響）、また `E00 → E04` では `lr` も 0.0004 → 0.0002 へ変更している。したがって各差は解像度やバックボーン単独の純粋な因果効果ではない。臓器別では、`resnet34` の 768px 化で `spleen` が −0.0571 低下した一方、`convnext_small` の 768px 化では `spleen` が +0.0119 改善し逆に `lung` が −0.0113 低下しており、高解像度化の効果はバックボーンと対象臓器の組み合わせに依存する（受容野差による説明は仮説に留める）。
- **4-way geometric TTA（同一 checkpoint 診断による厳密検証、K023）**: `P6A` と `P6B` は別 run として再学習したため全 5 fold で `state_dict` が一致しなかった（`max_abs_diff = 10.09〜94.16`）。そこで `P6A` の保存済み checkpoint 単体に対し、4-way geometric TTA（D4 群の部分集合: 恒等・左右反転・上下反転・90度回転）のあり・なしを比較した結果、**0.730786 → 0.736840（+0.006054、全 5 臓器改善、4/5 fold 改善、cluster 95% CI `[+0.00203, +0.01048]`）** と、同一モデル上でも有意な改善が確認された。
- **外側学習データによる臓器別閾値較正（K079）**: 検証ラベルに完全独立な方法で臓器別閾値を決めると、`P6C` の平均閾値は `lung` 0.38、`largeintestine` 0.59、`spleen` 0.62、`prostate` 0.68、`kidney` 0.72 となった。`E03`・`P6C` ともに極小前景臓器 `lung`（+0.044〜+0.047）と `kidney`（+0.004〜+0.018）が改善した一方、`prostate`・`spleen` では学習データ予測（in-sample）の過信による小幅低下が生じ、ドナー代理グループ単位の cluster 95% CI はともに 0 を跨いだ（`E03`: `[-0.0013, +0.0183]`、`P6C`: `[-0.0030, +0.0078]`）。

## 5. 最終評価とエラー分析（P7）

- **CV と隔離ホールドアウトの整合性**: 最終選定モデル `P6C`（export `F00`）は、未知の 8 ドナー代理グループ 76 枚からなる隔離ホールドアウトで **512px Mean Dice 0.747087 / 原寸 RLE Mean Dice 0.746570**（CV 512px 0.738703 / 原寸 0.738361 と整合）を達成。臓器別（512px）でも `kidney` 0.9235、`largeintestine` 0.9039、`prostate` 0.7880、`spleen` 0.6905、`lung` 0.1337 と CV の序列・水準に一致した。
- **主要エラー源**:
  1. **`lung`（Dice 0.1641）**: Pixel Precision 0.196 / Recall 0.165、空予測 4/38 枚。平均予測前景率（1.83%）と正解前景率（2.18%）は近いにもかかわらず Precision/Recall ともに低く、面積推定ではなく空間的な位置・構造の識別がボトルネックである。
  2. **`spleen`（Dice 0.7202）**: Precision 0.842 に対し **Recall 0.674**（平均予測面積 8.84% vs 正解 11.03%）であり、見逃しが主因。
- **未検証の点**: 学習・隔離ホールドアウトとも全件 HPA（`pixel_size = 0.4`）のため、HuBMAP テスト側の異種染色（H&E / PAS）や `pixel_size` スケール差に対する `stain_aug`・物理スケール正規化の外部汎化効果は、本ローカル評価では直接測定できていない。
