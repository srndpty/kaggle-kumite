# #064 RSNA Breast Cancer Detection

- URL: https://www.kaggle.com/competitions/rsna-breast-cancer-detection
- カテゴリ: E / 難度: 5 / 計算負荷: XL
- 今回の比較実験テーマ: 高解像度画像・強い不均衡
- 深さ: **Standard**（比較実験 3〜6 件。方式A パイロットを兼ねる）

## コンペ概要

**検診用デジタルマンモグラフィ（DICOM）から、患者の左右乳房ごとに乳がんの有無（確率）を予測する医療画像コンペ。**

- 分野: 画像（医療画像・DICOM）
- 主催: RSNA（Radiological Society of North America）
- 背景（なぜこの予測が必要か）: 乳がん検診マンモグラフィの読影負担軽減と、偽陽性・見逃しの低減による早期発見支援。
- 予測するもの: `prediction_id`（`{patient_id}_{laterality}`）ごとの `cancer` 確率（0〜1）。
- 入力: 左右乳房・複数ビュー（主に `CC` / `MLO`）の高解像度 DICOM 画像と、推論時利用可能メタデータ（`site_id`, `patient_id`, `image_id`, `laterality`, `view`, `age`, `implant`, `machine_id`, `prediction_id`）。
- 開催期間・参加チーム数: 2022-11〜2023-02（終了済み・賞金付き）
- 参考スコア: P5 調査時に確認（上位解法は YOLOX ROI 抽出・高解像度 1024〜2048px・補助タスクマルチタスク学習・外部データセット・アンサンブル・pF1 閾値最適化を使用。詳細は [report.md](report.md) 第 5 節）。

## 基本情報（P0 で確認済み / 2026-12-18）

- 評価指標: **probabilistic F1 (pF1)**（`prediction_id` 単位、大きいほど良い）。補助指標として ROC-AUC / PR-AUC（順位）と Brier score（較正）を分離報告する。
- 提出形式: **Code Competition**（インターネット無効 Notebook 提出、`submission.csv` に `prediction_id,cancer`）。
- Late Submission 可否: **可能（実測確認済み）**。
  - P0 ダミー提出（定数 `0.0211676964135561`、`shion5/kumite-rsna-breast-064-p0` v1）: `SubmissionStatus.COMPLETE`、**Public `0.02` / Private `0.02`**。
  - ローカル基準（定数 `0.0211676964135561`）: pF1 `0.020905`（ROC-AUC `0.5000`, Brier `0.020224`）。全 `1.0` 予測: pF1 `0.040464`（Brier `0.979350`）。
- データ概要（`train.csv` 実測）:
  - 生 DICOM 約 300GB（[大容量データコンペの進め方](../../docs/large-data-strategy.md) の **方式A** に従い、Kaggle Notebook で 512×512 JPEG に縮小した決定論的 tar シャードのみをローカル保持）。
  - `train.csv`: **54,706 行 × 14 列**（`image_id` 全件一意、SHA-256: `35408731b67b87272f85874ee3c4c9d5cea7a2c4fbcaeac3fbe415ba1a5817c1`）。
  - `test.csv`（サンプル 4 行、SHA-256: `647704e90aadc42866972292f0fbf8f4c2993f9ec3cef5e781480a804ecb3aea`）、`sample_submission.csv`（2 行、SHA-256: `37e6e0b892e8d7a105914fd3ff34fb825edf2ae078831c16bfe4f8c94d7c27aa`）。
  - `data_hash`（上記 3 ファイル結合）: `fe64a32daf2916def32727f7220c3ee7fbd335ed474abe0162de54cebe17af49`。
  - 患者数: **11,913 人**（陽性患者 486 人 = 4.08%、うち両側陽性 6 人）。
  - `prediction_id` 数: **23,826 件**（全患者が `L`/`R` 両方あり、同一 `prediction_id` 内での `cancer` 不一致 **0 件**）。
  - 陽性率: `prediction_id` 単位 **492 / 23,826 = 0.020650 (2.065%)**、画像単位 **1,158 / 54,706 = 0.021168 (2.117%)**。
  - 1 乳房あたりのビュー数: 2 枚（18,384 件）、3 枚（4,227 件）、4 枚（904 件）、5〜8 枚（311 件）。
  - `site_id` × `machine_id`: 2 サイト（`site_id=1`: 29,519 枚・7 機種、`site_id=2`: 25,187 枚・3 機種）で **機種が完全に排他**。
  - `site_id=2` は `density` が 100.0% 欠損、`BIRADS` が 89.8% 欠損（`site_id=1` は 0.17% / 19.7%）。
  - `implant=1`: 1,477 枚（陽性率 0.88%、非インプラント 2.15%）。

## 検証分割・リーク対策（P2 で確定）

- **分割方式**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`（`groups=patient_id`、層化は患者レベルの `max(cancer)`）。
- **`split_version`**: `sgkf_patient_v1`
- **`split_hash`**: `257911c073a37b77d66e875bb1a27a44b6c1136c0d87ffdd8d919125df7cce6b`
- 各 fold の陽性乳房数: `99, 99, 97, 98, 99`（陽性率 `0.0204〜0.0208`）。
- **リーク経路と対策**:
  1. 同一患者の左右乳房・複数ビューが学習/検証に跨る → `patient_id` 単位の Group 分割を `validate_patient_folds` で強制。
  2. `train.csv` にのみ存在する列（`biopsy`, `invasive`, `BIRADS`, `density`, `difficult_negative_case`）の混入 → 入力特徴量から完全除外（`TRAIN_ONLY_COLUMNS`）。
  3. 閾値最適化での検証ラベル参照 → 外側検証ラベルは採点のみに使用し、閾値探索は外側学習側（内側 OOF）で行う。
- **事前選定計画（`SelectionPlan`）**:
  - P4 候補（単純さ優先順）: `E00` → `E01` → `E02` → `E03` → `E04`
  - 選定基準: **`score_basis="pooled"`**（全 23,826 乳房を結合した OOF pF1。pF1 は非線形な集約指標のため fold 平均ではなく pooled OOF を主指標とし、fold 別 pF1 は補助診断とする）
  - 実質同点の許容差: **pF1 `0.002`**（492 陽性乳房の 1 件変化や bootstrap 誤差を踏まえ設定）
  - 統計的比較: `patient_id` 単位の paired bootstrap（2,000 回）で 95% 信頼区間を報告。
- **既知の前処理制約**:
  - 方式A 初期仕様の `square` リサイズ（512×512）は、原画マンモグラフィのアスペクト比を保持せず正方形へ変形する。
  - H2（乳房 ROI クロップ）は縮小済み JPEG からの切り出しではなく、**原寸 DICOM から ROI 先行クロップした別の派生キャッシュ**（`--crop-breast-roi`、異なる `cache_id`、同一画像キー集合照合済み）を生成して比較する。

## 進捗

CV run の公開には Quality Gate v3 が必須である。手順は [Quality Gate 仕様](../../docs/agent/experiment-quality-gates.md)。

- [x] P0. 参加・評価環境の確認（Rules 承諾、メタデータ取得、ダミー提出で Public `0.02` / Private `0.02` 採点確認済み）
- [x] 学習前に `quality-gates.toml` の特性・不変条件・外部評価を実験設計に合わせて確定する
- [x] P1. 問題設定・EDA（予測仮説を 4 件記録。方式A 縮小シャード構築・`DerivedAssetStore` 登録完了）
- [x] P2. 検証分割の設計（リーク経路の洗い出し、`sgkf_patient_v1` 確定、2 回のレビュー指摘対応、単体・異常対照テスト通過）
- [x] P3. Baseline の固定（`E00`: `convnext_tiny`, 512px, BCE, `mean`, OOF pF1 `0.02194`, `submit-e00` v3 Late Submission 採点完了 **Public `0.02` / Private `0.02`**）
- [x] P4. 自力の仮説検証（`E01`〜`E04` 実施・全 run `verify_cv_run` 通過。P4 勝者 `E01` OOF pF1 `0.04934`）
- [x] P5. 上位解法の調査（1 位 `dangnh0611` 公開コード・writeup、2〜3 位の writeup / 検索抜粋を確認）
- [x] P6. 上位解法の着眼点の再現（`P6A`: `tf_efficientnetv2_s` + `bs=24×accum=2` + grad checkpointing、`P6B`: `max` 集約。最終勝者 `P6B` OOF pF1 `0.10621`）
- [x] P7. 最終評価・エラー分析（`final_selection.json`・`analysis/error_analysis_v2.json`・`P6B` Export 監査・Late Submission 採点完了。`E00`: Public `0.02` / Private `0.02`、`P6B`: **Public `0.12` / Private `0.10`**。CV と外部評価の整合性を確認）
- [x] P8. 知見の保存（[report.md](report.md)、[K087-pf1-scale-vs-discrimination.md](../../knowledge/K087-pf1-scale-vs-discrimination.md)）

## 仮説

| # | 仮説 | 根拠（EDA / 指標構造） | 予想する結果 | 出所（自力 / 上位解法） | 結果 |
|---|---|---|---|---|---|
| H1 | 連続確率のまま出力するより、外側学習側（内側 OOF）で最適化した閾値で二値化すると pF1 が大きく向上する | 定数予測でも `c=0.021`（pF1 `0.0209`）より `c=1.0`（pF1 `0.0405`）が高い。pF1 は確率の絶対値に強く依存し、2% の低陽性率では較正済み確率だと `pTP` が小さく抑えられる | モデルの生予測の順位性能（ROC-AUC / PR-AUC）は変えず、提出時の pF1 が +0.05 以上改善する（二値化により順位情報が失われるため、後処理後の ROC-AUC・Brier は変化・悪化し得る）。P4 では生予測の ROC-AUC / PR-AUC / Brier、後処理後 pF1、後処理後 ROC-AUC / Brier を分離報告する | 自力 | **改善方向: 支持 / 定量目標（+0.05 以上）: 未達（`E01`）**: pF1 `0.02194 → 0.04934`（実測 `+0.02739`、平均閾値 `0.01991`）。後処理後 AUC `0.56514`・Brier `0.52245` へ悪化 |
| H2 | マンモグラフィの暗い背景余白を除去する乳房 ROI クロップを入れると、同じ 512px 解像度でも微細病変の有効解像度が上がり pF1 / AUC が改善する | マンモグラフィ原画（例: `2776×2082`）は乳房外の黒領域が多く、そのまま 512×512 に縮小すると実質解像度が低下する | ROC-AUC が +0.01〜0.03 改善し、pF1 も改善する | 自力 | **棄却（`E02`）**: pF1 `0.02107`（`-0.00088`）、raw AUC `0.56552`（`-0.02589`）。単純閾値 ROI では悪化（要因は未切り分け） |
| H3 | 強い不均衡（2.1%）に対し、BCE に `pos_weight`（または陽性オーバーサンプリング）を加えると陽性表現の学習が進み AUC / pF1 が改善する | 陽性画像は 54,706 枚中 1,158 枚（2.12%）のみ。標準 BCE では勾配の大部分が陰性で占められる | 適切な重みで ROC-AUC が +0.005〜0.02 改善する（過大な重みは較正を崩し Brier 悪化） | 自力 | **棄却（`E03`）**: pF1 は `0.03251`（`+0.01057`）へ上昇したが raw AUC が `0.50885` へ崩壊（`K087`） |
| H4 | `prediction_id` への複数ビュー集約（2〜8 枚）では、片側ビューのみに写る病変を拾う `max` 集約が `mean` 集約を上回る | 1 乳房あたり 2〜8 枚（約 23% が 3 枚以上）。病変は `CC` / `MLO` の一方で見えやすい場合がある | 陽性率の高い複数ビュー群で特に改善し、全体 pF1 / AUC がわずかに改善（または偽陽性増加で悪化） | 自力 | **部分支持（`E04` / `P6B`）**: `E04` pF1 `+0.00049`・AUC `+0.00351`、`P6B` pF1 `+0.01668`・AUC `-0.00474` |

## 実験ログ

詳細は `experiments.jsonl`（`kumite.runs.RunStore` で追記。記録は書き換えず、やり直しは別の run_id）。主要な結果のみ抜粋する。

| run | 比較元 | 変更点（1つだけ） | OOF (pF1) | raw AUC | Late | 判定 |
|---|---|---|---:|---:|---|---|
| dummy (P0) | — | 定数 `0.021168`（疎通確認のみ） | 0.02091 | 0.50000 | Public 0.02 / Private 0.02 | 疎通 OK |
| E00 | — | Baseline（`convnext_tiny`, 512px, BCE, `mean` 集約） | 0.02194 | 0.59141 | Public 0.02 / Private 0.02 | 基準 |
| E01 | E00 | 内側 3-fold OOF で決めた厳密最適閾値による二値化 | 0.04934 | 0.59141 | — | P4 勝者 |
| E02 | E00 | 原寸 DICOM 乳房 ROI 先行クロップ（別キャッシュ） | 0.02107 | 0.56552 | — | 棄却 |
| E03 | E00 | 陽性クラス重み付き BCE（`pos_weight=5.0`） | 0.03251 | 0.50885 | — | 棄却（AUC 崩壊） |
| E04 | E00 | `mean` → `max` 集約（E00 予測を再利用） | 0.02243 | 0.59492 | — | 採用せず |
| P6A | E00 | `tf_efficientnetv2_s.in21k_ft_in1k`（`bs=24×accum=2` + grad ckpt） | 0.08953 | 0.78036 | — | 大幅改善（注: 非単一因子） |
| **P6B** | P6A | `mean` → `max` 集約（P6A 予測を再利用） | **0.10621** | 0.77562 | **Public 0.12 / Private 0.10** | **最終勝者** |

### P7 補助診断・詳細レポート
- 定量集計正本（`AnalysisManifest` / `analysis_reproduced`）: [analysis/error_analysis_v2.json](analysis/error_analysis_v2.json)、最終選定証跡: [final_selection.json](final_selection.json)
- `site_id` / `machine_id` / `n_views` / `implant` 別の詳細と Quality Gate 逸脱・考察は [report.md](report.md) を参照。
