# #064 RSNA Breast Cancer Detection — 振り返りレポート

- コンペ URL: https://www.kaggle.com/competitions/rsna-breast-cancer-detection
- 深さ: **Standard**（P4: 4 実験 + P6: 2 実験 + Baseline `E00` = 計 7 実験）
- ステータス: **P0〜P8 完了**（最終更新: 2026-12-19）
- 作業ブランチ: `feature/comp-064-rsna-breast-cancer-detection`（分岐元: `main`）
- Quality Gate: **v3**（`quality-gates.toml` 確定、全 7 run が `reserve_cv` / `publish_gated_cv` 通過・`verify_cv_run` 再照合済み）

## 1. 問題設定とデータ（方式A パイロット）

検診用デジタルマンモグラフィ（DICOM、生データ約 300GB）から、左右乳房単位 `prediction_id`（`{patient_id}_{laterality}`）ごとの乳がん有無（確率）を予測する二値分類。評価指標は **probabilistic F1 (pF1)**（Code Competition、インターネット無効 Notebook 提出）。

- **方式A（リモート縮小＋派生キャッシュ）の初適用**:
  - `src/kumite` に `kaggle_notebook.py`（汎用 `NotebookSpec`）、`kaggle_assets.py`（`DatasetSpec`・決定論的 tar シャード・`schema_version=2` 部分/完成マニフェスト統合）、`image_prep.py` を整備。
  - `shion5/kumite-wheel` v2（SHA-256: `2bf903ec...`）とオフライン DICOM デコーダ wheel 4 本（`shion5/kumite-dicom-wheels-cp313` v1: `pylibjpeg`, `pylibjpeg-libjpeg`, `pylibjpeg-openjpeg`, `python-gdcm`）を Kaggle Notebook にマウント・SHA-256 固定照合し、54,706 枚を 16 シャードに分割変換。
  - 実 DICOM スモークテスト（12 枚）で `JPEG 2000 (Lossless Only)` と `JPEG Lossless (Process 14)` の両方で繰り返し変換ビット一致・JPEG/RGB/512×512 を確認。
  - ローカル保持サイズ: 約 300GB → **約 1.83 GB**（約 160 倍圧縮）。
  - 登録済み `DerivedAssetStore` キャッシュ:
    - 通常版: `rsna064_512_full_e1bb8d6085`（generation `g-96aa829906ec-4c0ba502`）
    - ROI 先行クロップ版: `rsna064_512_roi_d94644431d`（generation `g-5bcb332192f0-b7ecb8ee`）
    - 両キャッシュの 54,706 画像キー集合一致を `verify_same_image_key_set()` で確認。
- **検証分割（`sgkf_patient_v1`）**:
  - `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`（`groups=patient_id`、層化は患者単位 `max(cancer)`）。
  - `split_hash`: `257911c073a37b77d66e875bb1a27a44b6c1136c0d87ffdd8d919125df7cce6b`
  - 23,826 乳房（11,913 患者、陽性 492 乳房 = 2.065%）。各 fold の陽性乳房数: `99, 99, 97, 98, 99`。
  - `train.csv` 専用列（`biopsy`, `invasive`, `BIRADS`, `density`, `difficult_negative_case`）は入力特徴量から除外。
  - `site_id`（1/2）と `machine_id`（10 機種）は完全に排他。

## 2. 実験結果一覧（pooled OOF / 23,826 乳房）

定量集計の正本は [analysis/error_analysis_v2.json](analysis/error_analysis_v2.json)（`AnalysisManifest`、`audit_analysis_bundle` `analysis_reproduced` 検証済み、`patient_id` 単位 paired bootstrap 2,000 回、非標準 `NaN` なし）。

| run | 比較元 | 変更点（1因子） | **final pF1** | raw pF1 | raw AUC | raw PR-AUC | raw Brier | final Brier | diff vs E00 (95% CI) | Late Submission |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| dummy (P0) | — | 定数 `0.021168` | 0.02091 | 0.02091 | 0.50000 | 0.02065 | 0.02022 | 0.02022 | — | Public 0.02 / Private 0.02 |
| all-1 | — | 定数 `1.0` | 0.04046 | 0.04046 | 0.50000 | 0.02065 | 0.97935 | 0.97935 | — | — |
| **E00** | — | Baseline（`convnext_tiny`, 512px, BCE, `mean`） | 0.02194 | 0.02194 | 0.59141 | 0.03028 | 0.02019 | 0.02019 | 基準 | Public `0.02` / Private `0.02`（`submit-e00` v3） |
| **E01** | E00 | 内側 3-fold OOF 厳密最適閾値二値化 | 0.04934 | 0.02194 | 0.59141 | 0.03028 | 0.02019 | 0.52245 | `+0.02739` `[+0.02295, +0.03195]` | —（P4 勝者） |
| **E02** | E00 | 原寸 DICOM 乳房 ROI 先行クロップ | 0.02107 | 0.02107 | 0.56552 | 0.02642 | 0.02021 | 0.02021 | `-0.00088` `[-0.00129, -0.00052]` | — |
| **E03** | E00 | `pos_weight=5.0` | 0.03251 | 0.03251 | 0.50885 | 0.02122 | 0.02329 | 0.02329 | `+0.01057` `[+0.00920, +0.01191]` | — |
| **E04** | E00 | `mean` → `max` 集約（E00 予測再利用） | 0.02243 | 0.02243 | 0.59492 | 0.02929 | 0.02018 | 0.02018 | `+0.00049` `[+0.00036, +0.00063]` | — |
| **P6A** | E00 | バックボーン `tf_efficientnetv2_s.in21k_ft_in1k` | 0.08953 | 0.08953 | **0.78036** | **0.16603** | **0.01866** | **0.01866** | `+0.06759` `[+0.05566, +0.07991]` | — |
| **P6B** | P6A | `mean` → `max` 集約（P6A 予測再利用） | **0.10621** | **0.10621** | 0.77562 | 0.14451 | 0.01950 | 0.01950 | **`+0.08427`** `[+0.07022, +0.09824]` | **最終勝者**（**Public `0.12` / Private `0.10`**、`submit-p6b` v1） |

- 段階選定: P4 選定記録（`outputs/selection_p4.json`）を `verify_selection()` で検証し `E01`（`0.04934`）が勝者。事前採用規則（許容差 `0.002` 超で採用）に基づき、P6 勝者 **`P6B`（`0.10621`）** を最終採用（[final_selection.json](final_selection.json)）。
- **P6A の比較条件（`E00` との差分）**: 実効バッチサイズは双方 `48` に揃えたが、`E00` は `batch_size=48` / accumulation `1` / gradient checkpointing なし、`P6A` は RTX 4090 の 24GB VRAM 制約に合わせて `batch_size=24` / `grad_accum_steps=2` / `grad_checkpointing=True` とした。`tf_efficientnetv2_s` は BatchNorm を使用するためマイクロバッチサイズ差（24 vs 48）を完全には相殺できない。したがって `P6A` は厳密なバックボーン単一因子比較ではなく、**GPU メモリ制約に合わせたバックボーン・学習レシピ比較** として位置付ける。
- 注記: `E01` の二値化後 `roc_auc` は `0.56514`（生予測 `0.59141` から低下）、`pr_auc` は `0.02392`、`brier` は `0.52245`。5 fold の内側 OOF 最適閾値は `[0.02096, 0.01845, 0.01990, 0.02081, 0.01942]`（平均 `0.01991`）。

## 3. 仮説の検証と発見

1. **H1（内側 OOF 厳密閾値二値化）→ 改善方向: 支持 / 定量目標（+0.05 以上）: 未達（`E01`）**: 同じ生予測でも、外側 train の内側 3-fold OOF で $O(n \log n)$ 厳密探索した閾値（平均 `0.01991`）で二値化すると pF1 が `0.02194 → 0.04934`（実測 `+0.02739`、約 2.25 倍）へ上昇し、全 `1.0` ダミー（`0.04046`）を上回った。事前予想の「+0.05 以上」には届かなかった。同時に、二値化により後処理後の ROC-AUC（`0.591 → 0.565`）と Brier（`0.020 → 0.522`）は悪化した。
2. **H2（単純輝度閾値 ROI クロップ）→ 棄却（`E02`）**: `threshold_frac=0.05` の矩形 ROI クロップは `raw_AUC` が `0.591 → 0.566` に低下。アノテーション文字・周辺ノイズの取り込みや `square` リサイズによるアスペクト比歪みの拡大が候補要因だが、個別の切り分けは未検証。
3. **H3（`pos_weight=5.0`）→ 識別性能の観点で棄却（`E03`）**: 提出指標の pF1 は `0.02194 → 0.03251`（`+0.01057`）と上昇した一方、`raw_AUC` は `0.59141 → 0.50885`、`raw_PR-AUC` は `0.03028 → 0.02122`、`Brier` も `0.02019 → 0.02329` へと低下した。pF1 は公式評価指標であるため pF1 による採用自体は必ずしも誤選定ではないが、pF1 上昇が確率スケールの上方シフトのみに起因するかは未切り分けである。提出指標（pF1）の最適化と識別・較正性能の評価を分離すべきという知見として `K087` に整理した。
4. **H4（`mean` → `max` 集約）→ 部分支持（`E04` / `P6B`）**: `E04` では pF1 `+0.00049`・AUC `+0.00351`、`P6B` では pF1 `+0.01668`（`0.08953 → 0.10621`）と大きく上昇した一方、`P6B` の AUC は `-0.00474`（`0.78036 → 0.77562`）とわずかに低下。`max` 集約は確率スケールを上方シフトさせ低陽性率の pF1 に有利に働く。
5. **P6A（`tf_efficientnetv2_s` + `bs=24×accum=2` + grad ckpt）→ 大幅改善**: `convnext_tiny`（`AUC 0.59141`）から `tf_efficientnetv2_s`（`AUC 0.78036`, `PR-AUC 0.16603`, `pF1 0.08953`）へ劇的に改善。上記のマイクロバッチサイズ差を含め、短期 3 epoch・warmup なし設定での収束特性差（BatchNorm + Fused-MBConv vs LayerNorm + 7×7 depthwise conv）や学習率との相性が候補要因だが、個別の切り分け検証は未実施。

## 4. エラー分析（最終勝者 `P6B`）

- **CV と外部評価（Late Submission）の整合性**:
  - `P0` ダミー（OOF `0.02091`）→ Public `0.02` / Private `0.02`
  - `E00` Baseline（OOF `0.02194`、`submit-e00` v3）→ Public `0.02` / Private `0.02`
  - `P6B` 最終勝者（OOF `0.10621`、`submit-p6b` v1、`shion5/kumite-rsna-064-models-p6b`）→ **Public `0.12` / Private `0.10`**
  - ローカル 5-fold 患者単位 CV での大幅改善（`0.02194 → 0.10621`、約 4.84 倍）が、隠しテストの Private LB でも `0.02 → 0.10`（5 倍、Kaggle の小数点以下 2 桁丸め範囲内で CV `0.106` と整合）として再現された。外部評価結果による再選定は行っていない。
- **`site_id` 別**: `site_id=1`（`AUC=0.7926`, `pF1=0.0968`, `PR=0.1224`）は順位性能が高い一方、`site_id=2`（`AUC=0.7485`, `pF1=0.1165`, `PR=0.1691`）は上位精度と pF1 が高い。
- **`machine_id` 別**: 陽性件数が多い主要 4 機種（`49`: `AUC=0.7747`, `48`: `0.7572`, `21`: `0.7562`, `29`: `0.7372`）はいずれも 0.73〜0.78。一方 `210`（468 乳房）・`197`（8 乳房）は陽性 0 件。
- **`n_views` 別**: 2 枚 `pF1=0.1047` / 3 枚 `0.1098` / 4 枚 `0.1264` と増加し、5 枚は `0.0774`（陽性 7 件、`AUC=0.8575`）。
- **`implant` 別**: 非インプラント（23,484 乳房、陽性 489）`pF1=0.1060, AUC=0.7749`、インプラントあり（342 乳房、陽性 3）`pF1=0.1351, AUC=0.8112`（標本極小のため参考値）。

## 5. Quality Gate v3・監査上の逸脱と代替保証

- **P6 の旧 7 候補 `plan_hash` 逸脱**: 既公開 `P6A` / `P6B` は 7 候補計画（`E00..E04, P6A, P6B`）の `plan_hash` で封印されている一方、`E00..E04` は 5 候補計画で封印されている。既存証跡を改変せず読み取り専用で維持するため、P4 は `verify_selection()`、P6A / P6B は `verify_cv_run()` + `compare_runs()` + 旧 7 候補 `plan_hash` 照合で検証し、[final_selection.json](final_selection.json) および `export.py` の `export_evidence.json` に封印した。新規 P6 実行は 2 候補計画に修正済み。
- **E01 の内側 OOF 実データ未保存**: 既公開 `E01` では `threshold_fold_*_inner_oof.csv` を保存していない。`oof_image.npy → raw_oof_breast.npy` の再構成と保存閾値の適用結果（`raw_oof_breast >= ev.threshold → oof_breast`）までは再検証済みだが、内側 OOF からの閾値独立再計算には `E01-r2` の再実行（15 fold × 2 epoch 相当）が必要。新規実行では CSV 保存・`TableSchema` 契約・再監査を必須化済み。
- **`--resume-checkpoints-dir` の履歴と契約強化**: `E00` と `P6A` は同一セッション内で学習直後に保存した自前の `fold_0..4.pt` を用いて公開エラー復旧のために再開した（外部重みは未使用）。現在の `experiment.py` では `fold_f.provenance.json`（fold ID・学習患者集合 SHA-256・レシピ・設定・キャッシュ世代・事前学習重み SHA-256・本体 SHA-256）の完全一致を必須とし、未封印チェックポイントを拒否する。
- **事前学習済み重みのピン留め（`local_observed`）**:
  - `timm/convnext_tiny.fb_in22k_ft_in1k` rev `bc48a87f119bae1b06418f5340bfa97ef75d4609` (`model.safetensors`, SHA-256 `77b619e1...`)
  - `timm/tf_efficientnetv2_s.in21k_ft_in1k` rev `ea9abc143ea2b9d8e1ec1de277bce02149b9cf0e` (`model.safetensors`, SHA-256 `6f1933fb...`)
- **提出 Notebook の集約順序とパリティ**: `P6B` の提出経路は **`model_mean_then_breast_agg`**（$\max_j \frac{1}{K}\sum_k p_{kj}$）であり、`breast_agg_then_model_mean`（$\frac{1}{K}\sum_k \max_j p_{kj}$）とは一般に一致しない。提出済み `outputs/exports/models_p6b/fold_0..4.pt` は正本 `P6A/cv_evidence.json` の SHA-256 と全 5 fold 一致を確認済み。`export.py` に共通 DICOM プローブの端到端パリティ検査（`verify_dicom_export_parity`）と、5 fold 平均前の単体モデル生確率検証・ID 欠損/余剰/重複の厳密拒否を追加済み。

## 6. P5 上位解法との差分・未検証事項

- **上位解法出典（調査日: 2026-12-18 / 補足確認: 2026-12-19）**:
  - 1 位 `dangnh0611`（公開コード・writeup、出典優先度 1）: https://github.com/dangnh0611/kaggle_rsna_breast_cancer （YOLOX 検出器による 2 段階 ROI 抽出、8-bit PNG 保存、ConvNeXt-small 等。注: GitHub リポジトリの特定コミット SHA は検索経由のため未固定）
  - 2〜3 位（Kaggle フォーラム検索結果の抜粋、出典優先度 4）: https://www.kaggle.com/competitions/rsna-breast-cancer-detection/discussion （マルチビュー・左右比較、高解像度 1024〜2048px、EfficientNetV2-S / ConvNeXt、外部データセット VinDr-Mammo 等、`biopsy` / `invasive` / `BIRADS` 等の補助タスク学習、pF1 閾値最適化）
- **未検証・次期課題**:
  - `P6A`（`tf_efficientnetv2_s`）への内側 3-fold OOF 閾値二値化の適用（計算予算上未検証）。
  - `square` リサイズではなくアスペクト比維持 / 高解像度（1024px+）/ YOLOX ベースの ROI 検出。
  - `E00`（Public `0.02` / Private `0.02`、`submit-e00` v3）および `P6B`（Public `0.12` / Private `0.10`、`submit-p6b` v1）の Late Submission 採点は完了済み（採点結果による再選定は行っていない）。
