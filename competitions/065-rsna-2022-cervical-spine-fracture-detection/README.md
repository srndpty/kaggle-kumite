# #065 RSNA 2022 Cervical Spine Fracture Detection

- URL: https://www.kaggle.com/competitions/rsna-2022-cervical-spine-fracture-detection
- カテゴリ: E / 難度: 5 / 計算負荷: XL
- 今回の比較実験テーマ: 3D CT・スライス集約・クラス重み付き多ラベル LogLoss（`K083` / `K068` 別条件再検証）
- 深さ: **Standard**（比較実験 3〜6 件。方式A を 3D CT ボリュームへ拡張適用）

## コンペ概要

**頸部 3D CT スキャン（DICOM 系列）から、第 1〜第 7 頸椎（`C1`〜`C7`）それぞれの骨折および患者全体の骨折有無（`patient_overall`）の計 8 ターゲット確率を予測する医療画像コンペ。**

- 分野: 画像（3D 医療画像・CT DICOM）
- 主催: RSNA（Radiological Society of North America）
- 背景（なぜこの予測が必要か）: 緊急外傷における頸椎骨折の見逃し防止と、CT 読影の迅速化・優先度付け支援。
- 予測するもの: 各 `StudyInstanceUID` に対する 8 行（`{StudyInstanceUID}_{target}`, `target ∈ {patient_overall, C1..C7}`）の `fractured` 確率（0〜1）。
- 入力: 症例ごとの 3D CT DICOM スライス列（1 症例あたり数百枚）。学習時には補助アノテーションとして `train_bounding_boxes.csv`（235 症例）と `segmentations/*.nii`（87 症例）が付属する。
- 開催期間: 2022-07〜2022-10（終了済み・賞金付き）

## 基本情報（P0 で確認済み / 2026-12-19）

- 評価指標: **Weighted Multi-Label Logarithmic Loss**（小さいほど良い）。
  - ターゲット別・クラス別重み: `C1`〜`C7` は陰性 `1` / 陽性 `2`、`patient_overall` は陰性 `7` / 陽性 `14`（全ターゲットで陽性:陰性 = 2:1、全体:椎体 = 7:1）。
  - 正規化方式の扱い（制約明記）: 定数 `0.5` 提出の実測スコア **Public `0.6931` / Private `0.6931`**（$= \ln 2$）では、全要素重み和正規化・症例別重み和正規化・列別正規化後 7:1 集約の 3 方式を識別できない（非対称 fixture テストで確認済み）。公式の計算式を確認できない限り、主 CV 指標は暫定的な代理指標として扱う。
    - 主 CV 指標（事前固定）: 全要素の重み和で正規化する $\frac{\sum w_{ij}\,\mathrm{BCE}(y_{ij}, p_{ij})}{\sum w_{ij}}$（`sklearn.metrics.log_loss(..., sample_weight=w)` 相当）。仮説検証・モデル選定はこの指標だけで行う。
    - 感度分析: 症例別重み和正規化・列別正規化後 7:1 集約を全実験の `fold_metrics.json` に同時算出する。3 方式で候補の順位が入れ替わった場合は実験ログと報告書に明記する。
    - Late Submission のスコアは正規化方式の同定にも採用モデルの選択にも使わない（CV と非公開テストは対象集団が異なり、テストの正解ラベルも不明なため、どの CV 指標が近かったかで公式の正規化軸は確定できない）。
  - 補助指標としてターゲット別 Weighted LogLoss、マクロ ROC-AUC（順位、単一クラス時は JSON `null` + `auc_undefined_reasons`）、Brier score（較正）を分離報告する。
- 提出形式: **Code Competition**（インターネット無効 Notebook 提出、`submission.csv` に `row_id,fractured`）。
- Late Submission 可否: **可能（実測確認済み）**。
  - P0 ダミー提出（定数 `0.5`、`shion5/kumite-rsna-cspine-065-p0` v2）: `SubmissionStatus.COMPLETE`、**Public `0.6931` / Private `0.6931`**。
  - ローカル基準: 定数 `0.5` = `0.693147`、訓練陽性率（事後確率）= `0.612669`（mean Brier `0.109019`）、訓練陽性率 + K083 補正 = `0.566751`（mean Brier `0.119009`）。
- データ概要（実測）:
  - 生 DICOM 約 350GB（全 2,019 症例・計 **711,601 枚**、[大容量データコンペの進め方](../../docs/large-data-strategy.md) の **方式A** に従い、Kaggle Notebook で症例ごとに全スライスのヘッダを読んで `ImagePositionPatient[2]` で頭側→尾側（C1→C7）に整列・検証したうえで等間隔 64 スライスを抽出・骨ウィンドウ（`WL=500, WW=2000`）適用・256×256 グレースケール JPEG 化した決定論的 16 シャード tar のみをローカル保持）。Z 座標が 1 枚でも欠損・非有限な症例は抽出を拒否する（fail-closed）。
  - 登録済み派生キャッシュ（`DerivedAssetStore` v3 検証・全症例の全系列 Z 座標意味監査通過）: `cache_id = rsna065_k64_s256_3f8b79080c`, `generation = g-ba7d8b25f970-7268f68a`, `manifest_sha256 = 8cb4ad0f448fa1fbc1f604e12ee5572be02b06b932b7b24380ad411ec1231835`（総容量 **1.958 GiB**）。各症例の `meta.json` は全系列の整列済みファイル番号・Z 座標を持ち、ローカル監査（`audit_cache_slice_metadata`）が全スライスの有限性・非増加・ファイル番号一意性・ファイル順との関係・抽出位置・同一 Z のタイブレーク順（ファイル番号昇順）を再計算照合する。監査仕様の補強（タイブレーク検査追加）に伴い、Kaggle 出力のシャード 16 本（バイト不変）を新しい生成契約で再登録し、全エントリ decode と全症例監査を再実行した。
  - 全 2,019 症例のスライス数・向き実測: `min=69`, `p10=217`, `median=314`, `p90=557`, `max=1082`（64 枚未満 0 件）。全系列ヘッダの整列結果（2026-12-20 実測・全件監査）: ファイル番号順が頭側→尾側 **1,821 症例**、尾側→頭側（反転）**197 症例（9.76%）**、ファイル番号と Z 座標が非単調 **1 症例（`1.2.826.0.1.3680043.20756`, 1,082 枚）**。同症例は同一 Z を持つ断面が **541 組**（1,082 枚 = 541 位置 × 2）あり、同一 Z はファイル番号昇順で決定論的に並べた（重複断面の画素が同一かは未検証）。Z 欠損・非有限の症例は 0 件。旧 v2 キャッシュ（端点判定 + 抽出後検査）とは全 2,019 症例・全 64 枚の JPEG がバイト一致した（v2 の抽出結果自体は正しかったことを全系列ヘッダで確認）。
  - 全 2,019 症例の `PatientID` 独立性実測（`shion5/kumite-rsna-cspine-065-pid-audit`）: 取得成功 **2,019 / 2,019**（欠損 0）、一意 `PatientID` **2,019**、複数 Study を持つ患者 **0 件**、現在 fold 間の患者重複 **0 件**。
  - `train.csv`: **2,019 行 × 9 列**（`StudyInstanceUID` 全件一意、SHA-256: `fae0d25a9b9a1dcbf06a54555fde48648177df4504ebfde242554d471e10e555`）。
  - `train_bounding_boxes.csv`: 7,217 行・235 症例（全件 `train.csv` に含まれる、SHA-256: `6620c76b8bfd5259a62aa5eac889307816884f95af285e9428286a49cf9d4a03`）。
  - `test.csv`（サンプル 3 行、SHA-256: `65fe3b0ecf9cb0b3fbb5e0ddc0393137e0313c15839dc8ddf89fd337a3cfb5a3`）、`sample_submission.csv`（3 行、SHA-256: `dde31b76e691135fab9c8fd6f92c246bde311ae13f536f365cf7125b55d121c5`）。
  - `data_hash`（上記 4 ファイル結合）: `bfce9d63ae65a4d912edbf7347a30e2f75890d522baee69d9e7e672a878962ac`。
  - 陽性率: `patient_overall` **47.60%** (961/2019), `C1` 7.23% (146), `C2` 14.12% (285), `C3` 3.62% (73), `C4` 5.35% (108), `C5` 8.02% (162), `C6` 13.72% (277), `C7` 19.47% (393)。
  - 論理整合: `patient_overall == max(C1..C7)` の不一致 **0 件**。骨折椎体数分布: `0: 1058, 1: 623, 2: 239, 3: 64, 4: 26, 5: 7, 6: 2`。
  - Kaggle 環境・DICOM 実測（P0 サンプル 40 症例）: Python 3.13.18、`pydicom 3.0.2`、`segmentations` 87 NIfTI、スライス数 min=179 / median=308 / max=685、全件 `MONOCHROME2`・`(512, 512)`・`ImagePositionPatient`/`RescaleSlope` 完備、`unique_patient_ids=40/40`。10/40 症例が JPEG Lossless 圧縮のため、ピン留め済み `shion5/kumite-dicom-wheels-cp313` v1 をオフライン導入する。

## 検証分割・リーク対策（P2 で確定）

- **分割方式**: 決定論的 Iterative Multilabel Stratification（Sechidis et al., 2011、`n_splits=5`, `seed=42`, `StudyInstanceUID` 単位）。
- **`split_version`**: `mlskf_study_v1`
- **`split_hash`**: `35e1bd7064fb9d0fe649408997bcb4436b4e0e7b5c0bdb07aa4830b357ac33f3`
- 各 fold 件数・`patient_overall` 陽性数: fold 0 `403 (192)`, fold 1 `404 (193)`, fold 2 `404 (192)`, fold 3 `404 (192)`, fold 4 `404 (192)`。`C1`〜`C7` の全ターゲットで陽性数が均一。
- **リーク経路と対策**:
  1. 同一症例のスライスが学習・検証に跨る → `StudyInstanceUID` 単位の厳密排他分割を `validate_study_folds` で強制。
  2. 外側検証ラベルによる early stopping / checkpoint 選択 → 固定エポック完走とし、外側検証ラベルは採点のみに使用。
  3. 推論時に存在しない `train_bounding_boxes.csv` / `segmentations` の直接入力混入 → P3〜P4 は CT 画像のみを入力とする。
- **事前選定計画（`SelectionPlan`）**:
  - P4 候補（単純さ優先順）: `E00` → `E01` → `E02` → `E03` → `E04`
  - 選定基準: **`score_basis="pooled"`**（全 2,019 症例結合の OOF Weighted Multi-Label LogLoss、小さいほど良い）
  - 実質同点の許容差: **`0.005`**（2,019 症例の bootstrap 誤差と臨床的意味を踏まえ設定）
  - 再試行・計画運用規則: 未公開 run の失敗（予約後の異常終了）は `dev orphans --delete` 後に同一 `run_id` で再実行する。公開済み run の再実行は `--attempt r2`（例: `E00-r2`）で別 `run_id` の**診断用 run** とし、自身だけを候補にした選定対象外の計画（`stage="P4-diagnostic"`, `selection_eligible=false`）に所属させる。P4 の選定は既定計画（`E00..E04`、単一 `plan_hash`）だけで行う。選定候補の差し替えが必要になった場合は、全候補を含む正式な改訂計画を定義し直す（汎用的な計画移行機構は設けない）。P6 は P4 とは独立した `P6_SELECTION_CANDIDATES` 計画で管理する。
  - 親予測再利用（`E01`）の保証: 公開時・再検証時の採点（`make_assess_oof(..., parent_store=...)`）で、①公開対象 `raw_oof_logits.npy` の SHA-256 が `inputs` に記録した親ハッシュおよび親 run の公開済みハッシュと一致すること、②親 run 自体の `verify_cv_run`、③親の学習条件が事前固定 `E00` と完全一致し、`E01` との差が介入項目（`calibrate_k083` など）だけであること、④`oof.npy` の生 logit からの独立再構成、を強制する。
  - チェックポイント: 各 fold で一度だけ保存し、provenance を実行契約から導出した期待値（run・fold・学習症例集合・split・キャッシュ世代・事前学習重み）と照合 → strict 再ロード → 再推論一致を確認した同一ファイルを公開する。`checkpoint_reload_parity` の証跡に各 fold の SHA-256 を含める。
  - 本番構成スモークテスト（RTX 4090、`convnext_tiny`・256px・32 スライス・`bs=4`・`grad_accum=4`・実派生キャッシュ）: `mean` ピーク VRAM `3.09 GB`、`attention` ピーク VRAM `3.10 GB`（ウォームアップ後 `0.37 s/batch`）、チェックポイント保存→strict 再ロード→再推論一致 `max_diff = 0.00e+00`。
  - 統計的比較: `StudyInstanceUID` 単位の paired bootstrap（2,000 回）で 95% 信頼区間を報告。

## 進捗

CV run の公開には Quality Gate v3 が必須である。手順は [Quality Gate 仕様](../../docs/agent/experiment-quality-gates.md)。

- [x] P0. 参加・評価環境の確認（メタデータ取得、ダミー提出 `shion5/kumite-rsna-cspine-065-p0` v2 で Public `0.6931` / Private `0.6931` 採点確認済み）
- [x] 学習前に `quality-gates.toml` の特性・不変条件・外部評価を実験設計に合わせて確定する
- [x] P1. 問題設定・EDA（予測仮説を 4 件記録。方式A 縮小シャード構築・`DerivedAssetStore` 登録・読み取り専用再照合完了）
- [x] P2. 検証分割の設計（リーク経路の洗い出し、`mlskf_study_v1` 確定、全症例 `PatientID` 独立性実測、単体・異常対照・Gate v3 E2E テスト 17 件通過、RTX 4090 本番スモーク通過）
- [x] P3. Baseline の固定（`E00` OOF `0.58634`。生 DICOM を読む Kaggle 推論 Notebook とローカル学習経路のパリティを合成 DICOM と Kaggle 実 DICOM で確認。Late Public `0.5398` / Private `0.6351`）
- [x] P4. 自力の仮説検証（`E01`〜`E04` の 4 実験。勝者 `E01`、選定記録 `outputs/selection_p4.json`）
- [x] P5. 上位解法の調査（1〜3 位。出典の水準を明記）
- [x] P6. 上位解法の着眼点の再現（`P6A` 系列モデル・`P6B` スライス数 64。どちらも採用規則を満たさず）
- [x] P7. 最終評価・エラー分析（最終採用 `E01`、正式 export `export_e01_v1` 監査 `semantic_reverified`、Late Public `0.5243` / Private `0.5817`、`analysis/p7_analysis_v2.json` を `analysis_reproduced` で検証、外部評価 receipt `external_eval/export_e01_v1_late.json`）
- [x] P8. 知見の保存（`report.md`、`K083`・`K068` に証跡追記）

## 仮説

| # | 仮説 | 根拠（EDA / 指標構造） | 予想する結果 | 出所（自力 / 上位解法） | 結果 |
|---|---|---|---|---|---|
| H1 | 標準 BCE で学習したモデルの予測確率に対し、クラス重み比 2:1 の最適ベイズ補正 $p' = \frac{2q}{2q + (1-q)}$ を適用すると Weighted Multi-Label LogLoss が大きく改善する（`K083` 再検証） | 全 8 ターゲットで陽性重みは陰性重みの 2 倍。定数予測でも訓練陽性率 `0.6127` → K083 補正 `0.5668`（`-0.0459`）と理論的に大きく改善する | 順位指標（マクロ ROC-AUC）は不変のまま、Weighted LogLoss が `-0.02〜-0.05` 改善する（Brier score は悪化する） | 自力（`K083`） | **支持**: E00 → E01 で `-0.0512`（95% [−0.0613, −0.0407]）、AUC 不変、Brier 悪化（0.1035 → 0.1102） |
| H2 | 学習時の損失関数自体を公式重み（1/2/7/14・外側学習 fold の固定平均重み分母で正規化）の重み付き BCE に変更すると、標準 BCE より OOF が改善する（`K083` 再検証） | 学習目的と評価指標の重み構造（陽性 2 倍・`patient_overall` 7 倍）を、ミニバッチ依存の分母ブレなしで直接一致させられる | 標準 BCE より Weighted LogLoss が `-0.02〜-0.05` 改善する。H1 との差分は小さい見込み | 自力（`K083`） | **支持**: E00 → E02 で `-0.0439`（[−0.0547, −0.0324]）。ただし E01（推論後補正）より `+0.0072` 劣り、AUC も `-0.0068` |
| H3 | 各スライスの 3ch 複製（2D）ではなく、疎サンプリング 64 枚キャッシュ上の隣接 3 スライス $(z-1, z, z+1)$ による 2.5D 入力にすると空間的文脈が加わり OOF / AUC が改善する（`K068` 疎サンプリング条件での再検証） | 元 DICOM（中央値 314 枚）から等間隔 64 枚へ疎サンプリングしたキャッシュのため、隣接 3 枚は元系列で約 5 枚間隔となる。物理連続 3 断面ではないが、近傍断面の空間的文脈を加えることで単一断面より骨折判別しやすくなる | 同一キャッシュ・同一バックボーンでマクロ ROC-AUC が `+0.01〜+0.03`、Weighted LogLoss が `-0.01〜-0.03` 改善する | 自力（`K068`） | **不支持**: E00 → E03 で `+0.0077`（[+0.0036, +0.0118]）悪化、AUC `+0.0014` |
| H4 | スライス埋め込みの単純平均プーリングから Gated Attention MIL へ変更すると、骨折がある少数スライスに注目でき OOF が改善する | 骨折は 32〜64 スライス中のごく一部（数枚）にのみ現れるため、単純平均では正常スライスに希釈される | 特に局所的な単一椎体骨折で検出力が上がり、Weighted LogLoss が `-0.01〜-0.04` 改善する | 自力 | **不支持**: E00 → E04 で `+0.0219`（[+0.0163, +0.0270]）悪化、AUC `-0.0084` |

## 実験ログ

詳細は `experiments.jsonl`（`kumite.runs.RunStore` で追記。記録は書き換えず、やり直しは別の run_id）。

| run | 比較元 | 変更点（1つだけ） | OOF (Weighted LogLoss) | macro AUC | Late | 判定 |
|---|---|---|---:|---:|---|---|
| dummy (P0) | — | 定数 `0.5`（疎通確認のみ） | 0.69315 | 0.50000 | Public 0.6931 / Private 0.6931 | 疎通 OK |
| E00 | — | Baseline（convnext_tiny・256px・32 スライス・2D・mean・BCE） | 0.58634 | 0.6297 | Public 0.5398 / Private 0.6351 | 基準 |
| E01 | E00 | E00 の生 logit に K083 補正（親予測再利用） | **0.53515** | 0.6297 | Public 0.5243 / Private 0.5817 | P4 勝者・最終採用 |
| E02 | E00 | 損失を公式重みの重み付き BCE に | 0.54239 | 0.6229 | — | 改善するが E01 に劣る |
| E03 | E00 | 入力を疎 2.5D（隣接 3 枚）に | 0.59407 | 0.6311 | — | 悪化 |
| E04 | E00 | 集約を Gated Attention MIL に | 0.60820 | 0.6213 | — | 悪化 |
| P6A | E01 | 集約を biGRU + attention に（学習あり + K083） | 0.54968 | 0.5802 | — | 悪化（+0.0145、[+0.0064, +0.0226]） |
| P6B | E01 | 入力スライス数 32 → 64（学習あり + K083） | 0.53407 | 0.6360 | — | 差 −0.0011（[−0.0034, +0.0013]）、許容差未満 |

- 3 正規化の感度分析: 勝者 `E01` は 3 方式すべてで P4 の最良。症例正規化では順位が入れ替わり（E01 `0.53313` < E00 `0.53361` < E03 `0.53763` < E02 `0.54153` < E04 `0.54496`）、E02 が E00・E03 より下になる。症例正規化での K083 補正の改善は `-0.0005` にとどまり、主指標（`-0.0512`）・列正規化（`-0.0494`）と大きく異なる。

## Baseline と提出パイプライン（P3）

- `E00`（`convnext_tiny.fb_in22k_ft_in1k`・256px・32 スライス・2D・mean pool・標準 BCE・5 epoch 固定・5-fold）: pooled OOF Weighted LogLoss **`0.58634`**（症例正規化 `0.53361` / 列正規化 `0.56949`）、macro AUC `0.6297`、fold 別 `0.5858 / 0.5505 / 0.5806 / 0.6048 / 0.6101`。
  - 参考（P1 の定数予測）: 訓練陽性率 `0.6127`、K083 補正後の定数 `0.5668`。E00 は補正なしの確率出力のままでは K083 補正後の定数予測にも劣る。
- 公開前に 2 回、学習完了後の公開段階で失敗し、未公開のまま同一 `run_id` で再実行した（記録の書き換えではない）。
  1. CV 成果物契約のチェックポイント検証器が SHA-256 以外（`size_bytes`）を返し、契約検証で拒否された → SHA-256 のみ返すよう修正し、本番の契約を `validate_artifact_dir` で通す正常・異常対照を追加。
  2. 必須検査 `derived_cache` が未記録（`DerivedAssetStore.verify_cached` は資産ハッシュの登録だけで検査名を記録しない）→ `record_derived_cache_check` を CV・export の両入口に追加。E2E テストが検査を手で記録していたため検出できなかった反省から、本番 `quality-gates.toml` の必須検査集合が `run_experiment`・`publish_official_export` の実コード経路（AST で記録呼び出しを抽出）に含まれることを検査するテストを追加し、記録呼び出しを外す targeted mutation で失敗することを確認した。
- 推論 Notebook（`src/export.py`）: 学習時と同一ソースの `ct_prep`（全系列ヘッダソート → 抽出 → 骨窓 → JPEG）・`stack_slices_to_3ch`・`CervicalSpineMILModel`・後処理を埋め込み、fold ごとに sigmoid → fold 平均 →（K083 レシピのみ）補正の順で集約する。Kaggle では CUDA FP16 autocast。
- 実行経路パリティ:
  - 合成 DICOM（ファイル番号順と Z 順が非単調な 2 症例）: ローカル学習経路（`ct_prep` → 決定論 tar → `StudySliceDataset`）と、生成済み .ipynb の推論コアを独立名前空間で実行した結果が、JPEG・入力テンソル完全一致、fold logit 誤差 0（CPU FP32）。異常対照（HU 窓の丸め・正規化定数・アンサンブル順序・Z ソート鍵の改変、モデルハッシュ不一致、設定不一致）は全て拒否。
  - Kaggle 実 DICOM（`shion5/kumite-rsna-cspine-065-parity-e00` v2、train 4 症例: 非単調・同一 Z 541 組の `1.2.826.0.1.3680043.20756`、反転、正順 2 件）: 生 DICOM から再処理した 64 枚の JPEG が派生キャッシュとバイト一致、入力テンソル一致。fold 別 logit はローカル CPU FP32 との誤差比が Kaggle CPU FP32 で `0.0020`（許容 rtol/atol `1e-3`）、Kaggle CUDA FP16 で `0.0081`（許容 rtol `5e-2` / atol `1e-1`）。Kaggle の `timm` は `1.0.30`（ローカル `1.0.31`）。
    - P3〜P8 レビュー後の修正: 照合関数が NaN・形状不一致（NumPy の broadcasting で `1×8` やスカラーが通る）を受理していたため、形状 `(5, 8)` の厳密一致・非有限値（JSON の `NaN`/`Infinity` リテラル含む）の拒否・項目の完全一致・`device == "cuda"`（CPU フォールバックを CUDA パリティとして受理しない）を追加し、異常対照テストを加えた。保存済みの parity JSON（SHA-256 `753cbab8…9e72`、再実行なし）を新しい照合で再検証し、同じ誤差比で通過した（`outputs/submissions/parity_e00_compare_v2.json`）。
- 公開版の `test.csv`（3 症例）と `test_images`（別の 3 症例）は一致しない（確認用 Notebook で実測）。Notebook は、全症例が揃えば採点モード、既知の公開版 `test.csv`（SHA-256 一致）で全欠落のときだけ公開コミットモード（`test_images` の実症例で推論全経路を通し、採点されない仮の 0.5 を出力）、それ以外はエラーとする。
- Late Submission: `shion5/kumite-rsna-cspine-065-submit-e00` v2（提出パイプライン確認。選定には使わない）→ **Public `0.5398` / Private `0.6351`**。隠しテストの再実行で採点まで完走し、提出パイプラインが機能することを確認した。

## 上位解法の調査（P5）

P4 の 5 レシピ（E00〜E04）は P2 で選定計画ハッシュに封印済みで、調査結果で変更できない。学習待ち時間に調査を並行した。

| 順位 | 出典（優先度） | 椎体の位置推定・スライス選択 | 入力 | モデル | 損失・後処理 |
|---|---|---|---|---|---|
| 1 位 | 第三者の解説（Zenn、本人 writeup は Kaggle 上で本文を取得できず未確認） | 87 症例の 3D マスクで 3D U-Net（C1〜C7 の 7ch）を学習し全症例の椎体マスクを推定 | 椎体ごとに等間隔 15 スライス、±2 近傍の 5ch + 予測マスク 1ch、384/512px | 2D CNN（EffNetV2-S・ConvNeXt・NFNet-L0）+ LSTM。椎体単位と患者単位（7×15 枚）の 2 型 | 解説に記載なし |
| 2 位 | 本人の公開コード README | 87 症例のマスクで 2.5D U-Net（efficientnet-b0）を学習し、椎体ごとに切り出し範囲とファイル番号を保存。bbox CSV は未使用 | 椎体ごとに等間隔 24 スライス | CNN（tf_efficientnetv2_s・resnest50d）+ biGRU + attention | README に記載なし。誤ラベル 2 症例を除外 |
| 3 位 | 本人の公開コード README | セグメンテーションから作った bbox で頸椎領域を切り出し、椎体ごとの「面積比」ラベルでスライス単位の補助学習 | 96 枚 → 32×3ch の 2.5D、最大 192 スライスへ補間 | 2D CNN（resnest50d・seresnext50・efficientnetv2_rw_m）+ 1D RNN + attention | 最終段は公式指標を損失に使用 |

- 共通する着眼点: (1) 椎体の位置推定と椎体ごとのスライス列、(2) 症例あたりのスライス数の増加（自分の 32 枚に対し 96〜105 枚）、(3) スライス特徴の系列モデル（LSTM / GRU + attention）。
- 現在の派生キャッシュ（症例あたり等間隔 64 枚・256px・セグメンテーション出力なし）で公平にアブレーションできるのは (2)(3)。(1) は Kaggle 側でのセグメンテーション学習とキャッシュ再生成が必要なため P6 の対象外とし、未検証として残す。
- 出典: [darraghdog/rsna22](https://github.com/darraghdog/rsna22)、[ryanyuerong/RSNA2022RAWE](https://github.com/ryanyuerong/RSNA2022RAWE)、[1 位解説（Zenn）](https://zenn.dev/yuto_mo/articles/f9fb1c8297f252)。

## P6 計画（P4 選定後・P6 学習前に固定）

- P4 選定（`outputs/selection_p4.json`、SHA-256 `aebb8bc1f79d58fbd1da93171692d90587c32f4c2aae3e9144b05e6d889ff803`）: 勝者 **`E01`**（pooled `0.53515`）。許容差 `0.005` 内に優先順位の高い候補なし（E00 `0.58634`）。
- P6 候補（`recipes_p6.json`、P6 run の `SourceSpec` にのみ宣言して E00〜E04 のソース指紋を保つ）: どちらも E01 の構成（E00 と同一学習 + K083 補正、親予測再利用なし）から 1 因子だけ変える。
  - `P6A`: スライス集約 mean → biGRU + attention（P5 の着眼点 (3)）。予想: `-0.005〜-0.02`。ただし P4 の E04（Gated Attention）が E00 より悪化しており、系列モデルでも同様に悪化する可能性がある。
  - `P6B`: 入力スライス数 32 → 64（P5 の着眼点 (2)、キャッシュ全枚）。予想: `-0.005〜-0.015`。
- P6 計画（`plan_hash` `cff5855624bf44ed2bec30da3247e7cec49c63fffe616ea208bafd87dd68b735`）: 候補順 `P6A` → `P6B`、pooled、許容差 `0.005`。
- **最終採用規則**: P6 勝者の pooled OOF が P4 勝者（E01）より `0.005` を超えて小さい場合のみ P6 勝者を採用し、それ以外は E01 を採用する（`src/final_selection.py`）。Late Submission のスコアは使わない。
- 封印範囲（レビュー P2-1 を受けて明記）: P6 run の `plan_hash` に入るのは候補・優先順・レシピ・指標・方向・許容差で、`SourceSpec` には許容差 `DEFAULT_TIE_TOLERANCE = 0.005` と P6 候補名を定義する `src/inputs.py`、および `recipes_p6.json` が含まれる。一方、P4 勝者 `E01`・P4 選定記録の SHA-256・「P6 勝者の改善量が許容差を厳密に超えたら P6 を採用する」という比較規則（`final_selection.py` の `decide_final`）は P6 の計画ハッシュにも `SourceSpec` にも入っていない。これらが P6 学習前に決まっていたことは、この README の節（Git 未 commit）と最終採用記録（`final_selection.json` が P4/P6 選定記録の SHA-256 を保持）でしか示せない。既存の `plan_hash` と CV 証跡は遡って書き換えない。次のコンペでは P6 計画の configuration に親勝者・親選定記録の SHA-256・採用規則を含める。

## P6 結果・最終評価・エラー分析（P7）

- P6: `P6A` pooled `0.54968`（E01 比 `+0.0145`、[+0.0064, +0.0226]、AUC `0.5802`）、`P6B` `0.53407`（E01 比 `-0.0011`、[−0.0034, +0.0013]、AUC `0.6360`）。P6 選定（`outputs/selection_p6.json`）の勝者は `P6B`。
- 最終採用（`outputs/final_selection.json`）: `P6B` の改善量 `0.0011` が事前固定の `0.005` を超えないため **`E01`** を採用。
- 正式 export `export_e01_v1`（`outputs/exports`）: `publish_export` で選定記録（P4、SHA-256 `aebb8bc1…`）に結合し、export 用 recorder で必須検査 11 件（`derived_cache` 等）を再実行。`audit_export` は `semantic_reverified`。export のモデル 5 本は E00 の封印チェックポイントと SHA-256 一致、Kaggle に上げた `shion5/kumite-rsna-cspine-065-models-e00` の元ファイルとも一致。提出には export の `submit.ipynb`（SHA-256 `d6e43657…`）をそのまま push した。なお `kernel-metadata.json` の `id` は `…-submit-export-e01-v1` だが、Kaggle はタイトルからスラッグ `shion5/kumite-rsna-cspine-065-submit-e01-export-e01-v1` を付けた。公開後に `export.py` へ監査用サブコマンドを追加した（生成処理は変更なし）。
- 外部評価 receipt（レビュー P1-2 を受けて追加、[`external_eval/export_e01_v1_late.json`](external_eval/export_e01_v1_late.json)、`src/external_eval.py`）: 最終採用記録の SHA-256・export ID・export evidence・Notebook・正本 E00 チェックポイント 5 本の SHA-256 と、Kaggle 側の Notebook（`kernel_ref`・version 1・`scriptVersionId` 385340952）・モデル Dataset（version 1）・Submission ref `60149770`・採点状態・Public/Private を 1 つの JSON にまとめた。ローカル側は `verify` のたびに再検証する（`audit_official_export` は export の記録・実ファイル・Notebook 埋め込みハッシュを正本 E00 のチェックポイントと直接照合するよう強化し、正本ハッシュ 1 件の改ざんで停止することを targeted mutation で確認）。Kaggle 側は API の観測値で、採点済み Submission の URL が対象 Notebook の版を指すこと・取り直した Notebook のセルが export と一致すること（Kaggle は ipynb を再直列化するためファイルのバイトは一致しない）・Dataset 参照と更新時刻が実行時刻より前であることまでを照合する。手元にある実行ログは公開コミット時のもので、隠しテストでの再実行ログは見られない。
- 外部評価（Late Submission）: E01 **Public `0.5243` / Private `0.5817`**。E00（`0.5398` / `0.6351`）から両方とも改善し、CV（`-0.0512`）と同じ向き。Private の改善幅（`-0.0534`）は CV に近く、Public（`-0.0155`）は小さい。Public/Private の症例数・正規化方式は不明で、差の原因は切り分けていない。
- エラー分析（勝者 E01、`analysis/p7_analysis_v2.json`。v1 と run 別指標・bootstrap は同一で、条件群別に AUC を定義できたターゲットと共通ターゲットの macro AUC を追加した。v1 は 2026-12-20 に当時のコードで `analysis_reproduced` を確認済みで、`analyze.py` を変更したため現在のコードでは再検証できない）:
  - 椎体別 AUC: C2 `0.740`、C1 `0.698`、patient_overall `0.687` に対し C3 `0.504`・C4 `0.586`・C5 `0.596`。下位頸椎の識別がほぼできていない。
  - 骨折椎体数別 LogLoss: 0 個 `0.5337`、1 個 `0.4753`、2 個 `0.5858`、3 個以上 `0.7678`。多発骨折の症例ほど悪い。陽性症例群の C1〜C7 macro AUC は 1 個 `0.541`、2 個 `0.561`、3 個以上 `0.494`（0 個の群は全例陰性で AUC を定義できない）。群ごとに陽性数が異なるので、LogLoss の差は構成差を含む。
  - bbox 注釈あり 235 症例（全例陽性）: LogLoss `0.6517`、注釈なし 1,784 症例 `0.5149`。注釈あり群は patient_overall の AUC を定義できないため、共通に定義できる C1〜C7 の macro AUC で比べると `0.520` 対 `0.637`（注釈なし群の 8 ターゲット平均は `0.645`）。LogLoss の差は陽性率（patient_overall 100% 対 40.7%）の違いを含み、モデルの性能差だけではない。
  - ファイル番号順と Z 順の関係: 正順 1,821 症例 `0.5288`、反転 197 症例 `0.5902`、非単調 1 症例 `0.3678`。反転症例で悪いが、反転症例は陽性率が高く（121/197）、順序処理の誤りによるものかは切り分けていない（順序は全系列ソート済みで、Kaggle 実 DICOM パリティの反転症例でも一致）。
