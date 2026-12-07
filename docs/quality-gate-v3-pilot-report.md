# Quality Gate v3 — Phase C 実コンペパイロット・導入適格性評価レポート

- 対象ブランチ: `codex/quality-gate-v3`（基準コミット: `4f063e9` / Phase B.3 承認済み）
- 機械可読サマリ: `docs/quality-gate-v3-pilot-results.json`
- パイロットテスト・アダプター: `tests/test_quality_gates_v3_pilots.py`, `tests/pilot_adapters_v3.py`
- ポリシー弱体化 CI 検査: `src/kumite/policy_check.py`, `.github/workflows/ci.yml`, `tests/test_policy_check.py`
- 既定テンプレート状態: `templates/competition/quality-gates.toml` は `version = 2` を維持（Phase C レビュー完了まで未切替）

---

## 1. エグゼクティブサマリと正式採用の可否提案

### 結論（提案）

**新規コンペへの Quality Gate v3 の正式採用を推奨する（条件付き承認：Phase C レビュー完了後に `templates/competition/quality-gates.toml` を `version = 3` へ切替）。**

- **Effectiveness（有効性）**: 全 5 パイロット（C1〜C5）で実際のコンペ処理経路と v3 正式予約・検証・公開経路を結合し、**対象障害の拒否だけでなく、v2 では捕捉できなかった「検証器の呼び忘れ・証跡の欠落・契約不一致・未宣言依存」の追加的拒否を全パイロットで実証した**。
- **Usability（使いやすさ）**: Phase B.3 のトップレベル callable 制約（`ValidatorContract` / `ReconcilerContract`）を実コンペへ適用する中で、2 件の実用上の即時修正点（`settings` / `input_paths` の明示注入、`publish_cv_run` の dense OOF に対する不要な `valid_masks` 注入の解消）を発見・最小修正した。修正後はクロージャや非宣言グローバルに頼らず、1 コンペあたり **39〜80 行（平均 60 行）** の薄いアダプターで自然に適用できた。
- **Cost（コスト）**: 10,000 行 `float64` OOF の実測マイクロベンチマークで、v2 に対する v3 の追加オーバーヘッドは **公開時 +0.86 ms（15.22 ms → 16.08 ms）、再検証時 +0.96 ms（1.00 ms → 1.96 ms）** と実用上無視できる水準であり、追加実装コストも既存個別 validator の流用・代替と釣り合う。

---

## 2. パイロット総合結果表（区分 A / B / C）

> **区分 A（修正前実装）の取得可否に関する明記**
> - **C2 (`#056`)**: 実際の修正前コミット `7642f7c~1:competitions/056-llm-detect-ai-generated-text/src/features.py` を `git show` で取得し、**実修正前コードそのもの**で障害を再現した。
> - **C1 (`#008`, `dcf79cc`) / C3 (`#062`, `a87eea9`) / C4 (`#057`, `e675359`) / C5 (`#017`, `a07a74a`)**: いずれも単一コミットでコンペがリポジトリに投入されており、修正前コミットが履歴上取得できない。そのため「当時の問題を模擬した明示的な targeted mutation」によって区分 A を再現しており、実修正前コードの検証とは明確に区別している。

| Pilot | 障害ID | 実際に使用したコンペ関数 | 修正前またはmutation | 現行v2 | v3 | 拒否段階 | 正式公開の有無 |
|---|---|---|---|---|---|---|---|
| C1 (#008) | G301 正常対照 (bool unknown mask + holdout + manifest) | `features.make_unknown_mask`, `experiment.validate_unknown`, `experiment.check_saved_unknown`, `experiment.audit`, `experiment.score` | NOT_APPLICABLE | PASS | PASS (`semantic_reverified` / `analysis_reproduced`) | なし | あり (検証済) |
| C1 (#008) | G301 int64 型 unknown mask 混入 | `experiment.validate_unknown`, `experiment.check_saved_unknown` | FAIL (targeted mutation: 素の `.npy` 保存は通過) | REJECTED | REJECTED | CV 公開前 (`ArtifactContract`) | なし |
| C1 (#008) | G301 行数・対応行が異なる unknown mask | `features.make_unknown_mask`, `experiment.validate_unknown` | FAIL (targeted mutation) | REJECTED | REJECTED | CV 公開前 (`ValidatorContract`) | なし |
| C1 (#008) | G303 ホールドアウト証跡改変・欠落・余剰キー | `experiment.audit`, `experiment.score` | FAIL (targeted mutation) | REJECTED (個別照合時のみ) | REJECTED | Export 公開前 (`ReconcilerContract` / `ArtifactContract`) | なし |
| C1 (#008) | G303 公開時と再監査時の契約不一致 | `experiment.audit` | FAIL (targeted mutation) | UNVERIFIED (再監査契約なし) | REJECTED | 再監査時 (`verify_export`) | 既存のみ (改変不可) |
| C1 (#008) | G308 誤集計だが `results_sha256` が整合する `AnalysisManifest` | `experiment.audit` | FAIL (targeted mutation) | UNVERIFIED | REJECTED | Manifest 再検証 (`verify_analysis_manifest`) | なし |
| C1 (#008) | **v3追加効果**: `artifact_contract` / `unknown_mask_integrity` / `reconcilers` 省略 | `experiment.validate_unknown`, `experiment.audit` | FAIL | PASS (呼び忘れ通過) | REJECTED | CV / Export 公開ゲート (`publish_gated_cv` / `export_gated_bundle`) | なし |
| C2 (#056) | G307 正常対照 (NLL キャッシュ生成・ヒット・Export・モデル再ロード一致) | `features.cached_nll`, `data.load_training_table`, `models.SubmissionModel` | NOT_APPLICABLE | PASS | PASS (`semantic_reverified`, ヒット時再計算なし) | なし | あり (検証済) |
| C2 (#056) | G307 同一生成契約での値ファイル (`nll.npy`) 改変 | **実修正前コミット** `7642f7c~1:features.py` vs 現行 `features.cached_nll` | FAIL (**実修正前コードが改変済配列を無検証返却**) | REJECTED | REJECTED | `DerivedAssetStore.get_or_compute` | なし |
| C2 (#056) | G307 生成コード・設定・出力スキーマ変更時の契約不一致 | `features.cached_nll` | FAIL (**実修正前コード**) | REJECTED | REJECTED | `DerivedAssetStore` / `ArtifactContract` | なし |
| C2 (#056) | G307 キャッシュヒット時の上位モデル原本 1 バイト改変 | `features.load_pinned_model` | FAIL (**実修正前コードに原本照合なし**) | REJECTED | REJECTED | `DerivedAssetStore` / `PinnedAsset.verify` | なし |
| C2 (#056) | G307 生成途中の原本変更による公開拒否 | `features.cached_nll` | FAIL (targeted mutation) | UNVERIFIED (途中変更の事前/事後照合なし) | REJECTED | `DerivedAssetStore` 公開前 | なし |
| C2 (#056) | G307 未宣言ファイルのモデルロード対象からの隔離 | `features.load_pinned_model` | FAIL (**実修正前コード**) | REJECTED (個別) | REJECTED / 隔離 (`stage_pinned_files`) | ステージング境界 | なし |
| C2 (#056) | G304 公式学習データと外部コーパスのラベル・課題番号不一致 | `data.load_training_table` | FAIL (targeted mutation) | REJECTED | REJECTED | 学習データ照合 / `CheckRecorder` | なし |
| C2 (#056) | G306 提出 CSV の行 ID・予測対応変更 & モデル再ロード不一致 | `models.SubmissionModel` | FAIL (targeted mutation) | REJECTED (個別) | REJECTED | Export 公開前 (`ValidatorContract`) | なし |
| C2 (#056) | **v3追加効果**: `derived_cache` / `external_assets` 証跡欠落・無検証キャッシュ経路 | `features.cached_nll`, `models.SubmissionModel` | FAIL | PASS (呼び忘れ通過) | REJECTED | CV 公開ゲート (`publish_gated_cv`) | なし |
| C3 (#062) | G302/G304/G306 正常対照 (親→子 `RunStore`・連続学習と resume 一致) | `experiment.model_dependencies`, `model.predict`, `model.fit`, `model.validate_checkpoint` | NOT_APPLICABLE | PASS | PASS (`semantic_reverified`) | なし | あり (検証済) |
| C3 (#062) | G302 ファイルハッシュ一致だが `ExecutionContract` 不一致の親 run | `experiment.model_dependencies` | FAIL (targeted mutation) | REJECTED (個別照合時のみ) | REJECTED | 予約時 (`reserve_cv` / `verify_parent_execution`) | なし |
| C3 (#062) | G302 `dependency_contracts` の欠落 | `experiment.model_dependencies` | FAIL (targeted mutation) | PASS (v2 は任意) | REJECTED | 予約時 (`reserve_cv`) | なし |
| C3 (#062) | G304/G306 生予測座標への NaN/Inf 注入 (clip/filter 隠蔽の再現と事前拒否) | `model.predict` | FAIL (targeted mutation: clip/filter が NaN を除去し無エラー化) | REJECTED (実 `model.predict` の事前検査) | REJECTED (検査失敗後は `CheckRecorder` が恒久ブロック) | 後処理前検査 + CV 公開ゲート | なし |
| C3 (#062) | G307 チェックポイントの epoch・設定・入力行不一致 | `model.validate_checkpoint` | FAIL (targeted mutation) | REJECTED | REJECTED | resume 前検査 (`validate_checkpoint`) | なし |
| C3 (#062) | **v3追加効果**: 親契約照合の呼び忘れ・`pre_postprocess` 検査未記録 | `experiment.model_dependencies`, `model.predict` | FAIL | PASS (呼び忘れ通過) | REJECTED | 予約時 (`reserve_cv`) / CV 公開ゲート (`publish_gated_cv`) | なし |
| C4 (#057) | G304/G305/G307 正常対照 (固定資産・重み共有・内容依存 logits 循環逆写像) | `science.Reader.infer`, `science.verify_frozen_weights`, `experiment.verify_comparison_baseline` | NOT_APPLICABLE | PASS | PASS (`semantic_reverified`) | なし | あり (検証済) |
| C4 (#057) | G307 `tokenizer.json` 固定資産 1 バイト改変 | 実 `PreTrainedTokenizerFast` (`tokenizer.json`) | FAIL (targeted mutation) | UNVERIFIED (個別 digest 呼出時のみ) | REJECTED | ロード前 (`PinnedAsset.verify`) | なし |
| C4 (#057) | G304 入力埋め込み共有切断 & r2 ロード不具合 (`missing_keys` / `tie_word_embeddings`) | `science.verify_frozen_weights` | FAIL (targeted mutation) | REJECTED | REJECTED | モデルロード時 (`verify_frozen_weights` + `CheckRecorder`) | なし |
| C4 (#057) | G302 実 `RunStore` での対照 run 契約不一致 | `experiment.verify_comparison_baseline` | FAIL (targeted mutation) | REJECTED (個別) | REJECTED | 予約時 (`reserve_cv` / `verify_parent_execution`) | なし |
| C4 (#057) | G305 循環配置の逆写像向き反転・逆写像省略 (内容依存 logits) | `science.Reader.infer` | FAIL (targeted mutation: 予測順位が不正化) | REJECTED (内容依存検証で検出) | REJECTED (`cyclic_inverse_mapping` 不変条件) | CV 公開前 (`CheckRecorder`) | なし |
| C4 (#057) | **v3追加効果**: `model_load` / `cyclic_inverse_mapping` 実行証跡欠落 | `science.verify_frozen_weights`, `science.Reader.infer` | FAIL | PASS (呼び忘れ通過) | REJECTED | CV 公開ゲート (`publish_gated_cv`) | なし |
| C5 (#017) | G304/G306/G301 正常対照 (時系列・リング境界 19/20/21・offline/online 一致・ホールドアウト再構築) | `replay.offline`, `replay.Replay`, `serving.Predictor`, `experiment.score`, `experiment.audit` | NOT_APPLICABLE | PASS | PASS (`semantic_reverified`) | なし | あり (検証済) |
| C5 (#017) | G304 ユーザー時刻逆行・不正 `part`/`question_id`・保存状態欠損・ラベル開示順破壊 | `replay.Replay.step`, `replay.Replay.restore`, `serving.Predictor` | FAIL (targeted mutation) | REJECTED | REJECTED | 特徴生成・復元境界 (`Replay` / `ValidatorContract`) | なし |
| C5 (#017) | G304 コンテナ内ラベルリーク (mutation) | `replay.offline`, `replay.Replay.step` | FAIL (targeted mutation) | REJECTED (parity 検査時) | REJECTED (`execution_path_parity`) | 特徴生成境界 (`CheckRecorder`) | なし |
| C5 (#017) | G301 Notebook 入口 / 推論経路 (`serving.py`) のソース契約漏れ | `notebooks/predict.py`, `serving.py` | FAIL (targeted mutation) | UNVERIFIED (静的 import 矛盾未検査) | REJECTED | 予約時 (`reserve_cv` 静的 import 矛盾検査) | なし |
| C5 (#017) | 外部評価不能契約 (`external_evaluation="unavailable"` で `uses_holdout=false`) | `quality-gates.toml` | FAIL (targeted mutation) | NOT_APPLICABLE (v2 に契約なし) | REJECTED | ポリシー読込時 (`parse_gate_policy_bytes`) | なし |
| C5 (#017) | G303 ホールドアウト予測・評価対象・選定証跡の改変 | `experiment.score`, `experiment.audit` | FAIL (targeted mutation) | REJECTED (個別) | REJECTED | Export 公開前 (`ReconcilerContract`) | なし |
| C5 (#017) | **v3追加効果**: `execution_path_parity` / `serving_state_contract` / ホールドアウト成果物欠落 | `replay.offline`, `serving.Predictor`, `experiment.audit` | FAIL | PASS (呼び忘れ通過) | REJECTED | CV / Export 公開ゲート (`publish_gated_cv` / `export_gated_bundle`) | なし |

---

## 3. 各パイロットの詳細所見（C1〜C5）

### C1: `#008 Microsoft Malware Prediction`（対象: G301, G303, G308）
- **使用実コード**: `features.make_unknown_mask`, `experiment.validate_unknown`, `experiment.check_saved_unknown`, `experiment.audit`, `experiment.score`。
- **検証済み事項**:
  - 正常な `bool` unknown mask の公開と `verify_cv_run(..., require_level="semantic_reverified")` 再検証が PASS。
  - 同 shape の `int64` unknown mask（dtype 不一致）および行数・対応行ずれを `ArraySchema` + `ValidatorContract` で拒否し、失敗後に run が公開されないことを確認。
  - 実 `experiment.audit` / `experiment.score` によるホールドアウト証跡再構築 (`ReconcilerContract`)、部分改変・欠落・余剰キーの拒否、公開時と再監査時の契約不一致拒否を確認。
  - `AnalysisManifest` で実 `experiment.audit` を再実行し `analysis_reproduced` を取得。さらに「誤った集計値に一致する `results_sha256` を持つ不正 manifest」が `verify_analysis_manifest(..., recompute=...)` で確実に拒否されることを実証（ハッシュ一致のみでは不十分で再計算照合が必要という G308 の核心を検証）。
- **v3 追加効果**: `artifact_contract` 省略、`unknown_mask_integrity` 検査省略、`reconcilers` 省略がいずれも正式公開ゲートで拒否された。

### C2: `#056 LLM - Detect AI Generated Text`（対象: G307, G304, G306）
- **使用実コード**: 実際の修正前コミット `7642f7c~1:features.py`、現行 `features.cached_nll` / `features.load_pinned_model`、`data.load_training_table`、`models.SubmissionModel`。
- **検証済み事項**:
  - **実修正前コードの直接再現**: `7642f7c~1` の `features.py` を隔離実行し、改変された `nll.npy` が無検証でそのまま返却されること、および `load_pinned_model` が存在しないことを確認。
  - `DerivedAssetStore` + `PinnedAsset` + `stage_pinned_files` による正常キャッシュ生成とヒット（ヒット時に生成関数 `compute_calls == 1` のままで再実行されないこと）。
  - 生成コード・設定・出力スキーマ変更時の契約不一致、同一契約での値ファイル改変、ヒット時の上位モデル原本 1 バイト改変、生成途中の原本改変による公開拒否、未宣言ファイルのステージング隔離を全て実証。
  - 公式学習データと外部コーパスのラベル・課題番号不一致（実 `data.load_training_table`）、提出 CSV の ID/予測対応改変、実 `SubmissionModel` の `joblib.load` 再推論と提出 CSV の parity 検証を確認。
- **v3 追加効果**: `derived_cache` 証跡欠落、`DerivedAssetStore` を経ない素のキャッシュ経路、`external_assets` 証跡欠落が正式公開ゲートで拒否された。
- **発見した共通基盤の不具合**: `publish_cv_run` が `ArraySchema(finite="all")` の dense OOF に対しても `valid_masks["oof.npy"]` を自動注入してしまい、`verify_cv_run` が誤拒否する問題を発見・即時修正（§6 参照）。

### C3: `#062 RSNA Pneumonia Detection Challenge`（対象: G302, G304, G306, G307）
- **使用実コード**: `experiment.model_dependencies`, `model.predict`, `model.fit`, `model.validate_checkpoint`（モデルのみ軽量な `_TinyDetector` を使用し、推論・後処理・学習・チェックポイント検証経路と `RunStore` / `verify_parent_execution` は一切モックなし）。
- **検証済み事項**:
  - 実 `RunStore` に親モデル run を正式公開し、実 `experiment.model_dependencies` が返す依存宣言と `dependency_contracts` で子 run を正常公開・`semantic_reverified` 再検証。
  - ファイルハッシュは一致するが `ExecutionContract`（例: `seed` / `training`）が異なる親 run、および `dependency_contracts` 欠落を `reserve_cv` で拒否。
  - 生座標への NaN/Inf 注入時、単純な clip+filter 変異では異常値が隠蔽されて無エラー通過する一方、実 `model.predict` の後処理前検査および v3 `CheckRecorder` 記録により確実に拒否され、一度失敗した recorder では呼出元が例外を握り潰しても公開できないことを確認。
  - `model.validate_checkpoint` による epoch・設定・入力行不一致の拒否、および軽量 `_TinyDetector` での 2 epoch 連続学習と 1+1 epoch checkpoint resume の完全一致（parity）を確認。
- **v3 追加効果**: 親契約照合（`dependency_contracts`）の省略および `pre_postprocess` 検査の未記録を正式公開ゲートで拒否。

### C4: `#057 Kaggle - LLM Science Exam`（対象: G304, G305, G307, G302）
- **使用実コード**: `science.Reader.infer`, `science.verify_frozen_weights`, `experiment.verify_comparison_baseline`、実 `tokenizers.Tokenizer` + `PreTrainedTokenizerFast` (`tokenizer.json`)、および実モデルと同じ重み共有・encoder-decoder 構造を持つ軽量 `_TinySeq2Seq`（出力 logits はプロンプト中の選択肢テキスト内容に依存）。
- **検証済み事項**:
  - 正常な固定モデル資産 (`PinnedAsset`) と `tokenizer.json` の 1 バイト改変拒否。
  - 実 `science.verify_frozen_weights` による共有埋め込み検証、入力埋め込み共有を切断する targeted mutation の拒否、r2 ロード不具合（`missing_keys` / `tie_word_embeddings=True`）の拒否。
  - 実 `RunStore` + `experiment.verify_comparison_baseline` による対照 run 契約不一致の拒否。
  - 選択肢内容に依存する logits を使った循環配置の逆写像検証（実 `Reader.infer`）。逆写像の向き反転および逆写像省略のいずれでも予測順位が崩れてテストが失敗することを確認。
- **v3 追加効果**: `model_load` 実行証跡の欠落および `cyclic_inverse_mapping` 不変条件証跡の欠落を正式公開ゲートで拒否。

### C5: `#017 Riiid Answer Correctness Prediction`（対象: G304, G306, G301, 外部評価不能契約）
- **使用実コード**: `replay.offline`, `replay.Replay` (`step`, `restore`), `serving.Predictor`, `experiment.score`, `experiment.audit`, `notebooks/predict.py`。
- **検証済み事項**:
  - 正常な時系列・`task_container_id` 処理、リングバッファ容量境界（19, 20, 21 問目の `recent_answered` / `recent_accuracy`）、同一コンテナ内の複数問に対する非リーク性を実 `replay.offline` と実 `replay.Replay.step` の独立実行で完全一致（`atol=0.0`）検証。
  - コンテナ内ラベルリーク mutation が offline/online parity 検証で検出されることを確認。
  - ユーザー単位の時刻逆行、不正な `part` / `question_id` / 保存状態、ラベル開示順の破壊、状態復元時のキー欠落が実 `Replay` / `Predictor` / `ValidatorContract` で拒否されることを確認。
  - `notebooks/predict.py` が import する `serving.py` を `SourceSpec` から漏らした場合、予約時の静的 import 矛盾検査が拒否することを確認。
  - `external_evaluation = "unavailable"` 時に `uses_holdout = false` がポリシー読込で拒否されること、およびホールドアウト予測・評価対象・選定証跡の再構築照合 (`ReconcilerContract`) と改変拒否、実 `serving.Predictor` 再ロード推論を確認。
- **v3 追加効果**: `execution_path_parity` 未実行、`serving_state_contract` 未記録、ホールドアウト成果物欠落がいずれも正式公開ゲートで拒否された。

---

## 4. Phase B.3 正式 callable 契約の実用性評価（§6）

Phase B.3 で導入した「正式契約に使用できるカスタム validator / reconciler は `SourceSpec` と結合したモジュールトップレベル関数に限定する」制約を、全 5 パイロットで検証した結果をまとめる。

| 調査項目 | 評価結果 | 詳細 |
|---|---|---|
| 必要なデータや実効設定の明示方法 | **改善後 良好** | B.3 時点では `(Path,) -> Mapping` の 1 引数固定であり、実効設定や外部データパスをクロージャ・非宣言グローバル無しで渡せなかった。Phase C の最小修正で `ValidatorContract` / `ReconcilerContract` に `settings` + `input_paths`（SHA-256 内容指紋付き・読取専用 `MappingProxyType`）を追加したことで、明示的かつ改ざん検知可能になった。 |
| 従来のクロージャ型 validator からの移行負担 | **低〜中** | テスト内クロージャをモジュールトップレベル関数へ切り出し、ファクトリ関数（7〜23 行）で `ValidatorContract` / `ReconcilerContract` を組み立てるだけで移行可能。非宣言グローバルへの逃避はゼロ。 |
| 設定や入力の二重管理の有無 | **発生しない** | コンペ側の定数・設定辞書から `SourceSpec.settings` と `ValidatorContract.settings` を同一ソースで生成でき、入力ファイルも `input_paths` で直接ハッシュ封印されるため二重管理にならない。 |
| 別プロセスでの決定的な指紋 | **PASS（実測検証済み）** | `test_b3_callable_contract_cross_process_determinism` にて、別作業ディレクトリ・別 Python サブプロセスで生成した `ValidatorContract` / `ReconcilerContract` の `canonical_sha256(contract.snapshot())` が完全一致することを確認（`input_paths` は絶対パスではなく内容 SHA-256 をハッシュ化するため環境依存しない）。 |
| 正式契約と `custom_audit` の保証範囲の区別 | **適切に区別済み** | `ValidatorContract` / `ReconcilerContract` による検証は `semantic_reverified`、`AnalysisManifest` は再計算付きで `analysis_reproduced`、ハッシュのみは `sealed_identity` として厳密に区別され、保証水準の誤報告は発生しなかった。 |
| 検証器が参照する入力と封印設定の対応 | **対応済み** | `ValidatorContract` / `ReconcilerContract` は実行直前に `input_paths` の SHA-256 を再照合して改ざん・すり替えを拒否し、`settings` もスナップショットハッシュに結合される。 |

---

## 5. ポリシー弱体化対策の CI 組み込み（§7）

Phase B から持ち越した `audit_policy_transition` / `assert_no_policy_weakening` を、既存の GitHub Actions CI（`.github/workflows/ci.yml`）へ自動検査として組み込んだ。

- **実装**: `src/kumite/policy_check.py`（`uv run python -m kumite.policy_check --base <base_sha> --head <head_sha>`）
- **CI 組み込み**: `.github/workflows/ci.yml` の `pull_request` イベントにおいて `uv sync --locked` 直後（`docs` のみ変更時を除く）に自動実行。PR 本文（`PR_BODY` 環境変数）およびコミットメッセージを検査対象とする。
- **検出対象（全 7 項目、すべて `tests/test_policy_check.py` の 8 テストで正常・異常対照を検証済み）**:
  1. 既存 v2 / v3 `quality-gates.toml` マーカーの削除
  2. `version = 3` から旧バージョン（`2` / `1`）への降格
  3. `required_invariants` からの必須不変条件削除
  4. 特性フラグ（`uses_holdout` / `uses_derived_cache` 等）の `true -> false` 弱体化
  5. `[v3.not_applicable]` への適用除外追加による保証範囲縮小
  6. `external_evaluation` の降格（`kaggle_late -> unavailable` 等）
  7. 不正な TOML 構文（**明示承認でもバイパス不可**）
- **正当な変更の運用手順**: 弱体化が意図的かつ正当な場合のみ、PR 本文またはコミットメッセージに以下の 1 行を記載して人間の明示判断を残す。
  - `QUALITY_GATE_WEAKENING_ACK: <対象ファイルの相対パス> | <10文字以上の理由>`
  - 対象パス不一致や理由不足の記載は拒否される。
- **正常対照の確認**: 新規コンペの追加、従来 v1/v2 コンペの変更、v3 契約の強化（不変条件追加・フラグ `false -> true`）はいずれも承認不要で PASS することを確認。

---

## 6. v3 導入コストの実測結果（§8）

> **実測値と概算値の区別**: 下表の LOC・実行時間・ピークメモリ・マイクロベンチマークはすべて実測値である。既存コンペ本番コードへ恒久適用した場合の「削減可能 LOC」のみ、現行個別検証関数との機能重複に基づく概算値として明記する。

### 6.1 パイロット別の実装・実行コスト（実測値）

| Pilot | タスク固有 validator / reconciler 行数 (実測) | 共通 API 配線行数 (実測) | 合計追加アダプター行数 (実測) | 流用した既存検証関数行数 (実測) | 全テスト群 wall-clock (実測, `pytest`) | ピーク Python メモリ (実測, `tracemalloc`) | v2 比の追加検出障害 |
|---|---:|---:|---:|---:|---:|---:|---|
| C1 (#008) | 45 | 35 | 80 | 20 | 1.56 s | 66.43 MiB | 契約省略・証跡省略・再監査契約不一致・誤集計 manifest |
| C2 (#056) | 51 | 26 | 77 | 73 | 0.74 s | 5.08 MiB | キャッシュ証跡欠落・無検証キャッシュ経路・生成中原本改変・未宣言ファイル隔離 |
| C3 (#062) | 18 | 21 | 39 | 12 | 2.47 s | 139.55 MiB | 親契約照合呼び忘れ・親契約不一致・`pre_postprocess` 未記録・失敗 recorder ブロック |
| C4 (#057) | 0 | 20 | 20 | 31 | 1.11 s | 30.40 MiB | `tokenizer.json` 改変・`model_load` / `cyclic_inverse_mapping` 証跡欠落 |
| C5 (#017) | 50 | 26 | 76 | 17 | 3.44 s | 42.40 MiB | 静的 import 漏れ・外部評価不能契約違反・parity/状態/ホールドアウト証跡欠落 |

- 共通テスト用モジュールローダ（`load_competition_modules`, 実コンペ本番コードのテスト隔離用）は 35 行（全パイロット共有。実コンペ本番適用時は不要）。
- **概算（新規コンペ適用時の削減効果）**: 新規コンペでは `cached_nll` のキャッシュ検証（#056 で 41 行）、`load_pinned_model` のファイルハッシュ照合（32 行）、`model_dependencies` の親検証（12 行）などの定型部分を `DerivedAssetStore` / `PinnedAsset` / `reserve_cv` に置き換えられるため、実質的な純増コードは 1 コンペあたり **+20〜+50 行程度**（概算）に収まる。

### 6.2 v2 vs v3 公開・再検証オーバーヘッド（実測マイクロベンチマーク）

条件: `n_rows = 10,000` (`float64` OOF) + `test.npy` (`2,000` 要素) + `fold_info.json` + `submission.csv`、5 回反復の中央値。

| 処理 | v2 (中央値) | v3 (中央値) | v3 追加コスト |
|---|---:|---:|---:|
| `reserve_cv` + `publish_cv_run` | 15.22 ms | 16.08 ms | **+0.86 ms** (+5.6%) |
| `verify_cv_run` | 1.00 ms | 1.96 ms | **+0.96 ms** |

### 6.3 使いづらかった点・誤拒否・改善点

1. **即時修正した誤拒否（`src/kumite/cv_run.py`）**: `publish_cv_run` が `ArtifactContract` で `ArraySchema(finite="all")` を宣言した dense OOF に対しても `valid_masks["oof.npy"]` を自動注入していたため、`verify_cv_run` を `valid_masks=None` で呼ぶと契約不一致で誤拒否された。`finite == "masked"` の場合のみ自動注入するよう 6 行で修正し、回帰テストを追加した。
2. **即時修正した実用上の障壁（`src/kumite/contracts.py`）**: B.3 のトップレベル callable 制約により、設定値や外部入力ファイル（学習ラベル・監査カウント等）を参照する validator / reconciler がクロージャを使えず記述が困難だった。`ValidatorContract` / `ReconcilerContract` に明示的な `settings` + `input_paths` 注入機構を追加することで解消した。
3. **残存する軽微な UX 課題（延期対象・運用許容範囲）**:
   - `ArtifactContract(allow_extra=False)` が必須のため、CV 公開時に `oof.npy` / `test.npy` / `fold_info.json` などの共通ファイルも毎コンペで明記する必要がある。将来的に「標準 CV 成果物プリセット」を helper 化すると記述量をさらに 10〜15 行減らせるが、現時点でも十分に実用的なため §9 基準に従い延期とする。
   - `SourceSpec` に `quality-gates.toml` を含め忘れると予約時エラーになるが、エラーメッセージが明確であり意図通りの安全側挙動である。

---

## 7. Phase C 中に実施した共通基盤の即時修正（§9 基準）

§9「実コンペで必要な検証が合理的な方法で実装できない」「検証失敗・誤拒否の修正」に基づき、以下の最小限 2 件のみを実施した。既存 v1/v2 契約・成果物への破壊的変更はゼロである。

1. **`src/kumite/contracts.py`**
   - 変更内容: `ValidatorContract` / `ReconcilerContract` に `input_paths: Mapping[str, Path]` を追加。内容 SHA-256 によるスナップショット封印と、呼出時の `settings` / `input_paths`（`MappingProxyType`）キーワード自動注入を実装。
   - 回帰テスト: `tests/test_contracts.py::test_validator_and_reconciler_contract_settings_and_input_paths` および `tests/test_quality_gates_v3_pilots.py::test_b3_callable_contract_cross_process_determinism`。
2. **`src/kumite/cv_run.py`**
   - 変更内容: `publish_cv_run` の `valid_masks["oof.npy"]` 自動注入を `getattr(oof_rule, "finite", None) == "masked"` のみに限定。
   - 回帰テスト: `tests/test_cv_run.py::test_publish_cv_run_v3_dense_oof_and_masked_oof_valid_masks`。

---

## 8. 未検証事項・制約の明記

- **実修正前コミットの取得限界**: 5 コンペ中 4 コンペ（`#008`, `#062`, `#057`, `#017`）は履歴上単一コミットで追加されているため、修正前コードそのものは存在せず targeted mutation による再現である（実修正前コミットを直接検証できたのは `#056` のみ）。
- **大規模データ・GPU モデルでの実行時間**: パイロットでは計算コスト制約に従い、軽量モデル・小規模データセット（10〜2,000 行）および 10,000 行ベンチマークで検証した。数 GB 級の事前学習重みや数百万行の `.npy` に対する SHA-256 計算時間はファイルサイズに線形比例するため、大容量資産を扱う実コンペでは `PinnedAsset` / `DerivedAssetStore` のキャッシュ再利用によるハッシュ再計算回避が重要になる。
- **既存コンペの本番移行**: 禁止事項に従い、既存コンペの `quality-gates.toml`・本番コード・保存済み成果物・`templates/competition/quality-gates.toml` (`version = 2`) は一切変更していない。

---

## 9. 正式採用の判断提案と次ステップ

Phase C の全完了条件（5 パイロット全 PASS、v3 追加効果の実証、モック禁止遵守、ポリシー弱体化 CI 統合、コスト実測、`dev check` 全通過）を満たしたため、以下を提案する。

1. **本 Phase C レビュー承認後、新規コンペ向けに Quality Gate v3 を正式採用する**。
2. 承認後の次ステップとして、`templates/competition/quality-gates.toml` の `version = 3` 切替と新規コンペ雛形テストの更新を最小 PR で実施する。
3. 既存 v1/v2 コンペは履歴・成果物の保全を優先してそのまま維持し、再実行・改修を行う場合のみ段階的に v3 へ昇格する。
