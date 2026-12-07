# Quality Gate v3 — Phase C 実コンペパイロット・導入適格性評価レポート

- 対象ブランチ: `codex/quality-gate-v3`（基準コミット: `4f063e9` / Phase B.3 承認済み）
- 機械可読サマリ: `docs/quality-gate-v3-pilot-results.json`
- パイロットテスト・アダプター: `tests/test_quality_gates_v3_pilots.py`, `tests/pilot_adapters_v3.py`
- ポリシー弱体化 CI 検査: `src/kumite/policy_check.py`, `.github/workflows/ci.yml`, `tests/test_policy_check.py`
- 既定テンプレート状態: この Phase C.1 の記録を書いた時点では `version = 2` だった。その後の正式採用で `templates/competition/quality-gates.toml` は `version = 3` に切り替えた。本文中の「この改訂では切り替えない」は C.1 時点の記録である。
- Phase C.1 は証拠の精度と運用契約の訂正である。共通基盤の新機能は追加していない。以下の数値と v2 の位置づけは、この改訂で取り直した実測に置き換える。Phase C 当初の「全パイロットが export と分析再生成を実施した」「v2 は呼び忘れを PASS した」という記述は撤回する。

---

## 1. エグゼクティブサマリと正式採用の可否提案

### 結論（提案）

**新規コンペへの Quality Gate v3 の正式採用を推奨する。テンプレートの `version = 3` への切替は、この改訂の次の人間判断とする。この改訂では切替えない。**

- **Effectiveness（有効性）**: 全 5 パイロットで正常対照の CV は正式公開され、`verify_cv_run` は `semantic_reverified` だった。代表的な追加効果は、各パイロット 1 件を v2 の正式公開経路（`reserve_cv` → `publish_cv_run` → `verify_cv_run`）と v3 の正式公開経路の両方で実行した。5 件とも v2 では公開され、v3 では拒否された。それ以外の障害を v2 の PASS とは記録しない。
- **Usability（使いやすさ）**: Phase C で入れた `settings` / `input_paths` と dense OOF の `valid_masks` 修正は維持する。C.1 のアダプター行数（空行・コメントを除く。`validate_` / `reconcile_` と `*_contract` の合計）は **43〜78 行、平均 65.2 行**。
- **Cost（コスト）**: 10,000 行 `float64` の再測定（ウォームアップ 1 回のあと 5 回の中央値）では、公開が v2 17.73 ms、v3 19.69 ms（+1.96 ms）、再検証が v2 0.85 ms（既定の sealed identity）、v3 2.23 ms（`semantic_reverified`、+1.38 ms）。これは小規模 fixture の結果であり、本番の大容量資産へそのまま当てはめない。

---

## 2. パイロット総合結果表（区分 A / B / C）

> **区分 A（修正前実装）の取得可否に関する明記**
> - **C2 (`#056`)**: 実際の修正前コミット `7642f7c~1:competitions/056-llm-detect-ai-generated-text/src/features.py` を `git show` で取得し、**実修正前コードそのもの**で障害を再現した。
> - **C1 (`#008`, `dcf79cc`) / C3 (`#062`, `a87eea9`) / C4 (`#057`, `e675359`) / C5 (`#017`, `a07a74a`)**: いずれも単一コミットでコンペがリポジトリに投入されており、修正前コミットが履歴上取得できない。そのため「当時の問題を模擬した明示的な targeted mutation」によって区分 A を再現しており、実修正前コードの検証とは明確に区別している。

`現行v2` 列は次の 5 語だけを使う。実測していない結果は書かない。

- 実際に公開された: その障害を v2 の `reserve_cv` / `publish_cv_run` / `verify_cv_run` に通し、run が残った。
- 個別validatorが拒否: コンペ関数、スキーマ、または資産検査が拒否した。v2 正式公開は未実施。
- 共通検査としては強制されていない: v2 の正式公開 API はその検査 ID を要求しない。その省略そのものの v2 公開試験は未実施。
- 未検証: v2 正式公開を実行していない。
- 適用対象外: v2 に対応する契約が無い、または検証対象と処理対象の分離という問いに当てはまらない。

| Pilot | 障害ID | 実際に使用したコンペ関数 | 修正前またはmutation | v2の位置づけ | v3 | 拒否段階 | 正式公開の有無 |
|---|---|---|---|---|---|---|---|
| C1 (#008) | G301 正常対照 (bool unknown mask + holdout + manifest) | `features.make_unknown_mask`, `experiment.validate_unknown`, `experiment.check_saved_unknown`, `experiment.audit`, `experiment.score` | NOT_APPLICABLE | 未検証 | PASS（CV `semantic_reverified`、export `semantic_reverified`、分析 `analysis_reproduced`） | なし | あり (検証済) |
| C1 (#008) | G301 int64 型 unknown mask 混入 | `experiment.validate_unknown`, `experiment.check_saved_unknown` | FAIL (targeted mutation: 素の `.npy` 保存は通過) | 個別validatorが拒否 | REJECTED | CV 公開前 (`ArtifactContract`) | なし |
| C1 (#008) | G301 行数・対応行が異なる unknown mask | `features.make_unknown_mask`, `experiment.validate_unknown` | FAIL (targeted mutation) | 個別validatorが拒否 | REJECTED | CV 公開前 (`ValidatorContract`) | なし |
| C1 (#008) | G303 ホールドアウト証跡改変・欠落・余剰キー | `experiment.audit`, `experiment.score` | FAIL (targeted mutation) | 個別validatorが拒否 | REJECTED | Export 公開前 (`ReconcilerContract` / `ArtifactContract`) | なし |
| C1 (#008) | G303 公開時と再監査時の契約不一致 | `experiment.audit` | FAIL (targeted mutation) | 未検証 | REJECTED | 再監査時 (`verify_export`) | 既存のみ (改変不可) |
| C1 (#008) | G308 誤集計だが `results_sha256` が整合する `AnalysisManifest` | `experiment.audit` | FAIL (targeted mutation) | 未検証 | REJECTED | Manifest 再検証 (`verify_analysis_manifest`) | なし |
| C1 (#008) | **v3追加効果**: `artifact_contract` / `unknown_mask_integrity` / `reconcilers` 省略 | `experiment.validate_unknown`, `experiment.audit` | FAIL | `unknown_mask_integrity` の省略は実際に公開された。`artifact_contract` と reconcilers の省略は共通検査としては強制されていない | REJECTED | CV / Export 公開ゲート | なし（v3）。v2 はマスク不変条件の省略だけ公開 |
| C2 (#056) | G307 正常対照 (NLL キャッシュ生成・ヒット・Export・モデル再ロード一致) | `features.cached_nll`, `data.load_training_table`, `models.SubmissionModel` | NOT_APPLICABLE | 未検証 | PASS（CV と export は `semantic_reverified`。分析再生成は未実施。ヒット時 `call_count == 1`） | なし | あり (検証済) |
| C2 (#056) | G307 同一生成契約での値ファイル (`nll.npy`) 改変 | **実修正前コミット** `7642f7c~1:features.py` vs 現行 `features.cached_nll` | FAIL (**実修正前コードが改変済配列を無検証返却**) | 未検証 | REJECTED | `DerivedAssetStore.get_or_compute` | なし |
| C2 (#056) | G307 生成コード・設定・出力スキーマ変更時の契約不一致 | `features.cached_nll` | FAIL (**実修正前コード**) | 未検証 | REJECTED | `DerivedAssetStore` / `ArtifactContract` | なし |
| C2 (#056) | G307 キャッシュヒット時の上位モデル原本 1 バイト改変 | `features.load_pinned_model` | FAIL (**実修正前コードに原本照合なし**) | 未検証 | REJECTED | `DerivedAssetStore` / `PinnedAsset.verify` | なし |
| C2 (#056) | G307 生成途中の原本変更による公開拒否 | `features.cached_nll` | FAIL (targeted mutation) | 未検証 | REJECTED | `DerivedAssetStore` 公開前 | なし |
| C2 (#056) | G307 未宣言ファイルのモデルロード対象からの隔離 | `features.load_pinned_model` | FAIL (**実修正前コード**) | 未検証 | REJECTED / 隔離 (`stage_pinned_files`) | ステージング境界 | なし |
| C2 (#056) | G304 公式学習データと外部コーパスのラベル・課題番号不一致 | `data.load_training_table` | FAIL (targeted mutation) | 個別validatorが拒否 | REJECTED | 学習データ照合 / `CheckRecorder` | なし |
| C2 (#056) | G306 提出 CSV の行 ID・予測対応変更 & モデル再ロード不一致 | `models.SubmissionModel` | FAIL (targeted mutation) | 個別validatorが拒否 | REJECTED | Export 公開前 (`ValidatorContract`) | なし |
| C2 (#056) | **v3追加効果**: 検証済み世代と別の NLL で学習。ほかに証跡欠落・裸キャッシュ | `features.cached_nll`, `models.SubmissionModel` | FAIL | 別 NLL での学習は実際に公開された。証跡欠落と裸キャッシュは共通検査としては強制されていない | REJECTED | CV 公開ゲート | なし（v3）。v2 は別 NLL の CV だけ公開 |
| C3 (#062) | G302/G304/G306 正常対照 (親→子 `RunStore`・連続学習と resume 一致) | `experiment.model_dependencies`, `model.predict`, `model.fit`, `model.validate_checkpoint` | NOT_APPLICABLE | 未検証 | PASS（CV `semantic_reverified`。export と分析再生成は未実施） | なし | あり (検証済) |
| C3 (#062) | G302 ファイルハッシュ一致だが `ExecutionContract` 不一致の親 run | `experiment.model_dependencies` | FAIL (targeted mutation) | 個別validatorが拒否 | REJECTED | 予約時 (`reserve_cv` / `verify_parent_execution`) | なし |
| C3 (#062) | G302 `dependency_contracts` の欠落 | `experiment.model_dependencies` | FAIL (targeted mutation) | 共通検査としては強制されていない | REJECTED | 予約時 (`reserve_cv`) | なし |
| C3 (#062) | G304/G306 生予測座標への NaN/Inf 注入 (clip/filter 隠蔽の再現と事前拒否) | `model.predict` | FAIL (targeted mutation: clip/filter が NaN を除去し無エラー化) | 個別validatorが拒否 | REJECTED（検査失敗後は `CheckRecorder` が恒久ブロック） | 後処理前検査 + CV 公開ゲート | なし |
| C3 (#062) | G307 チェックポイントの epoch・設定・入力行不一致 | `model.validate_checkpoint` | FAIL (targeted mutation) | 個別validatorが拒否 | REJECTED | resume 前検査 (`validate_checkpoint`) | なし |
| C3 (#062) | **v3追加効果**: `pre_postprocess` 未記録、および検査した配列と違う後処理 | `model.predict` | FAIL | `pre_postprocess` の省略は実際に公開された。親契約の呼び忘れは共通検査としては強制されていない | REJECTED | CV 公開ゲート | なし（v3）。v2 は `pre_postprocess` 省略だけ公開 |
| C4 (#057) | G304/G305/G307 正常対照 (固定資産・重み共有・内容依存 logits 循環逆写像) | `science.Reader.infer`, `science.verify_frozen_weights`, `experiment.verify_comparison_baseline` | NOT_APPLICABLE | 未検証 | PASS（CV `semantic_reverified`。export と分析再生成は未実施） | なし | あり (検証済) |
| C4 (#057) | G307 `tokenizer.json` 固定資産 1 バイト改変 | 実 `PreTrainedTokenizerFast` (`tokenizer.json`) | FAIL (targeted mutation) | 未検証 | REJECTED | ロード前 (`PinnedAsset.verify`) | なし |
| C4 (#057) | G304 入力埋め込み共有切断 & r2 ロード不具合 (`missing_keys` / `tie_word_embeddings`) | `science.verify_frozen_weights` | FAIL (targeted mutation) | 個別validatorが拒否 | REJECTED | モデルロード時 (`verify_frozen_weights` + `CheckRecorder`) | なし |
| C4 (#057) | G302 実 `RunStore` での対照 run 契約不一致 | `experiment.verify_comparison_baseline` | FAIL (targeted mutation) | 個別validatorが拒否 | REJECTED | 予約時 (`reserve_cv` / `verify_parent_execution`) | なし |
| C4 (#057) | G305 循環配置の逆写像向き反転・逆写像省略 (内容依存 logits) | `science.Reader.infer` | FAIL (targeted mutation: 予測順位が不正化) | 個別validatorが拒否 | REJECTED（`cyclic_inverse_mapping`） | CV 公開前 (`CheckRecorder`) | なし |
| C4 (#057) | **v3追加効果**: `model_load` 省略、および検証済み推論と別予測 | `science.verify_frozen_weights`, `science.Reader.infer` | FAIL | `model_load` の省略は実際に公開された。`cyclic_inverse_mapping` の省略は共通検査としては強制されていない | REJECTED | CV 公開ゲート | なし（v3）。v2 は `model_load` 省略だけ公開 |
| C5 (#017) | G304/G306/G301 正常対照 (時系列・リング境界 19/20/21・offline/online 一致・ホールドアウト再構築) | `replay.offline`, `replay.Replay`, `serving.Predictor`, `experiment.score`, `experiment.audit` | NOT_APPLICABLE | 未検証 | PASS（CV と export は `semantic_reverified`。分析再生成は未実施） | なし | あり (検証済) |
| C5 (#017) | G304 ユーザー時刻逆行・不正 `part`/`question_id`・保存状態欠損・ラベル開示順破壊 | `replay.Replay.step`, `replay.Replay.restore`, `serving.Predictor` | FAIL (targeted mutation) | 個別validatorが拒否 | REJECTED | 特徴生成・復元境界 (`Replay` / `ValidatorContract`) | なし |
| C5 (#017) | G304 コンテナ内ラベルリーク (mutation) | `replay.offline`, `replay.Replay.step` | FAIL (targeted mutation) | 個別validatorが拒否 | REJECTED（`execution_path_parity`） | 特徴生成境界 (`CheckRecorder`) | なし |
| C5 (#017) | G301 Notebook 入口 / 推論経路 (`serving.py`) のソース契約漏れ | `notebooks/predict.py`, `serving.py` | FAIL (targeted mutation) | 未検証 | REJECTED | 予約時 (`reserve_cv` 静的 import 矛盾検査) | なし |
| C5 (#017) | 外部評価不能契約 (`external_evaluation="unavailable"` で `uses_holdout=false`) | `quality-gates.toml` | FAIL (targeted mutation) | 適用対象外 | REJECTED | ポリシー読込時 (`parse_gate_policy_bytes`) | なし |
| C5 (#017) | G303 ホールドアウト予測・評価対象・選定証跡の改変 | `experiment.score`, `experiment.audit` | FAIL (targeted mutation) | 個別validatorが拒否 | REJECTED | Export 公開前 (`ReconcilerContract`) | なし |
| C5 (#017) | **v3追加効果**: `execution_path_parity` 省略、および online 特徴と別配列での学習 | `replay.offline`, `serving.Predictor` | FAIL | `execution_path_parity` の省略は実際に公開された。状態契約とホールドアウト欠落は共通検査としては強制されていない | REJECTED | CV 公開ゲート | なし（v3）。v2 はパリティ省略だけ公開 |

---

## 3. 各パイロットの詳細所見（C1〜C5）

### C1: `#008 Microsoft Malware Prediction`（対象: G301, G303, G308）
- **使用実コード**: `features.make_unknown_mask`, `experiment.validate_unknown`, `experiment.check_saved_unknown`, `experiment.audit`, `experiment.score`。
- **検証済み事項**:
  - 正常な `bool` unknown mask の公開と `verify_cv_run(..., require_level="semantic_reverified")` 再検証が PASS。
  - 同 shape の `int64` unknown mask（dtype 不一致）および行数・対応行ずれを `ArraySchema` + `ValidatorContract` で拒否し、失敗後に run が公開されないことを確認。
  - 実 `experiment.audit` / `experiment.score` によるホールドアウト証跡再構築 (`ReconcilerContract`)、部分改変・欠落・余剰キーの拒否、公開時と再監査時の契約不一致拒否を確認。
  - `AnalysisManifest` で実 `experiment.audit` を再実行し `analysis_reproduced` を取得。さらに「誤った集計値に一致する `results_sha256` を持つ不正 manifest」が `verify_analysis_manifest(..., recompute=...)` で確実に拒否されることを実証（ハッシュ一致のみでは不十分で再計算照合が必要という G308 の核心を検証）。
- **検証対象と処理対象**: unknown mask は学習入力とは別の派生キャッシュではない。公開される `unknown.npy` を `ValidatorContract` が保存後に読み直す。派生資産と学習配列の分離という問いには適用対象外。
- **v3 追加効果**: 3 つの省略はいずれも v3 正式公開で拒否された。v2 正式経路で実際に公開されたのは `unknown_mask_integrity` の省略だけである。残り 2 つは v2 の共通検査が要求しないが、その省略の v2 公開試験は未実施。

### C2: `#056 LLM - Detect AI Generated Text`（対象: G307, G304, G306）
- **使用実コード**: 実際の修正前コミット `7642f7c~1:features.py`、現行 `features.cached_nll` / `features.load_pinned_model`、`data.load_training_table`、`models.SubmissionModel`。
- **検証済み事項**:
  - **実修正前コードの直接再現**: `7642f7c~1` の `features.py` を隔離実行し、改変された `nll.npy` が無検証でそのまま返却されること、および `load_pinned_model` が存在しないことを確認。
  - `DerivedAssetStore` + `PinnedAsset` + `stage_pinned_files` による正常キャッシュ生成とヒット（ヒット時に生成関数 `compute_calls == 1` のままで再実行されないこと）。
  - 生成コード・設定・出力スキーマ変更時の契約不一致、同一契約での値ファイル改変、ヒット時の上位モデル原本 1 バイト改変、生成途中の原本改変による公開拒否、未宣言ファイルのステージング隔離を全て実証。
  - 公式学習データと外部コーパスのラベル・課題番号不一致（実 `data.load_training_table`）、提出 CSV の ID/予測対応改変、実 `SubmissionModel` の `joblib.load` 再推論と提出 CSV の parity 検証を確認。
- **検証対象と処理対象**: `reserve_cv` の中で `verify_cached` した世代の `nll.npy` を読み、その配列を `fit_probabilities` と CV に使う。`CheckRecorder` は使用配列をファイルから読み直して照合し、`used_nll_sha256` を証跡に残す。別配列を渡すと公開されない。正常対照のあと `call_count` は 1 のままである。
- **v3 追加効果**: 証跡欠落・裸キャッシュ・別 NLL は v3 で拒否された。v2 正式経路で実際に公開されたのは、正しいキャッシュを使わず別 NLL で組んだ CV である。証跡欠落と裸キャッシュの v2 公開試験は未実施で、v2 の共通公開 API はそれらの検査 ID を要求しない。
- **発見した共通基盤の不具合**: `publish_cv_run` が `ArraySchema(finite="all")` の dense OOF に対しても `valid_masks["oof.npy"]` を自動注入してしまい、`verify_cv_run` が誤拒否する問題を発見・即時修正（§6 参照）。

### C3: `#062 RSNA Pneumonia Detection Challenge`（対象: G302, G304, G306, G307）
- **使用実コード**: `experiment.model_dependencies`, `model.predict`, `model.fit`, `model.validate_checkpoint`（モデルのみ軽量な `_TinyDetector` を使用し、推論・後処理・学習・チェックポイント検証経路と `RunStore` / `verify_parent_execution` は一切モックなし）。
- **検証済み事項**:
  - 実 `RunStore` に親モデル run を正式公開し、実 `experiment.model_dependencies` が返す依存宣言と `dependency_contracts` で子 run を正常公開・`semantic_reverified` 再検証。
  - ファイルハッシュは一致するが `ExecutionContract`（例: `seed` / `training`）が異なる親 run、および `dependency_contracts` 欠落を `reserve_cv` で拒否。
  - 生座標への NaN/Inf 注入時、単純な clip+filter 変異では異常値が隠蔽されて無エラー通過する一方、実 `model.predict` の後処理前検査および v3 `CheckRecorder` 記録により確実に拒否され、一度失敗した recorder では呼出元が例外を握り潰しても公開できないことを確認。
  - `model.validate_checkpoint` による epoch・設定・入力行不一致の拒否、および軽量 `_TinyDetector` での 2 epoch 連続学習と 1+1 epoch checkpoint resume の完全一致（parity）を確認。
- **検証対象と処理対象**: `pre_postprocess` は `post_all` の結果と、CV に渡した後処理配列の一致を見る。配列をずらすと公開されない。
- **v3 追加効果**: 親契約の省略と `pre_postprocess` の未記録は v3 で拒否された。v2 正式経路で実際に公開されたのは `pre_postprocess` を省いた CV である。親契約省略の v2 公開試験は未実施で、v2 の `reserve_cv` はその引数を要求しない。export と分析再生成はこのパイロットでは未実施。

### C4: `#057 Kaggle - LLM Science Exam`（対象: G304, G305, G307, G302）
- **使用実コード**: `science.Reader.infer`, `science.verify_frozen_weights`, `experiment.verify_comparison_baseline`、実 `tokenizers.Tokenizer` + `PreTrainedTokenizerFast` (`tokenizer.json`)、および実モデルと同じ重み共有・encoder-decoder 構造を持つ軽量 `_TinySeq2Seq`（出力 logits はプロンプト中の選択肢テキスト内容に依存）。
- **検証済み事項**:
  - 正常な固定モデル資産 (`PinnedAsset`) と `tokenizer.json` の 1 バイト改変拒否。
  - 実 `science.verify_frozen_weights` による共有埋め込み検証、入力埋め込み共有を切断する targeted mutation の拒否、r2 ロード不具合（`missing_keys` / `tie_word_embeddings=True`）の拒否。
  - 実 `RunStore` + `experiment.verify_comparison_baseline` による対照 run 契約不一致の拒否。
  - 選択肢内容に依存する logits を使った循環配置の逆写像検証（実 `Reader.infer`）。逆写像の向き反転および逆写像省略のいずれでも予測順位が崩れてテストが失敗することを確認。
- **検証対象と処理対象**: `reserve_cv` の中で `Reader.infer` し、`model_load` はその場の推論結果と CV に使う予測の一致を見る。予測をずらすと公開されない。
- **v3 追加効果**: `model_load` と `cyclic_inverse_mapping` の欠落は v3 で拒否された。v2 正式経路で実際に公開されたのは `model_load` を省いた CV である。循環不変条件の省略の v2 公開試験は未実施。export と分析再生成は未実施。

### C5: `#017 Riiid Answer Correctness Prediction`（対象: G304, G306, G301, 外部評価不能契約）
- **使用実コード**: `replay.offline`, `replay.Replay` (`step`, `restore`), `serving.Predictor`, `experiment.score`, `experiment.audit`, `notebooks/predict.py`。
- **検証済み事項**:
  - 正常な時系列・`task_container_id` 処理、リングバッファ容量境界（19, 20, 21 問目の `recent_answered` / `recent_accuracy`）、同一コンテナ内の複数問に対する非リーク性を実 `replay.offline` と実 `replay.Replay.step` の独立実行で完全一致（`atol=0.0`）検証。
  - コンテナ内ラベルリーク mutation が offline/online parity 検証で検出されることを確認。
  - ユーザー単位の時刻逆行、不正な `part` / `question_id` / 保存状態、ラベル開示順の破壊、状態復元時のキー欠落が実 `Replay` / `Predictor` / `ValidatorContract` で拒否されることを確認。
  - `notebooks/predict.py` が import する `serving.py` を `SourceSpec` から漏らした場合、予約時の静的 import 矛盾検査が拒否することを確認。
  - `external_evaluation = "unavailable"` 時に `uses_holdout = false` がポリシー読込で拒否されること、およびホールドアウト予測・評価対象・選定証跡の再構築照合 (`ReconcilerContract`) と改変拒否、実 `serving.Predictor` 再ロード推論を確認。
- **検証対象と処理対象**: `reserve_cv` の中で online 特徴から `booster.predict` する。`serving_state_contract` は学習に使った特徴と online 特徴の一致を見る。別特徴では公開されない。
- **v3 追加効果**: パリティ未実行、状態契約の未記録、ホールドアウト欠落は v3 で拒否された。v2 正式経路で実際に公開されたのは `execution_path_parity` を省いた CV である。状態契約とホールドアウト欠落の v2 公開試験は未実施。分析再生成は未実施。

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
| 検証器が参照する入力と封印設定の対応 | **境界を限定して対応** | `MappingProxyType` は渡す辞書の変更を防ぐだけで、参照先ファイルのバイト列は固定しない。内容 SHA-256 の再採取は `snapshot()` である。公開処理は成果物生成の直前と検証完了の直後に契約指紋を再照合し、`published_contract` の再監査は新しい `snapshot()` を公開時指紋と比較する。単独の `ValidatorContract.__call__` は呼出直前にファイルを再ハッシュしない。ファイル内容と成果物の意味的な不一致は各 validator / reconciler が検出する。公開中の入力改変と、再監査前の入力改変は `tests/test_cv_run.py::test_v3_input_path_drift_rejected_at_publish_and_reaudit` で拒否される。 |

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
  7. 不正な TOML 構文（理由を書いてもバイパスできない）
- **検出・理由・承認は別**: `QUALITY_GATE_WEAKENING_ACK: <対象ファイルの相対パス> | <10文字以上の理由>` は PR 本文または比較範囲のコミットメッセージから読む理由の申告である。パス不一致や理由不足では `reason_declared` にならない。理由が付いても `report.ok` は偽のままで、CLI は終了コード 1 を返し、標準エラーに `human_approval=not_inferred` を出す。ACK の存在を人間が承認したこととしては報告しない。不正 TOML は理由申告の対象にならず、同じく失敗する。
- **人間レビューを強制できるか**: 2026-12-08（JST）に GitHub API で `srndpty/kaggle-kumite` の `main` を確認した。`protected` は false、`protection.enabled` は false、必須ステータスチェックの enforcement は off だった。ブランチ保護でレビューを強制できないため、弱体化を検出したら CI を失敗させる。赤のチェックをマージするかは、この検査の外で人間が決める。
- **実 Actions とローカルの区別**: 上記の CI ステップが実 GitHub Actions 上で成功または失敗した記録は、この改訂時点ではない。`tests/test_policy_check.py::test_ci_bash_snippet_resolves_commits_and_keeps_weakening_red` はローカル bash で `git cat-file` と環境変数展開を確認しただけで、Actions の結果ではない。checkout 定義は `pull_request` のとき `fetch-depth: 0`、検査ステップは `shell: bash` で `"$BASE_SHA"` と `"$HEAD_SHA"` を展開する。
- **正常対照の確認**: 新規コンペの追加、従来 v1/v2 コンペの変更、v3 契約の強化（不変条件追加・フラグ `false -> true`）は、弱体化所見が無いのでこの検査を通過する。これは承認ではなく、検出対象が無かったという結果である。

---

## 6. v3 導入コストの実測結果（§8）

> 行数・時間・メモリ・ベンチマークは 2026-12-08（JST）にこの作業環境で取り直した実測である。Phase C 当初の 1.56 秒や 15.22 ms は、この改訂の数値ではない。流用した既存関数の行数は再計測していないので表から外した。本番コードへ置き換えたときの削減行数は測っていない。

### 6.1 パイロット別の実装・実行コスト（実測値）

行数は `tests/pilot_adapters_v3.py` を AST で関数範囲に切り、空行とコメント行を除いた数である。タスク固有は `validate_` / `reconcile_`、配線は `*_contract`。合計の最小は C4 の 43、最大は C1 の 78、5 件の平均は 65.2。共有ローダ `load_competition_modules` は 35 行で、この平均に含めない。

時間とメモリは各テスト関数について 1 回である。`tracemalloc` は `pytest_runtest_setup` で開始し、`pytest_runtest_teardown` の開始時にピークを読む。プロセス起動時の import は含まない。中央値ではない。

再実行は、同じフックを持つ pytest プラグインを `PYTHONPATH` に置き、`uv run pytest tests/test_quality_gates_v3_pilots.py -p <plugin> -s` とする。プラグインはリポジトリに置いていない。

| Pilot | タスク固有行数 | 配線行数 | 合計 | 経過秒 | ピーク MiB | 代表として v2 で公開し v3 で拒否した障害 |
|---|---:|---:|---:|---:|---:|---|
| C1 (#008) | 43 | 35 | 78 | 7.37 | 63.90 | `unknown_mask_integrity` の省略 |
| C2 (#056) | 51 | 26 | 77 | 3.20 | 5.07 | 検証済み世代と別の NLL で組んだ CV |
| C3 (#062) | 31 | 21 | 52 | 14.72 | 140.11 | `pre_postprocess` の省略 |
| C4 (#057) | 23 | 20 | 43 | 6.34 | 30.10 | `model_load` の省略 |
| C5 (#017) | 50 | 26 | 76 | 12.05 | 42.77 | `execution_path_parity` の省略 |

### 6.2 v2 vs v3 公開・再検証オーバーヘッド（実測マイクロベンチマーク）

条件: このクラウド VM の 1 プロセス。`n_rows = 10,000` の `float64` OOF、2 fold、`test.npy` は 2,000 要素、`fold_info.json` と `submission.csv` を書く。v2 は `version = 2` で `artifact_contract` なし、再検証は既定（sealed identity）。v3 は `version = 3`、`external_evaluation = "kaggle_late"`、`required_invariants = []`、上記 4 ファイルの `ArtifactContract`、再検証は `semantic_reverified`。ウォームアップ 1 回のあと 5 回の中央値。`time.perf_counter`。スクリプトはリポジトリに置いていない。10,000 行の結果を、数百万行や数 GB の資産へ一般化しない。

| 処理 | v2 (中央値) | v3 (中央値) | 差 |
|---|---:|---:|---:|
| `reserve_cv` + `publish_cv_run` | 17.73 ms | 19.69 ms | +1.96 ms |
| `verify_cv_run` | 0.85 ms | 2.23 ms | +1.38 ms |

v3 の再検証は sealed identity より多い作業（スキーマの再検証）を含む。同じ関数名でも同じ保証ではない。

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
   - 変更内容: `ValidatorContract` / `ReconcilerContract` に `input_paths: Mapping[str, Path]` を追加。内容 SHA-256 は `snapshot()` が採取する。呼出時は `settings` / `input_paths` を `MappingProxyType` で渡す。呼出直前の再ハッシュはしない。Phase C.1 ではこの境界を仕様に書き、公開中と再監査前の入力改変をテストした。新しいハッシュ機構は足していない。
   - 回帰テスト: `tests/test_contracts.py::test_validator_and_reconciler_contract_settings_and_input_paths` および `tests/test_quality_gates_v3_pilots.py::test_b3_callable_contract_cross_process_determinism`。
2. **`src/kumite/cv_run.py`**
   - 変更内容: `publish_cv_run` の `valid_masks["oof.npy"]` 自動注入を `getattr(oof_rule, "finite", None) == "masked"` のみに限定。
   - 回帰テスト: `tests/test_cv_run.py::test_publish_cv_run_v3_dense_oof_and_masked_oof_valid_masks`。

---

## 8. 未検証事項・制約の明記

- **実修正前コミットの取得限界**: `#056` だけが `7642f7c~1:features.py` の実修正前コードである。`#008` `dcf79cc`、`#062` `a87eea9`、`#057` `e675359`、`#017` `a07a74a` は単一コミットなので targeted mutation である。この二つは別の結果である。
- **実施しなかった検証**: C3 と C4 の export、C2〜C5 の分析再生成、代表以外の障害の v2 正式公開、実 GitHub Actions 上のポリシー検査。
- **大規模データ**: パイロットは軽量モデルと小さい表、および 10,000 行のベンチマークである。この時間とメモリを本番の大容量資産の所要時間としては使わない。
- **既存コンペ**: 本番コード、`quality-gates.toml`、保存済み成果物、historical verdict、選定、Late スコア、テンプレートの `version = 2` は変更していない。

---

## 9. 正式採用の判断提案と次ステップ

Phase C.1 の 5 指摘は、上の実測とコード確認で対応した。新しい重大な契約違反は見つかっていない。共通基盤の追加開発はここで止める。

1. 新規コンペ向けの Quality Gate v3 を正式採用してよい、という提案は維持する。
2. 次の作業は `templates/competition/quality-gates.toml` を `version = 3` に切り替えることである。この改訂では切り替えない。
3. 既存 v1/v2 コンペの履歴と成果物はそのまま残す。
4. ACK を PR に書いたことは、この採用判断の人間承認ではない。
