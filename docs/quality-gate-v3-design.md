# Quality Gate v3 設計書（Semantic Integrity & Evidence Assurance）

- 対象リポジトリ: `kaggle-kumite`
- 作成ブランチ / 分岐元: `codex/quality-gate-v3`（`origin/main` `19d5b52` 起点）
- ステータス: 新規コンペ向けに正式採用済み。共通基盤の機能開発は終了。`templates/competition/quality-gates.toml` は `version = 3`。既存コンペのポリシーと過去 run は各ディレクトリの契約のまま。

---

## 0. 背景と目的

Quality Gate v1（`4db72a3`・`addd53c`）および v2（`225a5fd`）により、成果物の SHA-256 照合、予約ロックによる排他と原子的公開、ソースの静的 import 監査、`ExecutionContract` と `SelectionPlan` の封印、OOF 再採点による選定、export の証跡照合が共通基盤として確立された。

一方、v2 導入後の `#006`・`#062`・`#017`・`#008`・`#057`・`#056` の実装およびレビュー対応を通じて、ハッシュ整合性だけでは防げない**意味的正当性（Semantic Integrity）**と**証跡保証（Evidence Assurance）**の隙間が繰り返し顕在化した。

1. 成果物ハッシュは一致するが、配列の `dtype`・値域・列スキーマ・ID 順序などの内容契約を満たしていない。
2. 依存 run のファイルハッシュは一致するが、親・対照・提供元 run の `ExecutionContract` の照合を呼び忘れる（`verify_parent_execution` が共通の予約・公開経路から分離している）。
3. 保存証跡（例: `holdout.json`）の一部キーだけを照合し、顧客順・ラベルハッシュ・選定記録ハッシュ等の検証が漏れる。
4. テストが存在しても、実装の重要変換を破壊しても成功してしまう（例: 全件欠損での差分テスト、循環逆写像の向き不感なモック、`verify_parent_execution` をモック化したテスト）。
5. モデルロード直後の重み共有構造、後処理前の非有限座標、逐次推論の因果性、外部コーパスと公式ラベルの一致など、処理境界における意味的不変条件が個別実装頼みになっている。
6. 派生資産・キャッシュ（NLL キャッシュ、学習再開チェックポイント等）の生成契約が弱く、キャッシュヒット時に原本検証が迂回される恐れがある。
7. `report.md` や `knowledge/` の主要な定量集計が、保存成果物から機械的に再照合できない。

Quality Gate v3 は、v1・v2 の保証と過去成果物を一切破壊せず、最小限の追加抽象でこれらを共通基盤・個別コンペ・運用規則へ適切に配置することを目的とする。

---

## 1. 現行基盤の調査結果とコード参照

### 1.1 現行コンペのゲート適用状況（`19d5b52` 時点）

全 76 コンペの内訳は次のとおり。

| 区分 | 件数 | 判定条件 | 代表コンペ |
|---|---:|---|---|
| Legacy | 40 | `quality-gates.toml` なし | `#001`〜`#023` 等 |
| Quality Gate v1 | 27 | `quality-gates.toml` に `version = 1` | `#013`, `#020`, `#025`, `#026`, `#033`, `#051`, `#077`, `#080`, `#082`, `#088` 等 |
| Quality Gate v2 | 9 | `quality-gates.toml` に `version = 2` | `#006`, `#008`, `#009`, `#017`, `#043`, `#056`, `#057`, `#062`, `#068` |

上の内訳は `19d5b52` 時点の調査である。新規コンペの雛形は、その後 `version = 3` に切り替えた。既存コンペのファイルは切り替えていない。

### 1.2 共通モジュールと既存保証の棚卸し

| モジュール / ファイル | 主なシンボル・役割 | 現行の保証範囲 | v3 から見た不足・隙間 |
|---|---|---|---|
| `src/kumite/runs.py` | `RunStore`, `Reservation`, `PublishStateUnknownError`, `CV_EVIDENCE`, `QUALITY_GATE_MARKER` | `O_CREAT \| O_EXCL` 排他ロック、予約トークン検証、同名 `run_id` 再利用拒否、一時ディレクトリからの原子的 rename、ログ更新失敗時のロールバック／`PublishStateUnknownError`、読み込み時 SHA-256 照合、`orphans`/`discard_orphans`、`quality-gates.toml` 存在時の `CV_EVIDENCE` 必須化 | 成果物の内容（スキーマ・dtype・値域）は検査しない。`quality-gates.toml` の存在有無のみを見ており、バージョン別チェックは `quality_gates.py` に閉ざされている |
| `src/kumite/provenance.py` | `file_sha256`, `checked_bytes`, `files_sha256`, `array_sha256`, `code_version`, `peak_memory_mb` | TOCTOU 対策付きの `checked_bytes`、`dtype`・`shape` 込みの `array_sha256`、未コミット差分・未追跡ファイルを含む `code_version` | 外部資産の「取得元ピン留めハッシュ」と「ローカル観測ハッシュ」を区別する概念がない。表・JSON の OS 依存改行（CRLF/LF）事故を防ぐ共通シリアライズ補助がない |
| `src/kumite/source_audit.py` | `verify_local_imports` | `SourceSpec.files` 内の `.py` を AST 解析し、`import_roots` 配下の静的 import 漏れ・`__init__.py` 漏れを拒否 | Python 以外のファイル（`quality-gates.toml`, `data-manifest.json`, `selection-plan.json` 等）の宣言漏れは検出しない（例: `#056` の `train_p6.py` が `data-manifest.json` を `SourceSpec.files` から漏らしている）。動的 import も対象外 |
| `src/kumite/experiments.py` | `ExperimentRecord`, `append_record`, `read_records`, `find_record`, `compare_runs` | `os.replace` + `fsync` による追記確定、末尾改行検査、`competition_id`/`metric`/`greater_is_better`/`data_hash`/`split_version`/`split_hash` 一致のペア比較 | 変更不要（履歴ログ形式の完全互換を維持すべき） |
| `src/kumite/quality_gates.py` | `ExecutionContract`, `SourceSpec`, `SelectionPlan`, `Selection`, `CVStart`, `reserve_cv`, `publish_gated_cv`, `verify_cv_run`, `dense_oof`, `select_runs`, `write_selection`, `verify_selection`, `publish_export`, `verify_export`, `verify_dependencies`, `verify_parent_execution` | v1: `cv_evidence.json`/`export_evidence.json` 封印、学習前後ソース一致、推移的依存ハッシュ照合、循環検出、全候補の OOF 再採点（`abs_tol=1e-12`）、`plan_hash` 照合、export 必須ファイルと `validate_outputs`。<br>v2: `ExecutionContract`（`data_hash` + `training`）と `SelectionPlan.configuration` を必須化、`score_basis="mean_fold"` 対応 | ① `verify_parent_execution` が `reserve_cv`/`publish_gated_cv`/`verify_cv_run` に統合されておらず呼び忘れ可能。<br>② `dense_oof` は `shape` と検証行有限／未検証行 NaN のみ検査し、`dtype`・値域や他成果物（`unknown.npy`, `raw.npy`, `holdout.json` 等）を検査しない。<br>③ `verify_export` はファイルハッシュと CV 依存ハッシュのみ照合し、証跡内容の再構築や検査結果の再検証を行わない。<br>④ 処理境界での意味的不変条件・実行経路パリティ・キャッシュ契約の結果を封印する仕組みがない。<br>⑤ `_requires_execution_contract` は `version in (1, 2)` のみ許可 |
| `src/kumite/cv_run.py` | `Evaluation`, `Trial`, `publish_cv_run` | `dense_oof` を使った標準 CV 公開、`save_query=True` 時の `result.query` 有限性検査 | `gate` 引数が `(source, start, expected_oof_shape)` の 3 要素タプル固定で、v3 の拡張（スキーマ・依存契約・検査レコーダ）を直接渡す口がない（互換維持しつつ別キーワード引数で拡張可能） |
| `src/kumite/crossfit.py` | `Split`, `FoldOutput`, `CrossFitResult`, `folds_to_splits`, `split_roles`, `cross_fit`, `cross_fit_splits`, `mean_rounds` | 分割の空・範囲外・重複・学習検証重複・多重検証を拒否（`#017` で昇順時の隣接比較高速化済み）。fold 出力の形状と有限性を検査 | 既存保証は十分。v3 での改修は不要 |
| `src/kumite/checks.py` | `validate_probabilities`, `validate_regression`, `validate_multilabel_probabilities`, `perturb_targets`, `shift_labels`, `check_label_independence` | 確率・回帰・多ラベル予測の形状/範囲/有限性/和の検証、ラベル非依存性テスト | `dtype` チェックやマスク付き配列・テーブル・JSON の汎用スキーマ検証は持たない |
| `src/kumite/kaggle_notebook.py` | `write_cpu_notebook`, `validate_cpu_notebook` | 非公開・インターネット無効 CPU Notebook の生成と厳密照合、`compile()` 検査 | `dataset_sources` や GPU/script 形式はコンペ側が個別処理（`#056` `export.py`, `#057` `package.py`） |
| `dev.ps1` / `.github/workflows/ci.yml` / `.github/scripts/ci-scope.ps1` / `pyproject.toml` / `.pre-commit-config.yaml` | `dev check` 実行経路 | `uv run ruff check .` → `uv run ruff format --check .` → `uv run pyright`（`src`/`tests` は strict、`competitions` は Unknown 系のみ緩和）→ `uv run pytest tests` → 各コンペ `src/test_*.py` を別プロセス実行。PR の CI は `ci-scope.ps1` で docs / 変更コンペ / full を自動切替（`docs/` 変更は `full` モード扱い） | `dev check` の枠組み自体は v3 テスト実行にそのまま流用可能 |
| 文書・規則 | `AGENTS.md`, `CLAUDE.md`（`@AGENTS.md`）, `docs/agent/experiment-quality-gates.md`, `templates/competition/*`, `knowledge/README.md` | 実験原則、1 変更原則、v1/v2 仕様、知見カード書式 | リポジトリ内に `SKILL.md` は存在しない（未配置を確認済み）。テストの検出能力（異常対照）、キャッシュヒット時の検証、分析 provenance、因果的主張と観測事実の区別に関する明文化規則が不足 |

### 1.3 データ準備マニフェスト・キャッシュ・モデル資産の現行運用

v2 の 9 コンペを横断調査した結果、以下のパターンが個別コンペごとに重複実装されていた。

- **データ準備マニフェスト**: `#006`, `#062`, `#017`, `#008`, `#057` は `outputs/prepared/manifest.json` に原本ハッシュ・生成スクリプトハッシュ・ランタイム版・生成ファイル一覧を書き、`experiment.py` で毎回手書き照合している。`#056` はコミット済みの `data-manifest.json` を `verify_training_files()` で照合している。
- **モデル資産**: `#062` は `WEIGHT_SHA256`（1 ファイル）、`#057` は `EXPECTED_MODEL_HASHES`（5 ファイル）、`#056` は `NLL_FILES`（7 ファイル）＋一時ディレクトリ隔離コピー（`load_pinned_model`）をそれぞれ独自実装している。
- **派生キャッシュ / チェックポイント**: `#056` は `cached_nll` で生成契約・値ハッシュ・原子的置換を独自実装、`#062` は `validate_checkpoint` で再開契約を独自実装している。
- **読み取り専用レビュー監査**: `#062` `audit_review.py`、`#008` `audit_review.py`（`verification.json`）、`#056` `audit.py`（`audit.json`）がいずれも個別実装されている。

### 1.4 既存コンペが依存する互換性契約

- `tests/test_quality_gates.py` および 36 コンペ（v1: 27, v2: 9）が `kumite.quality_gates` の公開 API と `cv_evidence.json`・`export_evidence.json`・`selection.json` の正規 JSON 形式に直接依存している。
- 特に重要な不変制約:
  1. `_read_evidence()` は `cv_evidence.json` / `export_evidence.json` に対して `_json(payload) == _json(document)` の**完全一致**を要求する。v1/v2 の run に対する `document` に新キーを 1 つでも混ぜると、既存の封印済み run がすべて検証失敗になる。
  2. `selection_plan_hash()` は正規 JSON の SHA-256 であり、`test_mean_fold_selection_reuses_verified_fold_scores` で `{"candidates": ["E00", "E01"], "tolerance": 0.0}` に対する完全ハッシュ一致が固定されている。既定値で新キーを追加してはならない。
  3. `RunStore.publish()` は `quality-gates.toml` があるとき `seal[0] == CV_EVIDENCE` を要求する（`outputs/exports` にはマーカーが無いため `EXPORT_EVIDENCE` が通る）。

---

## 2. 過去のレビュー指摘と現行対策の対応表

注記: `#006`（`6cedda1` → `a7622e1`）、`#008`（`dcf79cc` → `cb93d38`）、`#056`（`64d05f4` → `7642f7c` → `31047a6`）は修正前後のコミット差分を直接確認した。`#062`（`a87eea9`）、`#017`（`a07a74a`）、`#057`（`e675359`）はマージ時に 1 コミットへ集約（squash）されているため修正前コミット自体は未取得であり、PR #72/#73/#75 本文・`report.md`・`README.md`・`experiments.jsonl`・現行コードおよびテストから根拠を確認した。

| コンペ | 指摘項目 | 1. 実際に何が問題だったか | 2. 現行の修正内容（コード参照） | 3. 共通基盤で強制可否 | 4. 個別コンペに残す範囲 | 5. AGENTS.md 等規則 | 6. 分類 | 7. ネガティブテスト有無 |
|---|---|---|---|---|---|---|---|---|
| **#006 AMEX** | ホールドアウト証跡の部分検証 | `6cedda1` の `validate()` が `holdout.json` の `"scores"` のみ照合し、同ファイル内の `"rows"`, `"labels"`, `"selection"` を未検証だった | `a7622e1` で `verify_holdout()` を追加し、`holdout.npy` 等から `holdout_evidence()` を全項目再構築して完全一致比較（`src/experiment.py`） | **可（G303）**: 正規 JSON 全体照合を共通化 | 証跡の項目定義（顧客順・ラベル・履歴長区分） | 証跡の部分キー比較禁止 | 潜在的な契約不足 | **有**: `test_verify_holdout_rejects_each_changed_field`（4 項目すべて改変拒否） |
| **#006 AMEX** | 差分特徴のテスト検出能力 | `6cedda1` のテストデータでは `delta_P_2` が全件 `None` になり、符号反転や日付ソート漏れでもテストが通過した。準備マニフェストも `numpy`/`sklearn` 版が欠落 | `a7622e1` で `test_recent_delta_sign_missing_and_shuffled_rows` と `preparation_versions()`（polars/numpy/sklearn）を追加（`src/prepare.py`, `src/test_pipeline.py`） | 特徴計算自体は不可。準備ランタイム記録は **可（G307）** | 差分符号・欠損・行順不変のドメイン検証 | **要（G305）**: 変換の本質を壊すと落ちるテスト要求 | テスト検出能力不足（潜在空洞化） | 差分は正例・境界で網羅（明示的破壊テストはなし）。マニフェスト版欠落は **有**（`test_prepared_rejects_missing_or_different_version`） |
| **#062 RSNA** | 親モデル run の実行契約 | `E01`/`E02` が `E00` の `raw.npy`、`S01` が提供元 run の `raw.npy`・`fold-k.pth` を再利用する際、ファイルハッシュのみで実行契約の照合が抜けていた（PR #72・`report.md` より確認、修正前コミット未取得） | `model_dependencies()` で `verify_parent_execution()` を依存取得前に実行（`src/experiment.py`）。履歴 run は `src/audit_review.py` で再照合 | **可（G302）**: `reserve_cv`/`publish_gated_cv` へ依存契約検証を統合 | どの run がどの期待契約を持つかの定義 | 依存 run はハッシュ＋契約の両方を検証 | 潜在的な契約不足 | **部分的**: `test_candidate_reuse_verifies_contract_before_reading` はあるが `verify_parent_execution` と `RunStore` をモック化しており本番入口を通っていない |
| **#062 RSNA** | 非有限座標の後処理による隠蔽 | `predict()` の `np.clip` と `valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)` により、`NaN` 座標は `False` で黙って除外、`Inf` 座標は画像端へクリップされ異常が隠蔽される構造だった（PR #72 より確認、修正前コミット未取得） | `predict()` で `flip_boxes`/スケール/`clip`/フィルタの前に `np.isfinite(boxes)`, `np.isfinite(scores)`, `[0,1]` 範囲・形状を検査（`src/model.py`）。`validate_prediction_batch` で `(N, 100, 5)`・`dtype` を検証 | **可（G304 / G301）**: 境界不変条件フック＋配列スキーマ契約 | 座標系変換・画像境界・矩形有効性 | フィルタ・クリップ・変換前の異常値検査を必須化 | 実バグになりうる境界防御欠落 | **有**: `test_predict_rejects_invalid_output_before_filtering`, `test_prediction_batch_requires_exact_padding_and_dtype` |
| **#062 RSNA** | チェックポイントの再開契約 | 学習中断再開用チェックポイント `resume-{k}.pth` が異なる学習条件（行・解像度・device・lr 等）や不正 epoch で誤再開される恐れ（PR #72 より確認、修正前コミット未取得） | `fit()` で `contract` 辞書を原子的保存し `validate_checkpoint()` で再開前に照合（`src/model.py`） | **可（G307 / G306）**: 派生/中間資産の契約照合＋連続/再開パリティ | モデル固有の `state_dict` / RNG 復元処理 | 再開可能処理は契約照合と連続学習パリティを要求 | 潜在的な契約不足・防御的改善 | **有**: `test_checkpoint_invalid_epoch`, `test_checkpoint_rejects_different_training_contract`, `test_checkpoint_resume_matches_continuous_training` |
| **#017 Riiid** | 入力ドメイン検証 | 問題メタデータ（`question_id`, `part`）、保存状態 `initial.npz`、オンラインバッチのキー・型・値域の検証が不足（PR #73・`report.md` より確認、修正前コミット未取得） | `question_metadata()`, `Replay.__post_init__()`, `Replay.restore()`, `Replay.step()`, `valid_keys()` で厳格検証（`src/prepare.py`, `src/replay.py`） | 保存資産（`initial.npz`, `questions.npz`）の形状・dtype・値域は **可（G301）** | 問題 ID/part 範囲、コンテナ・ユーザー上限等のドメイン規則 | 外部・保存入力は読込境界でスキーマ検査 | 潜在的な契約不足・防御的改善 | **有**: `test_invalid_metadata_is_rejected`, `test_preparation_rejects_invalid_question_lookup`, `test_duplicate_rows_and_multiple_containers_are_rejected`, `test_recent_ring_survives_checkpoint`（dtype 異常） |
| **#017 Riiid** | 逐次推論の因果性 | 不正な時刻・コンテナ分割バッチを前バッチ正誤反映（`reveal`）後に検証すると状態が破壊される。また `initial.npz` に最終コンテナ ID が無く境界跨ぎの分割を検知できなかった（PR #73・`report.md` より確認、修正前コミット未取得） | `Replay.step()` で時刻単調性・コンテナ非分割を `reveal` 前に検証。`prepare.py` が `container_{role}` を保存（`src/replay.py`, `src/prepare.py`） | 境界不変条件の実行記録・fail-closed は **可（G304）** | コンテナ単位の因果性・状態非破壊ロジック | 時系列/逐次処理では状態更新前検証と例外時状態不変を確認 | 実バグになりうる状態破壊・因果性契約不足 | **有**: `test_bad_timing_rejected_before_revealing_previous_batch`, `test_invalid_previous_labels_leave_state_unchanged`, `test_current_container_labels_do_not_affect_its_features` |
| **#017 Riiid** | offline / online parity | 一括生成（`offline`）と逐次推論（`Replay` / `Predictor`）の二重経路間で、リング境界（20 問）やウォームスタート後に乖離する恐れ（PR #73 より確認、修正前コミット未取得） | `src/serving.py`（`Predictor`）をローカル再生と Notebook で共用。リング境界・ランダムバッチ割当のパリティテストを追加（`src/test_replay.py`） | **可（G306）**: パリティ比較の宣言・許容差・結果封印 | 逐次バッチ生成・ローカル再生ハーネス | 二重実行経路がある場合はパリティ検証を必須化 | 潜在的な契約不足 | パリティ検証は **有**（`test_recent_ring_survives_checkpoint`, `test_random_batch_schedules_match_offline_with_warm_start`）。`serving.Predictor` 自体の単体異常系テストは未整備 |
| **#017 Riiid** | Notebook 入口の封印 | Kaggle 提出入口 `notebooks/predict.py` が export 証跡に含まれず、ローカル再生と別経路になる恐れ（PR #73・`report.md` より確認、修正前コミット未取得） | `publish_export(..., export_files=(... "notebooks/predict.py",))` で封印し、`notebooks/predict.py` が `serving.Predictor` を直接呼ぶ構成に統一（`src/experiment.py`, `notebooks/predict.py`） | **可（G306 / SourceSpec 拡張）**: Code Competition 時の配布入口封印チェック | Notebook 起動引数・Kaggle API 呼び出し | 配布用 Notebook/Script は必ず `export_files` へ含める | 潜在的な契約不足 | **無**: `src/test_replay.py` は `experiment.main()`・`publish_export`・`notebooks/predict.py` を自動テストしていない |
| **#008 Malware** | 未知カテゴリマスクの shape / dtype | `unknown.npy` の `dtype` 未検査（同一 shape でも `int` 配列 `[1, 0]` を渡すと NumPy が boolean mask ではなく fancy indexing として解釈し、誤ったスライスで AUC を黙って算出する危険）（PR #74 より確認、修正前コミット未取得） | `validate_unknown()`（`shape == (count,)` かつ `dtype == np.bool_`）と `check_saved_unknown()` を `audit()`・S00 読込・export 検証に導入（`src/experiment.py`） | **可（G301）**: `ArraySchema` による shape/dtype 強制 | 未知判定の列定義（8 列 / 7 列） | 全保存配列に shape・dtype 契約を必須化 | 重大な潜在バグ（契約不足） | **有**: `test_bad_audit_mask_is_rejected`（int 同 shape、長さ違い、2 次元を拒否） |
| **#008 Malware** | カテゴリ監査証跡 | 版順分割で `AvSigVersion` が全検証行未知になり 8 列マスクが全件 `True` 化。またホールドアウト監査が辞書から再計算されていなかった（PR #74・`report.md` より確認、修正前コミット未取得） | `unknown-without-signature.npy`（7 列）と `holdout-dictionary.json` を追加し、export `validate()` で辞書・両マスク・列別件数・`holdout.json` を全再計算照合（`src/experiment.py`, `src/model.py`） | **可（G303）**: 保存辞書・予測からの全証跡再構築照合 | 7 列除外のドメイン判断・コホート定義 | 特徴の意味的退化（全件 True 等）を EDA/監査で確認 | 意味的分析バグ＋証跡再構築不足 | 正常対照は **有**（`test_forward_version_cohorts_and_dictionary_roundtrip`）。`holdout.json` / `holdout-dictionary.json` 改変の異常対照は **無** |
| **#008 Malware** | 報告書の集計再現（＋再現時のレシピ/ID 結合） | 報告書の 7 列未知コホート表を保存 OOF/F00 から再生成する証跡が不足。また PR #74 レビュー（Codex P1）で `E00` 固定により既存ログ保持のまま再実行できないバグが指摘された | `src/audit_review.py` で履歴成果物から 7 列監査を再生成し `verification.json` を出力。`cb93d38` で `--recipe` と `--attempt` を分離し `E00-r2` 形式で追記可能化 | 集計 provenance は **可（G308）**。レシピ/ID 分離は規則＋テンプレート | 集計クエリ・コホート表 | **要**: レシピと `run_id` の分離、主要集計の機械可読出力 | 再現阻害は **実バグ**、集計は証跡契約不足 | レシピ分離は **有**（`test_reproduction_appends_runs_and_isolates_selection_receipts`）。`audit_review.py` の自動テストは **無** |
| **#057 LLM Science** | モデルロード後の重み共有構造 | `r2` で `tie_word_embeddings=False` 指定時に `encoder/decoder.embed_tokens.weight` が `shared.weight` と切断され **OOF MAP@3 が 0.56667 → 0.34688 へ崩壊**（`experiments.jsonl` に実測記録あり）。再接続後も自動検証が不足していた | `verify_frozen_weights()` を追加し、`loading` 異常、`tie_word_embeddings=False`、`lm_head` 非共有、`encoder/decoder` 共有、`model.safetensors` とのテンソル完全一致を `Reader.__init__` で検査（`src/science.py`） | **可（G304）**: モデルロード境界の必須不変条件フック＋結果封印 | T5 系固有の共有構造・チェックポイントキー名 | 事前学習モデルロード直後の重み整合検査を必須化 | **実バグ**（`r2` で発生）＋境界不変条件不足 | **有**: `test_frozen_weights_reject_disconnected_and_tied_heads`, `test_reader_rejects_embeddings_left_disconnected` |
| **#057 LLM Science** | 固定 revision 資産 | `model.safetensors` 以外の `config.json`・tokenizer 3 ファイルの期待ハッシュ照合、準備ランタイム版記録、export の `asset-provenance.json` / `retrieval.json`（ホールドアウト含む）再計算が不足していた（PR #75・`report.md` より確認、修正前コミット未取得） | `EXPECTED_MODEL_HASHES`（5 ファイル）、`matching_model_hashes()`, `runtime_versions()`, `validate_retrieval()` を追加（`src/science.py`, `src/prepare.py`, `src/experiment.py`） | **可（G307 / G303）**: ピン留め資産バンドル検証＋証跡再構築 | OpenStax コーパスの XML 演習除外ロジック | 推論に使う全設定・トークナイザを revision と SHA-256 で固定 | 潜在的な契約不足 | **有**: `test_expected_model_hashes_cover_every_asset`, `test_retrieval_evidence_checks_holdout_without_rescoring`, `test_kaggle_launcher_verifies_flat_mount` |
| **#057 LLM Science** | 比較元 run の実行契約 | P4 の `E01`〜`E03` が対照 `E00` を `inputs` に含めてペア比較していたが、`E00` の実行契約照合が漏れていた（PR #75・`report.md` より確認、修正前コミット未取得） | `verify_comparison_baseline()` で P4 非 E00 から `verify_parent_execution()` を呼ぶよう修正（`src/experiment.py`） | **可（G302）**: `reserve_cv` 内で全 `inputs` 親の契約を自動照合 | 比較対象 run の指定 | 比較元・対照 run も親依存と同様に契約照合 | 潜在的な契約不足 | **部分的**: `test_p4_compares_only_against_the_baseline_contract` は `verify_parent_execution` をモックし `store=None` を渡している |
| **#057 LLM Science** | 循環配置テスト | 選択肢 5 循環配置の逆写像検証が `Reader.infer()` を通っていなかった（PR #75 より確認）。さらに現行 `test_rotation_average_restores_original_options` でも、`_CycleModel` が `shift * 10 + pos` のみ返すため**逆写像の符号（向き）を間違えても全要素 22.0 で通過する弱点**が残存している（`src/test_science.py`） | `test_rotation_average_restores_original_options` を追加済み（`src/test_science.py`）。ただし向き反転変異に対する検出能力は未解消 | テスト実行基盤・規約で支援（**G305**） | 選択肢テキストに依存したモックによる逆写像テスト | **要（G305）**: 変換の向き反転・省略で必ず落ちるテスト設計 | テスト検出能力不足（現行も一部残存） | 恒等写像との区別は **有**、逆写像の向き誤りに対する異常対照は **無** |
| **#056 Detect AI** | NLL キャッシュの生成契約 | `7642f7c` 以前は本文ハッシュのみでキャッシュ再利用し、生成コード・重みハッシュ・`max_length`・ランタイム版・値ハッシュを照合せず、キャッシュヒット時は重み検証も迂回していた | `7642f7c` で `nll_contract()`, `values_sha256()`, `check_nll_values()`, 原子的置換、ヒット前の `verify_model_dir()`、`nll-cache.json` 成果物保存を追加（`src/features.py`, `src/model.py`, `src/train.py`） | **可（G307）**: `DerivedAssetStore` として完全共通化可能 | NLL 計算関数本体と非負有限スキーマ | 派生キャッシュは生成契約＋ヒット時原本検証を必須化 | 潜在的な契約不足 | **部分的**: `test_cached_nll_reuses_only_the_same_texts_and_contract`, `test_cached_nll_rejects_tampered_or_negative_values` は **有**。キャッシュヒット時の重み改変拒否テストは **無** |
| **#056 Detect AI** | 公式ラベルとの照合 | `7642f7c` 以前は公式 1,378 行の本文存在だけを確認し、外部コーパスとの `generated`・`prompt_id` の一致や同一本文の複数課題割当を検査していなかった | `7642f7c` で `load_training_table()` に課題重複検査と公式 1,378 行のラベル・課題番号完全一致検査を追加（`src/data.py`） | 境界不変条件の記録は **可（G304）** | 外部データ結合時の公式ラベル一致ロジック | 外部データ併用時は公式ラベルとの照合を必須化 | 潜在的な契約不足 | **有**: `test_table_rejects_official_label_or_prompt_that_differs_from_corpus`, `test_table_rejects_one_text_under_two_prompts` |
| **#056 Detect AI** | 原本検証・改行ハッシュバグ | ① `1920fe2` 以前は `table_sha256` が `os.linesep` に依存し Windows/Linux 間で `data_hash` が不一致（**r2 で実際に Kaggle 提出が停止**）。② `7642f7c` 以前は CV 入口で `data-manifest.json` と原本 3 ファイルを照合していなかった（なお現行 `train_p6.py` の `source_spec` は `data-manifest.json` を宣言漏れしている） | `1920fe2` で `lineterminator="\n"` を固定。`7642f7c` で `verify_training_files()` を `load_cv()` に追加し `train.py` の `SourceSpec` に `MANIFEST` を追加（`src/data.py`, `src/train.py`） | **可（G307 / G306）**: 原本マニフェスト検証と OS 非依存シリアライズ規約 | 学習テーブル構築 | 外部・公式原本の期待ハッシュと観測ハッシュを区別し、データハッシュは OS 非依存にする | 改行は **実バグ**、マニフェスト照合は契約不足 | **有**: `test_training_files_must_match_manifest`, `test_table_hash_does_not_depend_on_line_separator` |
| **#056 Detect AI** | モデルロード | `7642f7c` 以前は元ディレクトリから直接 `from_pretrained` し、`safetensors` 限定・隔離コピー・`output_loading_info`・重み共有・`padding_side` の検証が無かった | `7642f7c` で `load_pinned_model()` を追加し、7 ファイル隔離コピー・`use_safetensors=True`・`loading` 検査・`lm_head`/`wte` `data_ptr` 共有・`padding_side == "right"` を強制（`src/features.py`） | 隔離コピーは **可（G307）**、ロード検査枠組は **可（G304）** | GPT-2 固有の重み共有・padding 方向 | 固定資産ディレクトリは許可ファイルのみ隔離してロード | 防御的改善・潜在的な契約不足 | **部分的**: `test_model_dir_must_match_pinned_files` はあるが、`load_pinned_model` の余剰ファイル・重み非共有・loading 警告・`padding_side` 異常テストは **無** |
| **#056 Detect AI** | 提出 CSV の再照合 | `7642f7c` 以前は提出 CSV の ID 順一致と保存モデル再ロードによる再予測照合が無かった。さらに PR #76 Codex P2 で `pd.read_csv` の float64 往復精度を指摘。また `S00` は `E00` との依存契約照合が無いまま記録された | `7642f7c` で `model.joblib` 保存＋`validate_submission()` を追加、`31047a6` で `read_submission()` と 20 万件往復テストを追加（`src/export.py`, `src/test_detect.py`）。`audit.py` + `audit.json` で Kaggle 出力との差（最大 `1e-12`）を記録 | **可（G306 / G301 / G308）**: export 保存/再ロードパリティ＋提出スキーマ＋監査 provenance | 提出列・テスト ID 読込 | export は保存モデル再ロードによる再予測一致を原則必須化 | 潜在的な契約不足（P2 は防御的改善） | **有**: `test_submission_matches_test_ids`（順序逆転・値改変・ハッシュ不一致）, `test_submission_csv_round_trips_exactly` |

---

## 3. v3 で新たに必要となる保証と G301〜G308 の統合方針

G301〜G308 を 8 つの独立モジュールに分割すると、抽象化・学習コスト・ボイラープレートが過剰になる。現行基盤（`quality_gates.py`, `runs.py`, `provenance.py`, `checks.py`）との責務整理を行い、**新規モジュールは 1 つ（`src/kumite/contracts.py`）に集約し、公開経路の強制は既存の `src/kumite/quality_gates.py` へ統合する**。

| 要求 ID | 要求名 | v3 での統合先 | 既存基盤で再利用できる箇所 | v3 で新規に必要となる保証 |
|---|---|---|---|---|
| **G301** | Artifact Schema Contract | `contracts.py`（スキーマ定義・検証）＋ `quality_gates.py`（公開・再検証時強制） | `checks.py` の確率・回帰検証、`dense_oof` の shape/NaN 検査、`provenance.checked_bytes` | ① `dense_oof` に `expected_dtype` と `value_range` を追加。<br>② `ArraySchema`/`TableSchema`/`JsonSchema` を導入し、v3 の CV/export で書き出された**全非証跡成果物**にスキーマまたは証跡照合器を必須化（未宣言ファイル・同 shape 誤 dtype を拒否） |
| **G302** | Semantic Dependency Contract | `quality_gates.py`（`reserve_cv`・`publish_gated_cv`・`verify_cv_run`・`verify_export` に直接統合） | `verify_dependencies`, `verify_parent_execution`, `ExecutionContract` | `inputs` に 1 件以上の親 run が含まれる v3 run では、**参照する全親 run に対する期待 `ExecutionContract` の提示と照合を予約・公開時に自動強制**。期待契約ハッシュを `cv_evidence.json` に封印し、選定・export 検証時にも再照合 |
| **G303** | Evidence Reconciliation | `contracts.py`（`reconcile_json_evidence`）＋ `quality_gates.py`（CV/export 公開時強制） | `_json` 正規化、`checked_bytes`、`_read_evidence` | 保存した JSON 証跡（`holdout.json`, `cohorts.json`, `retrieval.json` 等）を、**ディスクから読み直した原始成果物**から再構築した辞書と**全キー・全要素**で完全照合（部分キー比較を排除）。許容誤差や再計算不能フィールドは契約で明示宣言したパスのみ許可 |
| **G304** | Semantic Invariants | `contracts.py`（`CheckRecorder`, `CheckVerdict`）＋ `quality_gates.py`（`GatePolicy` による必須集合の照合と封印） | `checks.check_label_independence`, `crossfit.split_roles` | 処理境界（`prepare`, `model_load`, `feature_build`, `pre_postprocess`, `export_reload`）での意味的不変条件を `CheckRecorder.record(...)` で実行・記録し、**例外時は即座に中断（fail-closed）**、通過時のみ対象入力・成果物の `subject_hashes` と紐付けて `cv_evidence.json`/`export_evidence.json` に封印。未登録・未実行の必須検査があれば公開を拒否 |
| **G305** | Validation Adequacy | `AGENTS.md` 規約＋ `dev check` 運用＋最小のテスト方針（専用フレームワークは作らない） | `dev.ps1` のコンペ別 pytest 実行、`tests/test_quality_gates.py` の異常対照スタイル | 全面的な mutation testing は導入せず、**各主要契約に対する正常対照＋異常対照（または対象変換を破壊する targeted mutation）を本番入口経由で必須化**。生成側と検証側が同じ誤りを共有する自己参照テストを禁止 |
| **G306** | Execution Path Parity | `contracts.py`（`verify_parity`）＋ `quality_gates.py`（export 再ロードパリティの自動強制、条件付きパリティの封印） | `publish_export(..., validate_outputs=...)`, `kaggle_notebook.validate_cpu_notebook` | 比較対象ラベル・範囲・`rtol`/`atol`/`equal_nan`・最大実測差・両経路の対象ハッシュを明示して照合し、`CheckRecorder` へ記録・封印。モデルと提出 CSV を出力する v3 export では `export_reload` パリティを必須化 |
| **G307** | External & Derived Asset Contract | `contracts.py`（`PinnedAsset`, `stage_pinned_files`, `DerivedAssetContract`, `DerivedAssetStore`） | `provenance.file_sha256`, `provenance.checked_bytes`, `source_audit` | ① 外部資産の「取得元ピン留め期待ハッシュ（`upstream_pinned`）」と「ローカル観測ハッシュ（`local_observed`）」を型・JSON 上で明示分離。<br>② 許可ファイルのみ一時ディレクトリへ隔離コピーしてロードする `stage_pinned_files`。<br>③ 派生資産キャッシュ（NLL・embedding・前処理・チェックポイント等）を入力ハッシュ・上位資産・生成コードファイルハッシュ・設定・ランタイム・出力スキーマ/ハッシュに紐付け、**キャッシュヒット時も上位資産＋契約＋出力ハッシュ＋スキーマを検証**し、契約一致・値不一致は fail-closed |
| **G308** | Analysis Provenance | `contracts.py`（`AnalysisManifest`, `write_analysis_bundle`, `verify_analysis_bundle`）＋ `AGENTS.md` | `RunStore.artifact_path`, `verify_cv_run`, `verify_export` | 報告書・知見カードの主要定量分析を、入力 run ID・成果物 SHA-256・集計コードファイルハッシュ・集計パラメータ・機械可読 JSON 結果・バンドルハッシュへ結び付けて保存・再検証可能化。自然言語の全主張検証は行わず、因果主張と観測事実の区別は `AGENTS.md`・`report.md` テンプレートで規律 |

---

## 4. 既存機能を再利用できる箇所

v3 で作り直さず**そのまま再利用**する既存資産は次のとおり。

- **予約排他・原子的公開・孤児回収**: `RunStore.reserve`, `RunStore.publish`, `RunStore.orphans`, `RunStore.discard_orphans`, `RunStore.artifact_path`, `RunStore.input_hashes`（`src/kumite/runs.py`）
- **ログ追記と評価条件ペア比較**: `ExperimentRecord`, `append_record`, `compare_runs`（`src/kumite/experiments.py`）
- **暗号学的ハッシュと TOCTOU 防御**: `file_sha256`, `checked_bytes`, `files_sha256`, `array_sha256`, `code_version`（`src/kumite/provenance.py`）
- **静的ローカル import 監査**: `verify_local_imports`（`src/kumite/source_audit.py`）
- **クロスフィットと分割妥当性**: `folds_to_splits`, `split_roles`, `cross_fit_splits`（`src/kumite/crossfit.py`）
- **ラベル独立性と基本予測検証**: `check_label_independence`, `shift_labels`, `perturb_targets`, `validate_probabilities`, `validate_regression`, `validate_multilabel_probabilities`（`src/kumite/checks.py`）
- **v2 契約と選定・export 骨格**: `ExecutionContract`, `SourceSpec`, `SelectionPlan`, `selection_plan_hash`, `select_runs`, `write_selection`, `verify_selection`, `verify_dependencies`, `verify_parent_execution`, `publish_export`, `verify_export`（`src/kumite/quality_gates.py`）
- **CI・開発コマンド**: `dev.ps1 check`, `.github/workflows/ci.yml`, `.github/scripts/ci-scope.ps1`

---

## 5. 提案する API と責務分離

### 5.1 責務分離の原則

| 層 | 責務 | 置かないもの |
|---|---|---|
| **共通基盤（`src/kumite/contracts.py`, `quality_gates.py`）** | 契約データ型、スキーマ検証器、依存契約の自動照合、正規 JSON 証跡の完全再照合、検査レコーダと fail-closed 強制、外部/派生資産の隔離・キャッシュ検証、パリティ記録、分析 provenance バンドル、`cv_evidence.json`/`export_evidence.json` への封印と再照合 | 個別コンペのドメイン指標、モデル固有のテンソル名、特徴量生成ロジック、外部データ結合規則 |
| **個別コンペ（`competitions/NNN-<slug>/src/`）** | `quality-gates.toml` のプロファイル宣言、タスク固有のスキーマ指定、処理境界での意味的不変条件関数、公式データ/ラベル整合検査、独立参照指標、本番入口を通る正常・異常対照テスト | `RunStore` 相当の原子的保存、依存契約照合の手書き、キャッシュ契約の毎回再実装、JSON 証跡比較の手書き |
| **開発・レビュー規則（`AGENTS.md`, `templates/`, `docs/agent/`）** | テスト検出能力の基準（G305）、`not_applicable` 理由のレビュー確認、レシピと `run_id` の分離、因果的主張と観測事実の区別、Late 採点・Private 利用制限の遵守 | 機械的に強制可能なハッシュ・スキーマ・依存契約チェックの口頭運用への丸投げ |

### 5.2 新規モジュール `src/kumite/contracts.py` の提案 API

```python
# --- G301: Artifact Schema Contract ---
@dataclass(frozen=True)
class ArraySchema:
    shape: tuple[int | None, ...]  # None は可変軸を明示許可
    dtype: str  # 例: "float64", "float32", "bool", "int8"
    finite: Literal["all", "masked", "allow_nan"] = "all"
    min_value: float | None = None
    max_value: float | None = None
    # finite=="masked" のとき、valid_mask で True は有限・False は NaN を要求
    # （dense_oof の未検証行 NaN 契約と整合）


@dataclass(frozen=True)
class TableSchema:
    columns: tuple[str, ...]  # 厳密な列順と集合
    id_column: str | None = None
    unique_id: bool = True
    expected_ids: Sequence[str] | None = None  # 順序まで完全一致させる場合
    non_null_columns: tuple[str, ...] = ()
    finite_numeric_columns: tuple[str, ...] = ()
    numeric_bounds: Mapping[str, tuple[float | None, float | None]] = field(default_factory=dict)


@dataclass(frozen=True)
class JsonSchema:
    required_keys: tuple[str, ...]
    allowed_keys: tuple[str, ...] | None = None  # 指定時は未知キーを拒否


@dataclass(frozen=True)
class NpzSchema:
    members: Mapping[str, ArraySchema]
    exact_members: bool = True


ArtifactRule = (
    ArraySchema | NpzSchema | TableSchema | JsonSchema | Callable[[Path], Mapping[str, str]]
)
# Callable の場合は検証した対象ハッシュを返す（空は禁止）


@dataclass(frozen=True)
class ArtifactContract:
    """run が書き出す全非証跡成果物に対する内容契約。"""

    rules: Mapping[str, ArtifactRule]
    allow_extra: bool = False  # v3 では既定 False（未宣言成果物を拒否）


def validate_artifact_dir(
    directory: Path,
    contract: ArtifactContract,
    *,
    ignore: frozenset[str] = frozenset(),
    valid_masks: Mapping[str, np.ndarray] | None = None,
) -> dict[str, str]:
    """ディレクトリ内の全成果物を契約照合し、検証済みファイルハッシュ辞書を返す。"""
```

```python
# --- G303: Evidence Reconciliation ---
@dataclass(frozen=True)
class ReconciliationPolicy:
    tolerances: Mapping[str, float] = field(default_factory=dict)  # JSON pointer 風パス -> abs_tol
    unrecomputable: frozenset[str] = frozenset()  # 例: {"compute_sec"}


def reconcile_json_evidence(
    saved_path: Path,
    expected: Mapping[str, object],
    *,
    expected_sha256: str | None = None,
    policy: ReconciliationPolicy = ReconciliationPolicy(),
) -> str:
    """saved_path（必要なら checked_bytes 照合）と expected を全キー再帰比較し、ファイル SHA-256 を返す。
    欠落キー・余剰キー・型不一致・非有限値・許容差超過はすべて ValueError。"""
```

```python
# --- G304 & G306: Semantic Invariants & Execution Path Parity ---
CheckKind = Literal["invariant", "parity", "schema", "asset", "dependency", "evidence"]
Boundary = Literal[
    "prepare",
    "model_load",
    "feature_build",
    "pre_postprocess",
    "cv_publish",
    "export_reload",
    "analysis",
]


@dataclass(frozen=True)
class CheckVerdict:
    name: str
    kind: CheckKind
    boundary: Boundary
    status: Literal["passed", "not_applicable"]
    subject_hashes: dict[str, str]  # passed 時は 1 件以上の SHA-256 を必須化
    details: dict[str, object] = field(default_factory=dict)


class CheckRecorder:
    """検査の実行と結果収集を担う。例外は捕捉して即再送出し、通過時のみ記録する。"""

    def run(
        self,
        name: str,
        *,
        kind: CheckKind,
        boundary: Boundary,
        subject_hashes: Mapping[str, str],
        check: Callable[[], Mapping[str, object] | None],
    ) -> CheckVerdict: ...

    def verify_parity(
        self,
        name: str,
        *,
        boundary: Boundary,
        left_label: str,
        left: np.ndarray | Mapping[str, object],
        right_label: str,
        right: np.ndarray | Mapping[str, object],
        subject_hashes: Mapping[str, str],
        rtol: float = 0.0,
        atol: float = 0.0,
        equal_nan: bool = False,
    ) -> CheckVerdict: ...

    def snapshot(self) -> list[dict[str, object]]: ...
```

```python
# --- G307: External & Derived Asset Contract ---
HashOrigin = Literal["upstream_pinned", "local_observed"]


@dataclass(frozen=True)
class PinnedAsset:
    name: str
    source_url: str
    revision: str
    files: Mapping[str, str]  # 相対 POSIX パス -> 64桁 SHA-256
    hash_origin: HashOrigin


def verify_pinned_asset(
    root: Path,
    asset: PinnedAsset,
    *,
    allow_extra: bool = True,
    recorder: CheckRecorder | None = None,
) -> dict[str, str]: ...


@contextmanager
def stage_pinned_files(
    root: Path, asset: PinnedAsset, *, recorder: CheckRecorder | None = None
) -> Generator[Path]:
    """asset.files に列挙したファイルだけをクリーンな一時ディレクトリへ複写・再照合して渡す。"""


@dataclass(frozen=True)
class DerivedAssetContract:
    name: str
    schema_version: int
    input_hashes: Mapping[str, str]  # 入力テキスト・表等の SHA-256 辞書
    upstream_assets: tuple[PinnedAsset, ...]
    generator: (
        GeneratorSpec  # 既存 SourceSpec を再利用（全関連ファイル SHA-256 + import 監査 + 設定）
    )
    runtime: Mapping[str, str]
    output_contract: ArtifactContract  # allow_extra=False 必須


class DerivedAssetStore:
    def get_or_compute(
        self,
        cache_dir: Path,
        contract: DerivedAssetContract,
        *,
        upstream_roots: Mapping[str, Path],
        compute: Callable[[Path], None],  # 一時ディレクトリへ出力ファイル群を書く
        recorder: CheckRecorder | None = None,
    ) -> tuple[Path, dict[str, object]]:
        """1. 常に upstream_assets を検証する（キャッシュヒットでも省略しない）。
        2. 契約（SourceSpec.snapshot() による生成コード・依存・設定 SHA-256 を含む）を確定する。
        3. ヒット時: 出力ハッシュ不一致は改ざん/破損として即 ValueError（黙って再計算しない）。
           さらに output_contract を検証して返す。
        4. ミス時: compute を一時ディレクトリで実行し、generations/<gen_id>/ へ改名後に
           公開マーカー CURRENT を os.replace で原子的切替する。
        5. run 成果物に保存できる receipt dict（cache_hit, generation, contract_sha256 等）を返す。"""
```

```python
# --- G308: Analysis Provenance ---
@dataclass(frozen=True)
class AnalysisManifest:
    analysis_id: str
    competition_id: str
    input_runs: Mapping[str, Mapping[str, str]]  # cv:/export:run_id -> {artifact_name: sha256}
    code_files: Mapping[str, str]  # repo 相対パス -> sha256
    parameters: Mapping[str, object]
    results: Mapping[str, object]
    external_outputs: Mapping[str, str] = field(default_factory=dict)


def write_analysis_bundle(path: Path, manifest: AnalysisManifest) -> Path: ...


def verify_analysis_bundle(
    path: Path,
    *,
    cv_store: RunStore,
    repo_root: Path,
    export_store: RunStore | None = None,
    external_root: Path | None = None,
) -> AnalysisManifest: ...
```

### 5.3 `src/kumite/quality_gates.py` への統合 API（v1/v2 互換）

```python
@dataclass(frozen=True)
class GatePolicy:
    """quality-gates.toml から読むコンペ単位のポリシー。"""

    version: Literal[1, 2, 3]
    task_family: str | None = None
    uses_external_assets: bool = False
    uses_derived_cache: bool = False
    uses_pretrained_model: bool = False
    has_postprocessing: bool = False
    has_dual_execution_path: bool = False
    uses_holdout: bool = False
    external_evaluation: Literal["kaggle_late", "unavailable"] = "kaggle_late"
    external_evaluation_reason: str = ""
    required_invariants: tuple[str, ...] = ()
    not_applicable: Mapping[str, str] = field(default_factory=dict)  # check_name -> 根拠


def load_gate_policy(store: RunStore) -> GatePolicy | None: ...
```

既存関数への**キーワード専用オプショナル引数追加**（v1・v2 の呼び出しは 1 文字も変えずに動作する）:

1. `dense_oof(..., expected_dtype: str | None = None, value_range: tuple[float | None, float | None] | None = None)`
   - v3 では `expected_dtype` の明示指定を推奨・既定 `"float64"` 検証。`value_range` 指定時は検証行の値域も強制。
2. `reserve_cv(store, run_id, source, inputs, plan=None, *, dependency_contracts: Mapping[str, ExecutionContract] | None = None)`
   - **v3 での自動強制**:
     - `quality-gates.toml` が `source.files` に含まれていることを要求（含まれていなければ `ValueError`）。
     - `inputs` が非空なら、参照された全親 `run_id` が `dependency_contracts` に含まれることを要求し、各親に対して `verify_parent_execution(store, parent, expected)` を**自動実行**。
     - `CVStart` に `recorder: CheckRecorder` と `dependency_contract_hashes: tuple[tuple[str, str], ...]`、`policy_hash: str` を保持して返す（v1/v2 では `None`）。
     - 静的ヒント監査: `source.files` の AST に `transformers`/`timm`/`safetensors` の import があるにもかかわらず `policy.uses_pretrained_model` が `False` かつ `not_applicable` に `"model_load"` の根拠が無い場合は拒否（自己申告の抜け漏れ防止）。
3. `publish_gated_cv(store, reservation, record, write, *, source, before_training, assess, artifact_contract: ArtifactContract | None = None, reconcilers: Mapping[str, Callable[[Path], Mapping[str, object]]] | None = None)`
   - **v3 での自動強制**:
     - 一時ディレクトリへ `write(path)` した直後、`artifact_contract` で**全非証跡成果物**（`oof.npy`, `fold_info.json`, 追加成果物）のスキーマ・dtype・値域をディスクから読み直して検証（未宣言ファイルは拒否）。
     - `reconcilers` が指定された各 JSON 証跡ファイルに対し `reconcile_json_evidence` を実行（ディスク実ファイルと再計算結果を全項目照合）。
     - `before_training.recorder` に記録された `CheckVerdict` 集合が、`GatePolicy` と構造ルールから導出される必須検査集合を満たしていることを照合（未登録・未実行・空 `subject_hashes` は即拒否）。
     - `cv_evidence.json` に `"gate_version": 3` と `"assurance"` ブロック（`policy_hash`, `dependency_contracts`, `artifact_contract`, `checks`）を封印。
4. `publish_cv_run(..., v3: tuple[ArtifactContract, Mapping[str, Callable[[Path], Mapping[str, object]]] | None] | None = None)`
   - `publish_cv_run` 経由のコンペも `publish_gated_cv` の v3 契約をそのまま利用可能にする（既存 `gate=(source, start, shape)` シグネチャは維持）。
5. `verify_cv_run(store, run_id, assess, *, artifact_contract=None, reconcilers=None)`
   - v3 の run を読み取る際、封印済み `assurance` ブロックの改ざん検知に加え、記録された全 `dependency_contracts` の親 run との再照合を自動実行。`artifact_contract` / `reconcilers` が渡されれば保存成果物のスキーマ・証跡も再検証。
6. `publish_export(store, run_id, *, ..., recorder: CheckRecorder | None = None, artifact_contract: ArtifactContract | None = None, reconcilers: Mapping[str, Callable[[Path], Mapping[str, object]]] | None = None)`
   - **v3 での自動強制**:
     - 選定候補がすべて v3 証跡を持つことを確認（混在禁止ポリシーは §7 参照）。
     - `required_outputs` および実際に書き出された全ファイルに対する `artifact_contract` 検証を必須化。
     - `policy.uses_holdout == True` のとき、`holdout` 証跡の `reconcilers` を必須化。
     - 書き出されたファイルにモデル資産と提出ファイル（例: `submission.csv`）が含まれる場合、または `policy.has_dual_execution_path == True` の場合、`recorder` に `export_reload` パリティ検査（および宣言済みパリティ検査）の通過記録を必須化。
     - `export_evidence.json` に `"gate_version": 3` と `"assurance"` を封印。
7. `verify_export(store, run_id, *, artifact_contract=None, reconcilers=None)`
   - v3 の export について、`export_evidence.json` の `assurance` 整合、全候補 CV の依存契約整合、`artifact_contract`/`reconcilers` の再照合を実施。

---

## 6. 必須・条件付き・推奨の区別と適用境界の設計

### 6.1 必須・条件付き・推奨の分類表

| 分類 | 契約・検査項目 | 発動条件 | 未達時の挙動 |
|---|---|---|---|
| **無条件必須（構造的に自動強制）** | v2 契約全体（`ExecutionContract`, `SelectionPlan.configuration`, `SourceSpec` 静的 import 監査） | `version = 3` の全 CV / export | 予約・公開を拒否 |
| **無条件必須（構造的に自動強制）** | `quality-gates.toml` の `SourceSpec.files` 封入 | `version = 3` の全 CV / export | 予約・公開を拒否 |
| **無条件必須（構造的に自動強制）** | G301: `oof.npy` の shape・dtype・有限性・値域検査、および書き出された全非証跡成果物の `ArtifactContract` 照合 | `version = 3` の全 CV / export | 公開を拒否（未宣言ファイルも拒否） |
| **無条件必須（構造的に自動強制）** | G302: `inputs` で参照する全親/対照/提供元 run の `ExecutionContract` 照合と封印 | `inputs` が 1 件以上ある全 v3 CV | 予約・公開・再検証を拒否 |
| **無条件必須（構造的に自動強制）** | G303: 保存 JSON 証跡の完全再構築照合（部分キー比較禁止） | `reconcilers` 対象証跡を持つ全 CV / export | 公開を拒否 |
| **無条件必須（構造的に自動強制）** | G306: export 時のモデル保存→再ロード→再予測パリティ（`export_reload`） | export がモデル成果物と提出ファイルを出力するとき | export 公開を拒否 |
| **条件付き必須（`quality-gates.toml`＋静的整合で強制）** | G304: `model_load` 不変条件（重み共有・loading 情報・safetensors 等） | `uses_pretrained_model = true`（または `transformers`/`timm`/`safetensors` の静的 import 検出時） | CV/export 公開を拒否（適用対象外なら根拠明記が必須） |
| **条件付き必須** | G304: `pre_postprocess` 不変条件（クリップ・フィルタ・NMS 前の非有限値検査） | `has_postprocessing = true` | CV/export 公開を拒否 |
| **条件付き必須** | G304: コンペ固有不変条件（時系列因果性、公式ラベル照合等） | `required_invariants` に列挙された各検査 | CV/export 公開を拒否 |
| **条件付き必須** | G306: 二重実行経路パリティ（offline/online、local/Notebook、連続/再開、cache hit/miss） | `has_dual_execution_path = true` | CV/export 公開を拒否 |
| **条件付き必須** | G307: 外部ピン留め資産検証（`PinnedAsset`＋隔離ロード） | `uses_external_assets = true` または `uses_pretrained_model = true` | 実行前・キャッシュヒット時・公開時に拒否 |
| **条件付き必須** | G307: 派生資産キャッシュ契約（`DerivedAssetStore` 経由＋レシート封印） | `uses_derived_cache = true` | 破損・契約不一致・原本不一致で拒否 |
| **条件付き必須** | G303: 隔離ホールドアウト証跡の完全再構築 | `uses_holdout = true` または `external_evaluation = "unavailable"` | export 公開を拒否 |
| **推奨（運用・レビューで担保）** | G308: 報告書・知見カードの定量分析を `AnalysisManifest` で出力・検証 | P7/P8 のエラー分析・コホート集計・外部出力監査 | `report.md` レビュー時に確認（数値の再現経路を要求） |
| **推奨（PR レビュー・`dev check` で担保）** | G305: 重大不変条件の正常対照＋異常対照（targeted mutation） | v3 コンペの全テストスイート | PR レビューで未充足なら差し戻し |

### 6.2 適用境界の設計詳細（要求 §6 への回答）

1. **v3 コンペの宣言方法**:
   コンペ直下の `quality-gates.toml` に `version = 3` と `[v3]` セクションを記述し、実験前にコミットする。
   ```toml
   version = 3

   [v3]
   task_family = "vision_detection"
   uses_external_assets = true
   uses_pretrained_model = true
   uses_derived_cache = true
   has_postprocessing = true
   has_dual_execution_path = true
   uses_holdout = true
   external_evaluation = "kaggle_late"
   required_invariants = ["dicom_target_consistency", "checkpoint_resume_parity"]

   [v3.not_applicable]
   # 該当しない条件付き項目がある場合のみ、理由を明記する
   ```
2. **必須契約の決定方法（自己申告依存の回避）**:
   必須集合は **(a) 実行時の実データ・実成果物から自動的に導出される構造ルール**（`inputs` 非空なら G302 必須、書き出された全ファイルに G301 必須、モデル＋提出物があれば `export_reload` パリティ必須、`quality-gates.toml` 自身の `SourceSpec` 封入必須）と、**(b) コミット済み `quality-gates.toml` のタスク特性＋静的 import クロスチェック**（`transformers`/`timm`/`safetensors` の import と `uses_pretrained_model` の整合、`kaggle_notebook` / `notebooks/` 存在と `export_files` の整合）の和集合で決まる。
3. **検証器の登録と実行責任**:
   - `reserve_cv` が `CVStart.recorder`（`CheckRecorder`）を生成し、`publish_export` 側も `CheckRecorder` を受け取る（または生成する）。
   - **個別コンペ**が各処理境界（`prepare`, `model_load`, `feature_build`, `pre_postprocess`）で `recorder.run(...)` / `recorder.verify_parity(...)` を呼び出す。
   - **共通基盤**が `reserve_cv` 時の G302 依存契約、`publish_gated_cv` / `publish_export` 時の G301 成果物スキーマ・G303 証跡再構築・必須 `CheckVerdict` 網羅性を実行・強制する。
4. **検証器が未登録・未実行の場合の動作**:
   `publish_gated_cv` / `publish_export` の一時ディレクトリ検証段階で、必須検査名集合と `recorder` の通過済み集合を突合する。1 件でも欠落していれば即座に `ValueError` を送出し、`RunStore.publish` の `tmp.rename(final)` へ到達させない（`experiments.jsonl` 不変、孤児ゼロ）。
5. **実際の成果物・実行契約と検査結果の紐付け**:
   - `CheckRecorder.run()` は非空の `subject_hashes`（各値が 64 桁 16 進 SHA-256）を要求する。空辞書や非ハッシュ文字列は即拒否する。
   - 公開時の G301・G303 はメモリ上の変数ではなく**一時ディレクトリへ書き出した実ファイル**から読み戻して検証し、そのファイル SHA-256 を `cv_evidence.json`/`export_evidence.json` の `artifacts` と一致させる。
   - 依存契約（G302）は `ExecutionContract.snapshot()` の正規 JSON SHA-256 を封印し、親 run の `cv_evidence.json` と直結させる。
6. **キャッシュヒット時の検証**:
   `DerivedAssetStore.get_or_compute()` はヒット判定の前に `verify_pinned_asset` で上位資産を検証し、ヒット後も `meta["contract_sha256"]`・`meta["output_sha256"]`（実ファイルの SHA-256）・`output_schema` の 3 点を照合する。高コストなモデル推論は再実行しない。契約が一致しているのに実ファイルハッシュが異なる場合は破損／改ざんとみなして例外送出する。
7. **検証結果の封印と再照合**:
   `cv_evidence.json` および `export_evidence.json` に `"gate_version": 3` と `"assurance"` を含めて原子的封印する。`verify_cv_run`・`select_runs`・`verify_selection`・`verify_export` はこの構造を検証し、`assurance` の改ざん・欠落を拒否する。
8. **v1・v2 との共存**: §7 で詳述。
9. **外部評価を実施できない場合の扱い**:
   `#017 Riiid` のように公式 API 廃止・ネイティブ拡張非互換で Late 提出不能な場合は、`quality-gates.toml` に `external_evaluation = "unavailable"` と `external_evaluation_reason = "..."`（空文字不可）を明記し、`uses_holdout = true`（隔離ホールドアウト必須）と公式サンプル再生パリティを自動必須化する。証跡には `external_evaluation: "unavailable"` が残り、隠しテスト検証済みと混同しない。
10. **既存コンペの読み取り専用再監査**:
    既存 v1/v2 コンペを書き換えずに監査する際は、`verify_cv_run`・`verify_selection`・`verify_export`（読み取り専用）と `write_analysis_bundle`（出力先は `outputs/review-audit/` 等の別ディレクトリ）を組み合わせる。`experiments.jsonl`・`outputs/runs/`・`outputs/exports/` には一切書き込まない。
11. **エージェントが必須検査を削除して形式的に合格することへの対策**:
    - `quality-gates.toml` は `SourceSpec.files` へ自動必須封入されるため、学習後に項目を削るとソース不一致で選定・export が停止し、学習前に削っても Git 差分に明確に現れる。
    - 構造的必須ルール（G301 全ファイル照合、G302 依存契約、export 再ロードパリティ）は TOML から無効化できない。
    - `not_applicable` は対象項目名と理由文字列の両方を要求し、封印証跡と `report.md` に露出する（未検証を `PASS` 扱いにしない）。
    - `transformers`/`timm`/`safetensors` の静的 import が存在するのに `uses_pretrained_model = false`（かつ `not_applicable` 根拠なし）は共通基盤が自動拒否する。
    - 空実装のダミー検証器（`lambda: None`）は `subject_hashes` 必須化と PR レビューでの異常対照テスト確認（G305）により抑止する。

---

## 7. v1・v2 との互換性設計

### 7.1 バージョン判定と分岐

`quality_gates.py` の `_requires_execution_contract` を `gate_version(store) -> Literal[0, 1, 2, 3]` に一般化する（`0` = マーカー無しの Legacy）。

| 項目 | Legacy (0) | v1 (1) | v2 (2) | v3 (3) |
|---|---|---|---|---|
| `RunStore.publish` の直呼び | 許可 | 拒否（`CV_EVIDENCE` 必須） | 拒否 | 拒否 |
| `ExecutionContract` / `SelectionPlan.configuration` | 任意 | 任意 | 必須 | 必須 |
| `cv_evidence.json` / `export_evidence.json` 形式 | なし | 現行のまま（キー追加なし） | 現行のまま（キー追加なし） | `"gate_version": 3` と `"assurance"` を追加 |
| `selection_plan_hash` 計算 | 変更なし | 変更なし | 変更なし | 変更なし（既存の正規 JSON 維持） |
| 既存コンペの一斉移行 | 不要 | 不要 | 不要 | 新規コンペのみ（パイロット完了後に `templates/` を v3 化） |

### 7.2 異バージョン間の依存・再利用契約

- **v1/v2 コンペでの旧 run 検証・再利用**: `cv_evidence.json` の形式が変わらないため、既存の全 76 コンペのテスト・証跡・`verify_cv_run`・`verify_export` は無変更で 100% 動作する。
- **v3 コンペから v2 親 run への依存**: v2 の `cv_evidence.json` には既に `source.execution` が封印されているため、v3 の G302（`verify_parent_execution` 統合）は v2 親 run をそのまま検証・再利用できる。
- **v3 コンペから Legacy / v1 親 run への依存**: Legacy は `cv_evidence.json` が無く、v1 は `execution` が無いため、v3 からの依存は fail-closed で拒否する（既存仕様どおり、新しい `run_id` で再認証してから依存する）。
- **v3 export の候補**: v3 コンペの `publish_export` は、全候補が `gate_version == 3` の CV 証跡を持つことを要求する（v1/v2 コンペの `publish_export` は従来どおり v1/v2 候補を受け入れる）。

---

## 8. 不正・欠落・例外時の状態遷移（Fail-Closed）

すべての検証失敗・未登録・例外は、**確定点（`RunStore.publish` の `tmp.rename(final)` および `append_record` の `os.replace`）より前**で発生し、確定状態を一切汚さない。

```text
[1. 事前準備・外部/派生資産]
   PinnedAsset 検証 / DerivedAssetStore.get_or_compute
     ├─ ハッシュ不一致 / 余剰ファイル / 契約一致+値破損 / スキーマ違反 / 例外
     │    └─> ValueError 即送出（キャッシュ未更新・学習未開始）
     └─ 正常（ヒット時も原本+契約+値ハッシュ+スキーマ確認済み）
          └─> CheckRecorder に資産検証記録

[2. 予約: reserve_cv]
   GatePolicy 読込 + quality-gates.toml 封入確認 + 静的 import 整合確認
   + inputs 全親の G302 依存契約照合 + RunStore.reserve(run_id) ロック取得
     ├─ いずれか失敗 / 例外
     │    └─> ロック解放・ValueError/FileExistsError 送出（学習未開始・ログ不変）
     └─ 成功
          └─> (reservation, CVStart[recorder, policy_hash, dep_contracts])

[3. 学習・推論実行（処理境界）]
   model_load / feature_build / pre_postprocess で recorder.run(...) / verify_parity(...)
     ├─ 検査失敗 / 検証器内の例外 / subject_hashes 空
     │    └─> 例外を捕捉せず即再送出 -> reserve_cv コンテキスト離脱 -> ロック解放（公開なし）
     └─ 通過
          └─> CheckVerdict を recorder に蓄積

[4. 公開: publish_gated_cv / publish_export]
   一時ディレクトリ .tmp-<run_id>-<hex> へ書込み
   -> G301 全成果物スキーマ検証（ディスクから読戻し）
   -> OOF 再採点（abs_tol=1e-12） / export validate_outputs
   -> G303 全 JSON 証跡の完全再構築照合
   -> G302 依存契約の再照合 + ソース前後一致確認
   -> GatePolicy + 構造ルールに対する必須 CheckVerdict 網羅性確認
     ├─ 1 件でも未登録 / 未実行 / 失敗 / 余剰ファイル / 例外
     │    └─> shutil.rmtree(tmp) -> ロック解放 -> 例外送出（ログ不変・orphans ゼロ）
     └─ 全合格
          └─> cv_evidence.json / export_evidence.json 封印 -> tmp.rename(final)
              -> append_record(os.replace + fsync)
                 ├─ 確定前 I/O 失敗 -> final 削除（ロールバック）
                 ├─ 確定後 I/O 失敗 -> final 保持（確定済み）
                 └─ ログ読込不能     -> PublishStateUnknownError（final 保持・手動回復）
```

---

## 9. 検証が保証することと保証しないこと

### 9.1 v3 が保証すること

- 保存された全非証跡成果物が、宣言した `shape`・`dtype`・有限性・値域・列スキーマ・ID 順序を**ディスク上の実バイト列レベル**で満たしていること（G301）。
- 宣言された依存 run（親・対照・提供元・スタッキング入力）が、ファイルハッシュだけでなく期待した `ExecutionContract` と一致すること、およびその照合が予約・公開・再検証で省略されないこと（G302）。
- 保存 JSON 証跡（ホールドアウト・コホート・検索証跡等）が、保存された原始成果物から再構築した全項目と宣言許容差内で一致すること（G303）。
- `quality-gates.toml` と構造ルールで定めた処理境界の不変条件および実行経路パリティが、実際の対象ハッシュに紐付いて例外なく実行・通過し、その結果が証跡へ封印されていること（G304, G306）。
- 外部資産の取得元ピン留めハッシュとローカル観測ハッシュが混同されず、派生キャッシュはヒット時でも上位原本・生成契約・値ハッシュ・スキーマが照合されていること（G307）。
- `AnalysisManifest` で出力された主要定量集計が、検証済み run 成果物と集計コードから再照合できること（G308）。
- 検証失敗・未登録・検証器例外時に正式な run や export が一切公開されないこと（fail-closed）。

### 9.2 v3 が保証しないこと（限界の明示）

- **コンペ固有ドメインロジックの数学的・統計的正しさの自動証明**: 評価指標の式そのものや特徴量の因果設計が正しいかは共通基盤だけでは証明できない（独立参照実装・ドメインテスト・人間レビューで補う）。
- **未宣言の依存や副作用**: 外部ネットワークアクセス、未宣言のグローバルファイル読込み、意図的に `RunStore` を迂回して作られた提出物は対象外。
- **全面的なコード網羅性・全変異の自動検出**: G305 は targeted mutation / 異常対照の規律であり、任意のコードのバグ不在を形式証明するものではない。
- **自然言語の解釈・因果主張の自動検証**: `report.md` や `knowledge/` の文章表現が因果関係を過剰主張していないかは、人間のレビューと `AGENTS.md` 規則で担保する。
- **配布先の実行環境や Kaggle 隠しテストの分布一致**: 隠しテストへの汎化や外部採点基盤上の挙動は、ローカル検証では保証できない（`#056` の CV→Private 逆転はその実例）。
- **悪意ある特権者による一式改ざん**: コード・`quality-gates.toml`・ログ・証跡を一式置換する攻撃者は脅威モデル外。

---

## 10. パイロットとネガティブテストの計画

パイロットは**既存の修正済みコードと小規模合成 fixture（または保存済み成果物）**のみで行い、大規模な再学習や Kaggle 提出は行わない。全 5 候補で「正常対照（本番入口を通過）」と「過去の指摘に対応する障害注入（異常対照が本番公開経路で拒否）」を実施する。

| パイロット対象 | 検証する v3 契約 | 使用 fixture / 入力 | 具体的な障害注入（異常対照） | 期待される拒否地点 |
|---|---|---|---|---|
| **#008 Malware** | G301 (`ArraySchema`), G303 (`reconcile_json_evidence`), G308 (`AnalysisManifest`) | `test_pipeline.py` の `make_archive` 合成 ZIP（1,200 行）＋小規模 CV/export | ① `unknown.npy` を同 shape の `int64` 配列（`[0, 1, ...]`）で書き出す。<br>② `holdout.json` の `"categorical"` や `"audit_without_signature"` だけ 1 項目改変／欠落させる。<br>③ `AnalysisManifest` の入力 OOF 改変または集計コード改変 | ① `publish_gated_cv`（G301 dtype 違反）<br>② `publish_export`（G303 全項目不一致）<br>③ `verify_analysis_bundle` |
| **#017 Riiid** | G304（時系列因果性）, G306（offline/online パリティ）, Notebook 入口封印 | `test_replay.py` 合成イベント＋小規模合成 export パイプライン | ① 現コンテナのラベルを特徴生成へ混入（または時刻逆転バッチを `reveal` 後に検証する変異）。<br>② リング境界（20 問）の更新または `container_{role}` 保存を省略し offline/online を乖離させる。<br>③ `notebooks/predict.py` を `export_files` から除外 | ① `CheckRecorder`（`feature_build` / `causal_replay` 失敗で公開中止）<br>② `verify_parity`（G306 失敗で公開中止）<br>③ `publish_export` 入口チェック |
| **#062 RSNA** | G302（依存契約統合）, G304（後処理前非有限値）, G307/G306（チェックポイント契約・再開パリティ） | 合成 DICOM ZIP（`test_pipeline.py`）＋軽量ダミー検出器（CPU、数秒）＋実際の `RunStore`/`reserve_cv` | ① `E00` を別 `ExecutionContract`（例: `lr` や `pretrained` 違い）で公開し、`E01` が同じ `raw.npy` ハッシュのまま依存宣言（モック無しで本番 `reserve_cv` 経由）。<br>② `predict()` 内の非有限座標チェックをバイパスし、`NaN`/`Inf` 矩形を `np.clip` へ流す。<br>③ 再開チェックポイントの `contract["lr"]` を改変 | ① `reserve_cv`（G302 依存契約不一致で学習未開始）<br>② `CheckRecorder`（`pre_postprocess` 違反で公開中止）<br>③ `DerivedAssetStore` / チェックポイント検証 |
| **#057 LLM Science** | G307（外部ピン留め資産）, G304（モデルロード重み共有）, G302（P4 対照 run 契約）, G305（循環配置テストの検出力修正） | `_TinyModel` + `safetensors` fixture + 小規模 `RunStore` | ① `model.safetensors` は正常のまま `tokenizer.json` だけ 1 バイト改変。<br>② `set_input_embeddings` を省略（`r2` バグ再現）または `lm_head` を共有化。<br>③ P4 `E01` が別契約の `E00` を対照に指定（実 `RunStore` 経由）。<br>④ 選択肢テキスト依存のモックに改めた上で、循環逆写像の向きを `(i - shift) % 5` へ反転 | ① `verify_pinned_asset`（G307）<br>② `CheckRecorder`（`model_load` 失敗で公開中止）<br>③ `reserve_cv`（G302）<br>④ 循環配置テストが確実に失敗すること（G305） |
| **#056 Detect AI** | G307（派生 NLL キャッシュ、ヒット時原本検証）, G304（公式ラベル照合、隔離ロード）, G306（export 再ロードパリティ） | 合成 2 課題テーブル＋`_tiny_lm` / 小規模固定ファイル群＋実 `RunStore` | ① NLL キャッシュの生成コード（`features.py`）または `max_length` を変更（キャッシュミス再計算）。<br>② 契約一致のまま `nll.npy` を 1 要素改変（fail-closed 拒否）。<br>③ キャッシュヒット状態で `model_dir` の重みファイルを 1 バイト改変（ヒットでも拒否）。<br>④ `model_dir` に未宣言の `pytorch_model.bin` を混入（`stage_pinned_files` 隔離検証）。<br>⑤ 外部コーパスの公式行ラベル改変、および `submission.csv` の 1 行予測改変 | ① 再計算＋新レシート封印<br>② `DerivedAssetStore` 改ざん拒否<br>③ `DerivedAssetStore` ヒット時原本検証で拒否<br>④ 隔離コピーにより影響遮断<br>⑤ `prepare` / `publish_export` で拒否 |

**共通基盤単体・結合テスト（`tests/test_contracts.py`, `tests/test_quality_gates.py`）の必須ケース**:
- v1・v2 既存テスト全件の無変更通過
- 同一 shape・誤 dtype（`int64` vs `bool`, `float32` vs `float64`）・値域外の拒否
- ハッシュ整合・実行契約不一致の依存 run が `reserve_cv`・`publish_gated_cv`・`verify_cv_run` の全経路で拒否されること
- 保存証跡の 1 キー欠落・1 キー改変・余剰キー追加の拒否
- 必須検証の未登録・未実行・空 `subject_hashes`・検証器内例外で正式 run / export が公開されず、`experiments.jsonl` と `orphans()` が空のままであること
- 後処理で隠蔽される `NaN`/`Inf` が `pre_postprocess` 境界検査で捕捉されること
- 派生キャッシュの契約不一致・値改ざん・ヒット時原本改変の拒否
- `quality-gates.toml` の `SourceSpec` 宣言漏れ・`transformers` 静的 import 時の設定不整合の拒否

---

## 11. 実装コスト・実行コスト・保守負担

※ カレンダー期間は用いず、技術的変更規模・侵襲度・計算コスト・保守観点で評価する。

### 11.1 実装コスト（変更範囲と侵襲度）

- **新規ファイル**: `src/kumite/contracts.py`（約 300〜450 行想定、標準ライブラリ＋`numpy` のみ依存。`pandas`/`polars`/`torch` 等への依存は持たせないことで `pyproject.toml` の基本依存を膨らませない）。
- **既存修正**:
  - `src/kumite/quality_gates.py`: `GatePolicy` 読込、v3 分岐（`reserve_cv`, `publish_gated_cv`, `verify_cv_run`, `publish_export`, `verify_export`, `dense_oof` 拡張）。既存 526 行に対し +150〜220 行程度の増分。
  - `src/kumite/cv_run.py`: `publish_cv_run` に v3 キーワード引数追加（+15〜25 行）。
  - `src/kumite/runs.py`: 最小限の修正（ゲート有効コンペの CV / export に対し、`kumite.quality_gates` 以外からの `RunStore.publish` 直接呼び出しを拒否）。
  - `tests/test_contracts.py`（新規）＋ `tests/test_quality_gates.py`（v3 ケース追記）。
  - 文書更新: `docs/agent/experiment-quality-gates.md`, `AGENTS.md`, パイロット完了後に `templates/competition/quality-gates.toml` と `templates/competition/report.md`。
- **依存関係・リスク**: 外部パッケージ追加ゼロ。最大の技術リスクは v1/v2 の正規 JSON ハッシュ互換を壊すことだが、v3 フィールドを `version == 3` 専用に隔離し既存テスト全件で回帰検証することで完全に局所化できる。

### 11.2 実行コスト（新規コンペでのランタイム負荷）

- **G301（成果物スキーマ）**: 保存対象ファイルは `RunStore.publish` が元々 SHA-256 計算で全バイト走査しているため、`oof.npy` やマスク配列の `shape`/`dtype`/有限性検査の追加負荷は数ミリ秒〜数十ミリ秒。大規模配列（数千万行）では `mmap_mode="r"` またはチャンク検査を許容しメモリ増を抑える。
- **G302（依存契約）**: 親 `cv_evidence.json`（数 KB）の JSON 比較のみで数ミリ秒。
- **G303（証跡再構築）**: `holdout.json` や `cohorts.json` の再計算は推論ではなく集計のみであり、数ミリ秒〜数秒。
- **G307（キャッシュヒット時原本検証）**: 大容量重み（例: 300 MB〜1 GB の `model.safetensors`）の SHA-256 は NVMe/SSD 上で 0.3〜1.5 秒程度であり、数十分かかるモデル推論の再実行（`#056` で 2,439〜4,156 秒）と比べ桁違いに軽い。なお同一プロセス内で複数回呼ばれる場合でも、予約単位で 1 回検証すれば十分。
- **G305（テスト実行時間）**: 合成 fixture を使うため、`dev check` への増分は 1 コンペあたり数秒以内。

### 11.3 保守負担と新規コンペでの実装負担

- これまで各コンペ（`#006`, `#062`, `#017`, `#008`, `#057`, `#056`）が毎回 50〜150 行ずつ手書きしていた「マニフェスト照合」「キャッシュ契約」「隔離モデルロード」「ホールドアウト全項目照合」「親契約照合の呼び出し」「分析監査バンドル」が共通 API 呼び出しへ置き換わるため、**新規コンペあたりのコード量とレビュー手戻りはむしろ減少する**。
- `contracts.py` が `numpy` のみに依存しフレームワーク固有コードを持たないため、PyTorch / LightGBM / Polars / Transformers のアップデートに伴う保守負担が共通基盤へ波及しない。

---

## 12. AGENTS.md 等へ追加する規則案

Phase B 完了時に `AGENTS.md`（および `docs/agent/experiment-quality-gates.md`, `templates/competition/report.md`）へ反映する規則案は次のとおり。

### 12.1 `AGENTS.md`「実験の原則」への追記案

```markdown
- Quality Gate v3 コンペでは、`quality-gates.toml` にタスク特性と必須不変条件を学習前に宣言し、`SourceSpec.files` に含める。適用対象外の項目は省略せず、`[v3.not_applicable]` に根拠を明記する（未検証を PASS として扱わない）
- 依存 run（親モデル・対照 run・スタッキング入力・チェックポイント提供元）を使う場合は、ハッシュだけでなく期待する `ExecutionContract` を `reserve_cv` に渡して照合する
- 外部原本は取得元で固定した期待ハッシュ（`upstream_pinned`）とローカル観測ハッシュ（`local_observed`）を区別して記録する。派生キャッシュ（NLL・埋め込み・前処理等）は生成契約に紐付け、キャッシュヒット時にも上位資産・契約・出力ハッシュ・スキーマを照合する
- 異常値（NaN/Inf・範囲外）はクリップ・フィルタ・後処理で隠蔽される前の境界で検査する。事前学習モデルのロード直後に重みの過不足と共有構造を検査する
- レシピ名と保存用 `run_id` を分離し（例: `--recipe E00 --attempt r2`）、既存 `experiments.jsonl` を書き換えずに再実行できる入口を維持する
- 重大な不変条件・スキーマ・依存契約・証跡照合には、正常対照と違反を再現する異常対照（または対象変換を壊す targeted mutation）を、可能な限り本番入口を通して用意する。生成側と同じ誤りを共有する自己参照テストを書かない
- 報告書・知見カードの主要な定量集計は、入力 run・成果物ハッシュ・集計コードに紐付いた機械可読 JSON（`AnalysisManifest`）から再現できるようにする。観測した数値差と未検証の因果推論を明確に区別し、切り分けていない要因を原因と断定しない
- 外部評価（Late Submission）が API 仕様や実行環境制約で実施不能な場合は、その事実と理由を `quality-gates.toml` と報告書に明記し、隔離ホールドアウトとローカルサンプル再生で代替評価する（隠しテスト検証済みと混同しない）
```

### 12.2 `templates/competition/report.md` への追記案

- 「結果」セクションに「外部評価の実施可否（実施済み / 実施不能と理由）」と「主要集計の再現証跡（`AnalysisManifest` パス）」の記入欄を追加。
- 「既知の問題・未検証の事項」に「`[v3.not_applicable]` の項目と根拠」「観測事実と未切り分けの因果候補の区別」を明示。

---

## 13. 確定済みの設計判断事項（D1〜D6）と追加要求（A〜F）の反映

Phase A レビューで確定した判断事項 D1〜D6 と追加要求 A〜F は、Phase B 実装に次のとおり反映済みである。

| # | 確定判断 / 追加要求 | Phase B 実装での反映内容 |
|---|---|---|
| **D1** | `TableSchema` は新規依存なし（CSV + NumPy）。未対応形式は無検証 PASS 不可 | `contracts.py` の `TableSchema` は `.csv` を標準ライブラリで厳密検証し、`.parquet` 等は `custom_validator` 未指定時に `ValueError` で拒否。 |
| **D2** | `DerivedAssetContract` はファイル SHA-256 方式で既存 `SourceSpec`・`provenance` を再利用 | `DerivedAssetContract.generator` が `GeneratorSpec` プロトコル経由で `SourceSpec` を直接受け取り、全関連ファイル SHA-256・`verify_local_imports`・実効設定を契約化（`inspect.getsource` 不使用）。 |
| **D3** | `templates/competition/quality-gates.toml` の切替は Phase C パイロット完了後 | Phase B では `templates/competition/quality-gates.toml` を `version = 2` のまま維持。 |
| **D4** | パイロットテストは `tests/test_quality_gates_v3_pilots.py` に集約、個別アルゴリズムテストは各コンペに残す | 既存コンペの本番コード・テストは無変更のまま維持し、Phase C で `tests/test_quality_gates_v3_pilots.py` を追加する構成を確定。 |
| **D5** | `ArtifactContract.allow_extra=False` 既定。未宣言・ネスト・危険パスを拒否し、基盤管理ファイルは明示例外管理 | `validate_artifact_dir` が `os.walk(followlinks=False)` で再帰走査し、シンボリックリンク・未宣言ファイル・未宣言ネストディレクトリ・危険パスを拒否。`managed_files` で `cv_evidence.json` / `export_evidence.json` / `selection.json` を明示管理。 |
| **D6** | 軽量 `AnalysisManifest` の Git 管理を承認（大容量配列は管理外） | `AnalysisManifest` は軽量 JSON 集計結果と `results_sha256`、および Git 管理外出力の `external_outputs` ハッシュを分離追跡。 |
| **A** | 静的 import 解析の保証範囲の明示と誤拒否回避 | `source_audit.imported_top_level_modules` は `if TYPE_CHECKING:` を除外し、明白な矛盾検出の補助機構であり不在証明ではないことを仕様・docstring に明記。 |
| **B** | 検査対象と検査証跡の実結合 | `RecorderBinding` で run/scope/予約/ソース/入力契約を固定。`subject_paths` の検査前後・公開時再ハッシュ、公開成果物ハッシュとの一致強制、`export_reload`・`model_load` の必須対象アンカーを実装。 |
| **C** | 検査失敗の永続性と公開拒否 | `CheckRecorder` の `_failures` は追記専用で、例外捕捉・重複 ID 上書き・別 run recorder 流用・構造的必須検査の免除・空検査集合をすべて拒否。 |
| **D** | 再検証の保証レベル 3 区分 | `VerificationReport`・`audit_cv_run`・`audit_export`・`require_level` により `sealed_identity` / `semantic_reverified` / `reproduced_from_inputs` を明示区別。 |
| **E** | 派生資産の原子的公開 | `DerivedAssetStore` に不変世代ディレクトリ `generations/<gen_id>/` + `CURRENT` の `os.replace` 原子的切替 + `.lock` 排他（既定 `lock_timeout_sec=0.0` で同時生成を明示拒否、`>0` で待機後ヒット再利用）を実装。 |
| **F** | v3 契約の降格・弱体化対策 | 既存 v3 run 保有コンペでの旧バージョン降格をランタイム拒否し、設定差分監査用 `audit_policy_transition` / `assert_no_policy_weakening` を追加。 |

---

## 14. Phase B.2 レビュー対応による契約強化（P1-1〜P1-4, P2-1〜P2-7）

Phase B 実装のコードレビュー指摘を受け、以下を既存設計の枠組み内で補強した（v1/v2 の証跡形式・`selection_plan_hash` は非変更）。

- **P1-1（必須検査の種類・境界・実行方式強制）**: `CheckRequirement` により各標準必須検査の `allowed_kinds`・`allowed_boundaries`・`require_parity_method`・`require_asset_anchor` を定義。`CheckRecorder.run(..., kind="parity")` および `run("export_reload", ...)` と構造的必須検査 ID 衝突・重複証跡を拒否し、`verify_parity` 経由の `execution_mode="parity"` と比較実体ハッシュ（`left_sha256` / `right_sha256`）を封印。任意 validator のドメイン正当性や申告境界の実時系列自体は自動証明しない範囲として明記。
- **P1-2（公開時と再監査時の意味的契約結合）**: `ArtifactContract`・各 Schema・`ValidatorContract`・`ReconcilerContract`・`ReconciliationPolicy`・`valid_masks` に決定的な正規表現と SHA-256 指紋を定義し v3 `assurance` へ封印。再監査の既定（`audit_mode="published_contract"`）で同一契約を要求し、別契約による追加監査（`audit_mode="custom_audit"` -> `level="custom_audited"`）と明確に区別。`semantic_reverified` でも未再実行の `model_load`・`pre_postprocess`・パリティ等を `unverified_aspects` に明示。
- **P1-3（予約〜公開・export のバージョン固定と低レベル迂回防止）**: `quality-gates.toml` を単一読み込みして解析バイト列と `policy_hash` を一致させ、`publish_gated_cv` のバージョン別分岐・書込み前に予約時と公開時のバージョン／ポリシー一致を強制（最初の v3 予約後の降格・削除や v2->v3 切替も即拒否）。`publish_export` も開始時・検証後・封印直前でポリシー照合。さらに `RunStore.publish` でゲート有効コンペの CV / export に対する `kumite.quality_gates` 外からの直接公開を拒否。
- **P1-4 / P2-4（明示的な成果物役割宣言とホールドアウト・モデル再ロード契約）**: `ArtifactContract.roles`（`oof`, `model`, `submission`, `holdout_prediction`, `holdout_evidence`, `other`）を追加。`uses_holdout=true`（`external_evaluation="unavailable"` の代替評価を含む）では `holdout_prediction` と `holdout_evidence` の存在および全 `holdout_evidence` の再構築照合を必須化。`export_reload` は `"model"` 役割宣言により JSON / NumPy / 独自形式のモデルにも適用し、拡張子判定は補助矛盾検出として維持。保存済みモデルを持たない Notebook 全量学習経路は `has_dual_execution_path = true`（`execution_path_parity`）＋`export_files` 封印を適用契約とする。
- **P2-1 / P2-2（派生資産契約への出力スキーマ封入と生成中変更拒否）**: `DerivedAssetContract.snapshot()` に `output_contract` 全体（スキーマ＋`ValidatorContract`）を含め、`DerivedAssetStore.get_or_compute` がロック取得後および生成完了後・`CURRENT` 更新直前に上位原本と生成契約を再照合（異常時は新世代を公開せず既存正常世代を保護）。
- **P2-3（分析 manifest の同一性検証と再生成の区別）**: `audit_analysis_bundle`（および `verify_analysis_bundle(..., recompute=...)`）を追加し、`analysis_identity` と `analysis_reproduced` を明示区別。誤った `results` に整合する `results_sha256` が付いたケースを `recompute` 経由で拒否。
- **P2-5 / P2-7（厳密な整数・複素数・未対応 dtype 比較）**: `verify_parity` は `bool`・符号付き/符号なし整数・固定長文字列を既定で厳密比較（`int64`/`uint64` の `2^53` 超 1 差を検出）、`complex` は複素絶対値誤差を算出、未対応 dtype（`object` 等）を明示拒否。`_compare_evidence`（および `_compare_mapping_parity`）も整数を float へ丸めず厳密比較し、`int` vs `float` 混同は既定拒否（`allow_int_float=True` 指定時も有理数 `Fraction` で厳密比較）。
- **P2-6（適用対象フラグと適用除外の矛盾拒否・未知 ID 拒否）**: `[v3]` の `true` フラグに対応する検査の `[v3.not_applicable]` 指定、および未知の検査 ID を `load_gate_policy` で拒否。`audit_policy_transition` / `assert_no_policy_weakening` の CI または必須 PR レビュー手順への組み込みは Phase C 完了条件へ追加。

---

## 15. Phase B.3 最終契約修正・機能凍結（P1-1, P1-2, P2-1, P2-2）

共通基盤の機能追加を凍結し、Phase B.2 で導入した契約指紋と保証レベルの残存 4 点を最小変更で修正した。

- **P1-1（カスタム validator・reconciler の実効契約）**: `ValidatorContract` / `ReconcilerContract` から呼び出し側自己申告 `source_sha256` と不安定な `co_code`/`repr(co_consts)`/`repr(closure)` ベース指紋（`_describe_callable_contract`）を廃止し、既存の `SourceSpec`（`GeneratorSpec`）を再利用して共通基盤側で指紋を計算・検証する構成に統一。正式契約に使用できる callable を「`source` のハッシュ対象ファイル内で定義されたクロージャなしモジュールトップレベル関数」に限定し、定義ファイル・依存ソース（静的ローカル import 監査付き）・関数定義ソーステキスト・JSON 正規化可能なデフォルト引数（`__defaults__` / `__kwdefaults__`）・`settings` からプロセス間決定的な指紋を生成する。追跡不能な動的 callable（lambda・ローカル関数・クロージャ・callable instance・`partial`・未ラップ関数）は正式契約（v3 公開・`DerivedAssetContract`・`published_contract` 再監査）で拒否し、`custom_audit` 等の非正式用途に限定する。環境変数・非宣言グローバル状態・外部副作用は意図的に自動追跡対象外とし、誤った保証を記録しない。
- **P1-2（公開処理・再監査処理中の意味的契約変更防止）**: `publish_gated_cv`・`publish_export` で開始時に採取した `ArtifactContract`（`rules`/`roles`/`ValidatorContract.settings`）・`valid_masks`（配列要素含む）・`reconcilers`・`ReconcilerContract.settings`・`ReconciliationPolicy`（`tolerances`/`unrecomputable`）の指紋一式を、成果物生成直後・検証完了直後・封印直前の各時点で再照合し、途中改変があれば公開を中止する。`audit_cv_run`・`audit_export`（`audit_mode="published_contract"`）でも検証実行前後の双方で契約指紋と `reconcilers` 構成の一致を検証する。
- **P2-1（`AnalysisManifest` の再生成保証）**: `audit_analysis_bundle` で `policy.unrecomputable` が空でない場合は `analysis_reproduced` を与えず `level="analysis_identity"`（`results_recomputation_partial`・`unrecomputable_results:<key>`）として扱い、`require_level="analysis_reproduced"` を拒否する。また `external_outputs` はハッシュ照合（`external_outputs_hash`）と再生成を区別し、`unverified_aspects` に `external_outputs_recomputation` を明記する（保証レベル数は増やさない）。
- **P2-2（`RunStore` 低レベル公開経路の誤使用防止）**: `Reservation.gate_mode` で予約時のゲート状態を保持して「予約後のマーカー削除→低レベル `publish`」を拒否するとともに、v3 証跡を持つ公開済み run が存在するコンペでマーカーが削除された場合の低レベル `reserve` / `publish`（CV・export 双方）を拒否する。呼び出し元モジュール名検査を含め通常の API 誤使用防止として位置付け、セキュリティ境界とは主張しない。
- **Phase C へ持ち越すタスク固有検証**: 保存モデル実ロード・再推論による `export_reload`、比較対象の独立実行経路性、モデルロード後の重み共有構造、後処理前異常値検査、offline/online parity、ホールドアウト証跡の実データ再構築、派生資産の実使用経路、分析結果の実集計コードからの再生成は、Phase C の実コンペ合成 fixture パイロットで確認する。
