# Quality Gate v3 実装計画

- 作業ブランチ: `codex/quality-gate-v3`
- 分岐元: `origin/main`（`19d5b52af6dbd2328a3a3f83a2d226f372082041`、PR #76 `#056` マージ時点）
- 関連設計書: [`docs/quality-gate-v3-design.md`](quality-gate-v3-design.md)
- ステータス: Phase B.3 最終契約修正・機能凍結完了（レビュー待ち・未 commit。Phase C パイロットは次フェーズ）

---

## 0. 実装の基本原則とスコープ境界

1. **既存互換の厳守**: Quality Gate v1（27 コンペ）・v2（9 コンペ）・Legacy（40 コンペ）の既存テスト、既存 API 呼び出し、`cv_evidence.json` / `export_evidence.json` / `selection.json` の正規 JSON 形式、過去の run・選定記録・Late スコア・historical verdict を一切変更しない。
2. **最小限のモジュール構成**: 新規モジュールは `src/kumite/contracts.py` の 1 本に集約し、公開経路の強制は既存の `src/kumite/quality_gates.py`（および最小限の `src/kumite/cv_run.py`）へ統合する。外部パッケージ依存は追加しない（標準ライブラリ＋`numpy` のみ）。
3. **Fail-Closed と本番入口統合**: すべての契約検証を `reserve_cv`・`publish_gated_cv`・`verify_cv_run`・`select_runs`・`verify_selection`・`publish_export`・`verify_export` の実際の経路に統合し、未登録・未実行・例外・契約違反・証跡欠落のすべてを公開確定点より前で拒否する。
4. **フェーズ分離**:
   - **Phase A（今回完了）**: 現行調査・過去 6 コンペ監査・設計書および本実装計画の作成。本番コード無変更。
   - **Phase B（承認後）**: 共通基盤（`contracts.py`・`quality_gates.py`・`cv_run.py`）、共通テスト、文書更新、パイロット用検証入口の実装。新規コンペ着手・大規模再学習・Kaggle 提出は行わない。
   - **Phase C（Phase B レビュー後）**: 5 コンペ（`#008`, `#017`, `#062`, `#057`, `#056`）の小規模合成 fixture によるパイロット障害注入検証と、必要に応じた API 調整。完了後に `templates/competition/quality-gates.toml` を `version = 3` へ切替。
5. **事前確定ゲート**: Phase B 着手前に設計書 §13 の判断事項 **D1〜D6** を人間レビューで確定する。

---

## 1. 段階的な実装順序（Phase B）

依存関係の少ない下位プリミティブから順に積み上げ、各ステップで `pyright`（strict）と `pytest` を通す。

### Step 1: 契約プリミティブの実装（`src/kumite/contracts.py`）

- **対象要求**: G301, G303, G304, G306, G307, G308
- **新規作成**: `src/kumite/contracts.py`
- **実装内容**:
  1. **G301 スキーマ検証**: `ArraySchema`, `NpzSchema`, `TableSchema`（D1 確定案に従う）, `JsonSchema`, `ArtifactContract`, `validate_artifact_dir`。
     - `ArraySchema`: `shape`（`None` ワイルドカード対応）、`dtype` 厳密一致（`int` と `bool`、`float32` と `float64` を厳別）、`finite`（`"all"` / `"masked"` / `"allow_nan"`）、`min_value` / `max_value`。
     - `TableSchema`: 列名・順序一致、ID 列一意性・期待順序一致、欠損禁止列、数値列の有限性・値域。
     - `JsonSchema`: 必須キー・許可キー・非有限値禁止。
     - `validate_artifact_dir`: `allow_extra=False` 時に未宣言ファイルを拒否し、全ファイルを `checked_bytes` / 実ディスク読戻しで検証。
  2. **G303 証跡完全照合**: `ReconciliationPolicy`, `reconcile_json_evidence`。
     - 保存 JSON と再構築辞書を全キー再帰比較。欠落キー・余剰キー・型不一致・非有限値を拒否。`tolerances` で明示した数値パスのみ絶対誤差を許容し、`unrecomputable` で明示したキーのみ値一致から除外（キー存在と型は検査）。
  3. **G304・G306 検査レコーダとパリティ**: `CheckVerdict`, `CheckRecorder`, `CheckRecorder.run`, `CheckRecorder.verify_parity`。
     - `run()` は `subject_hashes` が非空かつ全値が 64 桁 16 進 SHA-256 であることを強制。`check()` が例外を出したら記録せず即再送出。
     - `verify_parity()` は配列（`shape`/`dtype` 照合＋`rtol`/`atol`/`equal_nan`＋最大絶対差記録）または構造体（正規 JSON 一致）を比較し、`left_label`/`right_label`/`max_abs_diff`/`tolerance` を `details` に記録。
  4. **G307 外部・派生資産契約**: `PinnedAsset`, `verify_pinned_asset`, `stage_pinned_files`, `DerivedAssetContract`, `DerivedAssetStore`。
     - `hash_origin: Literal["upstream_pinned", "local_observed"]` を必須化し、取得元ピン留めとローカル観測を混同させない。
     - `stage_pinned_files` は宣言ファイルのみ一時ディレクトリへ複写し、ファイル一覧と SHA-256 を再照合。
     - `DerivedAssetStore.get_or_compute` は**キャッシュヒット時にも上位 `PinnedAsset` 検証→契約比較→出力ハッシュ照合→`output_schema` 検証**を実行。契約一致＋値ハッシュ不一致は改ざん・破損として即 `ValueError`。キャッシュミス時は一時ファイルから原子的置換（旧メタ削除→値置換→新メタ置換）。
  5. **G308 分析 provenance**: `AnalysisManifest`, `write_analysis_bundle`, `verify_analysis_bundle`。
     - 入力 run（CV / export）の成果物ハッシュ、集計コードファイルハッシュ、集計パラメータ、機械可読結果を封印し、再照合時に実ファイルハッシュと照合。
- **完了条件**: `uv run pyright src/kumite/contracts.py` がエラー 0、Step 4 の単体テスト（正常＋異常対照）が全件通過。

### Step 2: Quality Gate 本体への v3 統合（`src/kumite/quality_gates.py`, `src/kumite/cv_run.py`）

- **対象要求**: G301, G302, G303, G304, G306, G307, 適用境界（§6）、互換性（§7）
- **変更ファイル**: `src/kumite/quality_gates.py`, `src/kumite/cv_run.py`
- **実装内容**:
  1. **バージョン・ポリシー読込**: `GatePolicy`, `load_gate_policy(store)`, `gate_version(store) -> Literal[0, 1, 2, 3]`。
     - `version in (1, 2)` は既存動作を 100% 維持。
     - `version == 3` は `[v3]` セクションを厳格検証（未知キー拒否、`external_evaluation == "unavailable"` 時は非空の理由と `uses_holdout = true` を必須化、`[v3.not_applicable]` の値は非空理由文字列のみ許可）。
  2. **`dense_oof` 拡張**: キーワード専用引数 `expected_dtype: str | None = None`, `value_range: tuple[float | None, float | None] | None = None` を追加（既存呼び出しは完全互換）。
  3. **`reserve_cv` 統合**:
     - `dependency_contracts: Mapping[str, ExecutionContract] | None = None` を追加。
     - `version == 3` では以下を強制:
       - `quality-gates.toml` が `source.files` に含まれていること。
       - `inputs` に含まれる全親 `run_id` が `dependency_contracts` に指定されており、各親に対して `verify_parent_execution` が通ること。
       - `source.files` の AST に `transformers`/`timm`/`safetensors` の import があるのに `uses_pretrained_model = false` かつ `not_applicable` に `"model_load"` が無い場合は拒否。
       - `CVStart` に `recorder: CheckRecorder`, `policy_hash: str`, `dependency_contracts: tuple[tuple[str, str], ...]` を付与。
  4. **`publish_gated_cv` 統合**:
     - `artifact_contract: ArtifactContract | None = None`, `reconcilers: Mapping[str, Callable[[Path], Mapping[str, object]]] | None = None` を追加。
     - `version == 3` では一時ディレクトリ書込み直後に:
       - `artifact_contract`（未指定は拒否）で全非証跡成果物をディスクから再検証（`oof.npy`・`fold_info.json`・全追加成果物）。
       - `reconcilers` 指定の各 JSON 証跡に `reconcile_json_evidence` を適用。
       - `GatePolicy`＋構造ルールから算出される必須 `CheckVerdict` 集合が `before_training.recorder` に全件通過済み（または根拠付き `not_applicable`）で存在することを確認。
       - `cv_evidence.json` に `"gate_version": 3` と `"assurance"`（`policy_hash`, `dependency_contracts`, `artifact_hashes_checked`, `checks`）を封印（v1/v2 では一切キーを足さない）。
  5. **`verify_cv_run`・`select_runs`・`verify_selection` の v3 対応**:
     - `_read_evidence` を拡張し、`"gate_version": 3` の証跡では `"assurance"` を含めた正規 JSON 完全一致を検証（v1/v2 証跡は従来の 3/4 キー構成を厳密維持）。
     - v3 run 検証時は `assurance.dependency_contracts` に封印された各親契約を親 run の `cv_evidence.json` と自動再照合。`artifact_contract` / `reconcilers` が渡された場合はディスク成果物も再照合。
  6. **`publish_export`・`verify_export` の v3 対応**:
     - `recorder: CheckRecorder | None = None`, `artifact_contract: ArtifactContract | None = None`, `reconcilers: ... = None` を追加。
     - v3 コンペの `publish_export` では:
       - 全候補 CV が `gate_version == 3` であることを確認。
       - `artifact_contract` による全 export 成果物のスキーマ検証を必須化。
       - `policy.uses_holdout == True` のとき `holdout` 証跡の `reconcilers` を必須化。
       - モデル成果物＋提出ファイルを出力する場合に `recorder` の `export_reload` パリティ通過を必須化。
       - `export_evidence.json` に `"gate_version": 3` と `"assurance"` を封印。
     - `verify_export` で v3 の `assurance`・候補依存契約・任意の `artifact_contract`/`reconcilers` を再検証。
  7. **`publish_cv_run` の最小拡張**: `src/kumite/cv_run.py` に v3 用のオプショナルキーワード引数（`artifact_contract`, `reconcilers`, `oof_dtype`, `oof_range` 等）を追加し `publish_gated_cv` へ橋渡し。
- **完了条件**: 既存 `tests/test_quality_gates.py` および全 76 コンペの既存テストが 1 件の変更もなく全通過し、v3 の新規結合テストが全通過すること。

### Step 3: 読み取り専用再監査とパイロット検証入口の用意

- **対象要求**: 適用境界（既存コンペの読み取り専用再監査）、パイロット準備
- **実装内容**:
  - `src/kumite/contracts.py` / `src/kumite/quality_gates.py` に、既存 v1/v2 コンペの成果物を書き換えずに検証・分析証跡化できる読み取り専用入口（`verify_export` + `write_analysis_bundle` + `verify_analysis_bundle` の連携例）を用意する。
  - パイロット検証用の共通ヘルパ／テスト入口（D4 の確定案に従い配置）を用意し、Phase C で 5 コンペの障害注入を即座に実行できる状態にする。
- **完了条件**: パイロット 5 テーマに対応する最小限の本番入口スモーク＋障害注入テストが動作すること（既存 v2 コンペの `quality-gates.toml`・過去 run は無変更）。

### Step 4: 正常対照・異常対照テストの実装（`tests/test_contracts.py`, `tests/test_quality_gates.py`）

- **対象要求**: G301〜G308 の全主要契約、G305（本番入口経由・非自己参照・過去の障害再現）
- **新規・更新ファイル**: `tests/test_contracts.py`（新規）、`tests/test_quality_gates.py`（v3 テスト追記）
- **必須テストケース一覧**:

| # | 検証項目 | 正常対照 | 異常対照（本番入口経由） | 再現する過去指摘 |
|---|---|---|---|---|
| T1 | 同一 shape・誤 dtype / 値域外の成果物（G301） | `bool` マスク＋`float64` OOF が `publish_gated_cv` を通過 | 同一 shape `(N,)` の `int64` `[0, 1]` マスク、`float32` 期待に対する `float64`、`[0, 1]` 範囲外確率、未宣言ファイル混入が公開拒否 | `#008` `unknown.npy`、`#062` `raw.npy` |
| T2 | ハッシュ整合・実行契約不一致の依存 run（G302） | 期待 `ExecutionContract` 一致の親 run で `reserve_cv`→`publish_gated_cv`→`verify_cv_run` 通過 | 同一ファイルハッシュだが `training` 条件が異なる親 run、または `dependency_contracts` 未指定の親 run が `reserve_cv` と `verify_cv_run` で拒否 | `#062` 親モデル run、`#057` P4 対照 run、`#056` S00 |
| T3 | 保存証跡の一部欠落・改変・余剰キー（G303） | 原始予測から再構築した全項目一致で `publish_export` 通過 | `holdout.json` の `rows`/`labels`/`selection`/`scores` のうち 1 キーのみ欠落・改変・余剰追加で公開拒否 | `#006` `holdout.json`、`#008` `holdout.json` |
| T4 | 必須検証の未登録・未実行・空 `subject_hashes`（G304） | 全必須不変条件が実ハッシュ付きで通過し封印・再検証成功 | ① 必須不変条件を実行せず公開要求 → 拒否<br>② `subject_hashes={}` のダミー検証 → 拒否<br>③ `quality-gates.toml` の `SourceSpec` 漏れ → 拒否<br>④ `transformers` import あり＋`uses_pretrained_model=false`（根拠なし） → 拒否 | `#057` 重み共有、`#017` 因果性、自己申告回避 |
| T5 | 検証器の例外（Fail-Closed） | 正常検証器で公開完了 | `CheckRecorder.run` / `ArtifactRule` / `reconcilers` / `validate_outputs` 内で任意例外を送出 → 公開中止、`store.records() == []`、`store.orphans() == []` | Fail-closed 原則全般 |
| T6 | 後処理で隠蔽される非有限値（G304） | 有限座標が `pre_postprocess` 検査を経て後処理・公開通過 | `NaN`/`Inf` 座標をクリップ・フィルタ前に注入 → `pre_postprocess` 境界で即拒否（フィルタによる 0 件化を許さない） | `#062` `predict()` 非有限座標 |
| T7 | 生成契約が異なる派生資産・キャッシュ（G307） | 同契約＋同入力でキャッシュヒット（計算関数は再実行されず 1 回のみ）、レシート封印 | ① 生成コードファイル改変／設定変更／ランタイム変更 → 再計算（ミス）<br>② 契約一致のままキャッシュ配列 1 要素改ざん → 例外拒否<br>③ キャッシュヒット状態で上位 `PinnedAsset` 1 バイト改変 → 例外拒否<br>④ 隔離コピー外の余剰ファイル混入 → `stage_pinned_files` が遮断 | `#056` `cached_nll`・`load_pinned_model`、`#062` チェックポイント |
| T8 | 重要変換の省略・向き反転でテストが落ちること（G305 / G306） | 正常な循環逆写像・オフライン/オンライン一致・export 再ロード一致が通過 | ① 循環逆写像の向きを反転／省略するとテストが必ず失敗（非自己参照・内容依存モック）<br>② 保存モデル再予測と提出 CSV の 1 行改変で `publish_export` の `export_reload` パリティが拒否 | `#057` 循環配置、`#006` 差分特徴、`#017` offline/online、`#056` CSV 再照合 |
| T9 | 検証失敗後に正式 run / export が公開されないこと | 正常時の公開と `verify_cv_run`/`verify_export` 成功 | T1〜T8 の全失敗ケースで `experiments.jsonl` 追記なし、`outputs/runs/<id>` 不在、`outputs/exports/` 不在、`store.orphans() == []` を直接アサート | 原子的公開・fail-closed 全般 |
| T10 | v1・v2 互換と読み取り専用再監査 | v1/v2 マーカー配下で従来 API が無変更通過、v3 から v2 親 run の参照成功、旧 run に対し `AnalysisManifest` 生成・再検証が履歴不変で成功 | v3 から Legacy/v1 親 run への依存拒否、`AnalysisManifest` の入力 OOF 改変・集計コード改変を `verify_analysis_bundle` が拒否 | 互換性要件・`#008` `audit_review.py`・`#056` `audit.py` |

### Step 5: 文書更新

- **更新ファイル**:
  - `docs/agent/experiment-quality-gates.md`: Quality Gate v3 の仕様・API・適用境界・v1/v2 互換・読み取り専用再監査手順を追記。
  - `AGENTS.md`: 設計書 §12.1 の確定版規則を追記。
  - `templates/competition/report.md`: 設計書 §12.2 の外部評価可否・分析 provenance 欄を追記。
  - `templates/competition/quality-gates.toml`: D3 の決定に従う（推奨: Phase C パイロット完了後に `version = 3` へ切替）。
- **完了条件**: 設計書・API 実装・`AGENTS.md`・`docs/agent/experiment-quality-gates.md` 間でシンボル名・手順に齟齬がないこと。

### Step 6: 全体検証（Phase B 完了確認）

- `dev check`（`uv run ruff check .` / `uv run ruff format --check .` / `uv run pyright` / `uv run pytest tests` / 全コンペ `src/test_*.py`）を実行し、既存 v1・v2・Legacy テストを含め全件通過することを確認。
- 過去の成果物・`experiments.jsonl`・選定記録が 1 バイトも変更されていないことを `git diff --stat` で確認。
- commit・push・merge は行わず、コードレビューを待つ。

---

## 2. パイロット検証フェーズ（Phase C）の進行手順

Phase B のコードレビュー通過後、以下の順で 5 コンペの小規模合成 fixture パイロットを実施し、共通基盤の検出力と記述負担を実地確認する。

1. **`#008 Malware`**（G301 + G303 + G308）: 合成 ZIP で `unknown.npy` 同 shape・誤 dtype、`holdout.json` 部分改変、`AnalysisManifest` 改変の 3 障害を注入。
2. **`#062 RSNA`**（G302 + G304 + G306/G307）: 実 `RunStore` で契約不一致の親 `E00` 依存、後処理前 `NaN`/`Inf` 座標、チェックポイント契約改変の 3 障害を注入。
3. **`#057 LLM Science`**（G307 + G304 + G302 + G305）: `tokenizer.json` 改変、重み切断（`r2` 再現）、P4 対照契約不一致、内容依存モックによる循環逆写像向き反転の 4 障害を注入。
4. **`#017 Riiid`**（G304 + G306）: 時系列因果破壊、リング境界・`container_{role}` 省略による offline/online 乖離、`notebooks/predict.py` 封印漏れの 3 障害を注入。
5. **`#056 Detect AI`**（G307 + G304 + G306）: NLL キャッシュのコード変更・値改ざん・ヒット時重み改変・未宣言ファイル混入、公式ラベル改変、提出 CSV 1 行改変の 6 障害を注入。

**Phase C で実コンペコードを使って確認するタスク固有事項（持ち越し）**:
- 保存モデルの実ロード・再推論による `export_reload`
- 比較対象が独立した実行経路から生成されたこと
- モデルロード後の重み共有構造
- 後処理前の異常値検査
- offline / online parity
- ホールドアウト証跡の実データからの再構築
- 派生資産の実際の使用経路
- 分析結果の実集計コードからの再生成

**Phase C 完了条件**:
- 全 5 パイロットで正常対照が通過し、注入した全障害が本番公開経路で拒否されること。
- 大規模再学習・既存コンペの `experiments.jsonl` 改変・Kaggle 提出を一切行っていないこと。
- `audit_policy_transition` / `assert_no_policy_weakening` について、CI ワークフローへの最小限の統合（PR 差分の `quality-gates.toml` 変更検知）または必須レビュー手順への組み込みを完了すること（現状は共通ライブラリおよび単体テストのみに存在し、CI からの自動呼び出しは未統合）。
- パイロットで判明した API の過不足を最小限に調整し、`dev check` 全通過を確認した上で `templates/competition/quality-gates.toml` を `version = 3` へ切り替える。

---

## 3. Phase B 完了条件チェックリスト

- [x] 設計書 §13 の判断事項 D1〜D6 および追加要求 A〜F が確定・反映されている
- [x] `src/kumite/contracts.py`・`src/kumite/source_audit.py`・`src/kumite/quality_gates.py`・`src/kumite/cv_run.py` が承認済み設計どおりに実装されている
- [x] T1〜T10 および追加要求 A〜F の正常対照・異常対照テストがすべて本番入口経由で成功している
- [x] 意図した障害注入で正式な run や export が公開されないことが確認されている
- [x] 既存の v1・v2・Legacy テストがすべて無変更で成功している
- [x] `dev check`（ruff lint・ruff format --check・pyright・tests・全コンペテスト）が成功している
- [x] `docs/agent/experiment-quality-gates.md`・`AGENTS.md`・`templates/competition/report.md` が更新されている（`templates/competition/quality-gates.toml` は D3 に従い `version = 2` を維持）
- [x] Phase C のパイロット検証（`tests/test_quality_gates_v3_pilots.py`）へ進める状態である
- [x] 過去の成果物・選定記録・historical verdict が一切変更されていない
- [x] commit・push・merge は実施せず、レビュー待ち状態で停止している

---

## 4. Phase C 完了条件チェックリスト（実コンペパイロット・導入適格性評価）

詳細は `docs/quality-gate-v3-pilot-report.md` および `docs/quality-gate-v3-pilot-results.json` を参照。

- [x] 全 5 パイロット（C1 `#008` / C2 `#056` / C3 `#062` / C4 `#057` / C5 `#017`）で実際のコンペ処理経路と v3 正式予約・検証・公開経路を結合して検証完了
- [x] 全 5 パイロットで正常対照の CV が正式公開され、`verify_cv_run`（`semantic_reverified`）に成功。export と分析再生成の実施範囲は Phase C.1 で訂正する（全パイロットが両方を実施した、という Phase C 当初の記述は撤回）
- [x] 各パイロットで v3 公開契約による追加的検出を確認した。v2 正式経路との直接比較は Phase C.1 の代表 1 件ずつに限る
- [x] Phase B.3 トップレベル callable 契約の実用性検証（`settings` / `input_paths` 明示注入の最小修正 + 別プロセス決定性テスト通過）
- [x] `publish_cv_run` の dense OOF に対する不要 `valid_masks` 注入バグを最小修正し回帰テストを追加
- [x] ポリシー弱体化対策（`kumite.policy_check`）を `.github/workflows/ci.yml` に組み込み、`tests/test_policy_check.py` で正常・異常対照を検証
- [x] v3 導入コスト（追加 LOC・実行時間・ピークメモリ・10k 行マイクロベンチマーク）を実測しレポートに記録
- [x] `templates/competition/quality-gates.toml` は Phase C 完了時点では `version = 2` を維持した（切替は §6）
- [x] 既存コンペの本番コード・`quality-gates.toml`・`experiments.jsonl`・保存済み成果物は一切無変更
- [x] `dev check` 全通過（Phase C のコードと diff は `codex/quality-gate-v3` に push 済み。merge は未実施）

## 5. Phase C.1 完了条件チェックリスト（パイロット証拠の精度と運用契約）

共通基盤の新機能は追加しない。`templates/competition/quality-gates.toml` は `version = 2` のまま停止する。詳細は `docs/quality-gate-v3-pilot-report.md` の Phase C.1 節と `docs/quality-gate-v3-pilot-results.json` の `phase_c1`。

- [x] P1-1: C2 は `reserve_cv` 内で検証済み世代の `nll.npy` を読み、その配列で `fit_probabilities` と CV を行い、使用配列の指紋を `CheckRecorder` に結合する。別 NLL は拒否し、正常ヒットでは生成関数を再実行しない。C1 のマスクは公開成果物そのもので、派生キャッシュと学習入力の分離には該当しない。C3・C4・C5 は検査対象と CV 入力を予約内で結合した
- [x] P1-2: 弱体化の検出、理由申告、人間承認を分離した。ACK があっても CI は失敗する。不正 TOML は理由申告できない。`main` のブランチ保護は無効だったため、失敗させる単純な設計を採った。実 GitHub Actions の実行結果は未観測で、ローカル bash とは区別する
- [x] P2-1: 実行直前の再ハッシュは `ValidatorContract.__call__` には無い。公開時は成果物生成の直前と検証完了の直後、再監査は `snapshot()` と封印指紋の比較である。入力ファイルの改変は公開と再監査で拒否される。辞書の不変化とファイルの不変性は別である
- [x] P2-2: 各パイロット 1 件の代表障害を v2 正式経路と v3 正式経路で実行し、v2 公開・v3 拒否を記録した
- [x] P2-3: 報告書・JSON・本プランの範囲、LOC、時間、メモリ、ベンチマークを C.1 の実測に合わせた。小規模 fixture を本番へ一般化しない
- [x] テンプレートは `version = 2`。既存コンペの本番コード・historical verdict・選定・Late スコアは変更しない

新しい重大な契約違反がこの改訂では見つからなかった。追加の v3 機能開発はここで止めた。テンプレート切替は次節である。

## 6. 正式採用（新規コンペ）

共通基盤の機能追加はしない。既存コンペの一斉移行、再学習、再選定はしない。

- [x] `templates/competition/quality-gates.toml` を `version = 3` にし、特性は未確認の初期値だとコメントした。`task_family = "unconfirmed"`。`[v3.not_applicable]` は置かない
- [x] `dev new`（`create_competition_dir`）がこのテンプレートを置く。生成物を読んだ smoke test が、`src/train.py` の学習関数を `reserve_cv` の中で fold ごとに実行し、同じ関数で export し、`semantic_reverified` と、マーカー漏れ・契約漏れ・条件付き検査漏れ・不正成果物の拒否を通る。既存コンペの版は正式採用時点の固定集合で確認し、新規 v3 コンペの追加では失敗しない
- [x] `AGENTS.md` と `docs/agent/experiment-quality-gates.md` を、新規コンペの既定が v3 であることに更新した。作業順の正規参照は仕様書
- [x] テンプレートの v2 から v3 への変更は弱体化ではない。v3 から v2 への降格は ACK があっても検査が失敗する。`templates/competition/quality-gates.toml` の変更は CI の docs 判定に含まれず、ポリシー検査の対象になる
- [ ] 実 GitHub Actions 上のポリシー検査は、PR の CI で確認する。この文書を書いた時点では未実行
- [x] commit、push、PR は依頼を受けて実施する。merge は CI を見てから人間が行う

既存コンペの `quality-gates.toml`、本番コード、historical verdict、選定記録は変更しない。
