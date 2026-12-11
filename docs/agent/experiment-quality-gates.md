# 実験の Quality Gate

新規コンペでは、CV の公開・モデル選定・最終 export を `kumite.quality_gates` の入口に接続する。`dev new` が作る `quality-gates.toml` が有効化の目印になる。有効なコンペの `RunStore` は CV 証跡を伴わない公開を拒否する。

## 実行時点

| 段階 | 実行する検査・準備 |
|---|---|
| P0 | 公式指標の向き・評価単位・提出形式を確認する。採点疎通のダミー提出は選定候補に入れない。 |
| P1 | 目的変数、評価 ID、集約キー、予測の形と範囲、欠損の意味を決める。 |
| P2 | データのハッシュと分割を固定し、ラベル独立性、OOF の網羅性、指標の小規模テストを用意する。候補の run ID・優先順・同点許容差を実験前に定める。学習開始時にその計画のハッシュを CV 証跡へ残す。候補計画を変更するときは理由を記録して別の選定記録にする。 |
| P3 | Baseline の学習前に `reserve_cv`、学習後に `publish_gated_cv` を通す。必要なら Baseline の選定記録を作り、同じ export Gate で初回提出を生成する。 |
| P4 | 各実験で学習前と公開時の CV Gate を繰り返す。派生 run は依存成果物を宣言する。比較前に候補の OOF を再採点する。 |
| P5 | 上位解法の調査を記録する。新たに検証する候補は P6 の学習前に計画へ反映する。 |
| P6 | 新しい各候補に P4 と同じ検査を適用する。 |
| P7 | 全候補の証跡を検査して選定記録を保存する。最終 export の入口で記録を再検証し、コード・設定が一致した場合に限り全量学習または提出ファイルの生成を開始する。 |
| P8 | CV の run ID、選定記録、export ID、外部評価の対応を報告書に残す。 |

`dev check` は既存の `tests/` 実行経路で共通 Gate のテストを実行する。コンペ固有のテストは同じコマンドのコンペ別プロセスで実行する。共通テストと ASHRAE の統合テストは小さな合成データを使う。実データに対する Gate は学習・選定・export の各入口で実行する。

## 入出力契約

### 学習と CV 公開

1. 利用する依存を `RunStore.input_hashes(parent, *names)` で `{"run_id/ファイル名": ハッシュ}` にする。依存の読み出しには `artifact_path` または `load_array` を使う。
2. `SourceSpec(root, files, settings)` に、CV と export で共有するコードのファイル一覧と実効設定を渡す。モデル、特徴量、前処理、評価・閾値・推論のコードと、使用する共有モジュール、設定ファイル、依存ロックファイルを対象にする。パスは root 相対の POSIX 形式。設定は JSON にできる値とし、学習と export が同じ設定オブジェクトを参照する。CV と全量学習で異なる処理は共有ソースに両方の入口を置き、ラウンド数などの変換規則を設定またはコードに固定する。
3. `with reserve_cv(store, run_id, source, inputs, plan) as (reservation, start):` の中で学習する。予約後に親のログと実ファイル、推移的な依存と循環を検査し、ファイルの SHA-256 と実効設定を採取する。`plan` には比較実験の前に commit した `SelectionPlan` を渡す。学習開始時の計画ハッシュは CV 証跡に封入する。 選定は既定で全検証行の OOF 指標を使う。fold 指標の単純平均を使う場合は score_basis="mean_fold" を事前計画に指定する。いずれも保存 OOF から再計算する。
4. 同じ予約の中で `publish_gated_cv(store, reservation, record, write, source=source, before_training=start, assess=assess)` を呼ぶ。保存用一時ディレクトリから OOF を再採点し、fold 別・全体のスコアを絶対誤差 1e-12 で照合する。依存宣言と実ファイル、学習前後のソース・設定も照合する。成功時は実験ログの不変項目、成果物一覧とハッシュ、ソースと設定を `cv_evidence.json` に封入する。確定処理は `RunStore` を使う。
5. 行順 OOF で既存の `publish_cv_run` を使う場合は `gate=(source, start, expected_oof_shape)` を渡す。分割ハッシュに `array_sha256(split_roles(n_rows, splits))` を使う。期待形状は評価仕様から決める。クエリ予測の形状、確率の範囲・和、提出ファイルの行 ID と順序はコンペ側で検査する。

### ソースの依存監査

`SourceSpec` には学習・推論の入口を含める。`import_roots` は自作モジュールの検索ディレクトリを root 相対で指定する。既定は `(".",)`。リポジトリ全体を root にする場合の例は `("src", "competitions/<slug>/src")`。宣言ファイル中の静的な import を調べ、指定ルート内で確認できる Python モジュールとパッケージ初期化ファイルの宣言漏れを拒否する。

入口の選定、動的 import、Notebook 内コード、Python 以外の設定、外部依存とロックファイルはレビューで確認して明示的に指定する。実行環境はリポジトリのロックで構築する。実環境のパッケージバージョン照合は Gate の対象外。

新規 run では学習・採点・推論・Notebook 生成の入口から実際に使うファイルを列挙する。宣言漏れは import 監査で検出する。過去の証跡に対応する宣言は当時のソースとともに保存し、新しい宣言で実行する場合は別 run ID を使う。

CV と export の共有コードを `SourceSpec` に指定し、Notebook 生成など export 専用のコードを `publish_export(..., export_files=...)` に追加できる。学習開始前に共有部分を選定済み CV 証跡と照合し、export 前後で追加分を含む指紋を照合する。配布時は確定済みの export の証跡を検証する。

### OOF アダプター

`AssessOOF` はハッシュ照合済み成果物への名前ベースの参照関数と `ExperimentRecord` を受け取り、fold 順スコアと全体スコアを返す。公開時は同じ名前参照で一時ファイルを読み直す。正本データから評価対象、分割、指標を確かめ、成果物の形状・ID・値域・件数を採点の前に検証する。評価用の入力ハッシュは現在の正本から計算する。採点アダプターの契約は候補間で共通にする。

- 行単位と時系列では `dense_oof` を使える。分割・データハッシュと完全な形状を照合し、検証行には有限値、検証対象外には NaN を要求する。
- 画像検出なら、期待する画像 ID ごとに検証 fold と予測を突き合わせる。検出ゼロの画像も明示的に記録し、重複・欠落・未知の ID を拒否して画像単位の公式指標を計算する。
- F1 なら、確率や予測スコアから事前に定めた閾値決定手順を再現し、保存された閾値があれば照合する。外側 fold の評価に適用する閾値は外側学習側から決める。全 OOF ラベルで閾値を最適化した値を外側 CV の評価値に使わない。
- 週別集約なら、行 ID と週キーを正本と照合し、評価週の欠落・重複と集約順序を検査してから指標を計算する。fold スコアの平均と全体指標は別々に計算する。

### 選定と export

- `SelectionPlan(candidates, tolerance)` には候補を優先順で全件指定する。`select_runs` は勝敗に関係なく全候補で成果物・依存・ログ・再計算スコアを検査する。証跡に計画ハッシュがある候補は、引数の計画ハッシュと一致しなければならない。既存の `compare_runs` で評価条件を照合したうえで、最良の再計算値から許容差以内の最初の候補を選ぶ。
- `write_selection` で候補、許容差、再計算値、勝者と CV 証跡ハッシュを新規ファイルに保存する。`verify_selection` には選定記録とは独立した事前計画を渡す。欠落や不一致は例外になり、候補を除外して続行することはない。
- 選定の確定（`select_runs` と `write_selection`）と export は別の操作にする。`publish_export` は選定記録がなければ失敗する。コンペ側の export の入口で記録を自動生成しない。
- `publish_export(..., required_outputs=(...), validate_outputs=...)` を最終 export の入口にする。`write(path, winner)` は照合済みの勝者と設定で成果物を一時ディレクトリに保存する。**コンペ側は、期待する列と順序・ID・件数・予測の有限性と値域を検査する読み取り専用の `validate_outputs(path)` を実装する。** 呼び出しは必須で、検査に失敗すると公開を中止する。Notebook export では生成した Notebook の構造を検査し、実行後は生成された提出物を提出前に検査する。
- export の成果物とログはコンペの `outputs/exports/` をルートとする `RunStore` に保存する。候補の依存は `cv:E04/oof.npy` のような名前で保存する。`verify_export(export_store, export_id)` はこの配置から元の CV Store を特定し、公開時と同じ規則で全候補の成果物と間接依存を照合する。export の成果物とログの結び付きも `export_evidence.json` で照合する。CV run 同士の依存名は `E04/oof.npy` のまま。
- export レコードの `metric` は `cv_reference:` で始まる。fold・OOF 値は選定済み CV の参照値で、提出先での実測結果は別に追跡する。提出には確定済み export 内のファイルを使う。

## 既存の保証と適用範囲

- `RunStore` は予約の排他、run ID の再利用拒否、一時ディレクトリからの公開、ログの確定と失敗時の復旧、読み込み時の成果物ハッシュ照合を担う。
- `provenance` はファイル・配列の SHA-256 と作業ツリーを反映した Git バージョンを採取する。CV と export では実効設定と個別のソースファイルを別途照合する。
- `crossfit` は分割の空・範囲外・重複・学習検証の重なりを拒否し、fold 予測の形と有限性を検査する。`cv_run` は既に fold 別と検証行全体のスコアを記録する。Gate の独立した再採点は、ディスクに保存された予測と記録の整合性を確かめる。
- 新規コンペでは Gate が必須。既存コンペの過去 run は従来の保証を維持する。既存コンペで追加実験をする場合は Gate に接続するか、従来経路を使う理由を README に記録する。過去 run を厳格な選定に使う場合や、Gate が有効なコンペで依存先として使う場合は、新しい ID で Gate を適用して CV 証跡を生成する。従来のコンペで既存成果物を派生 run の入力にする場合は、宣言した成果物のハッシュと既存ログの依存宣言までを検査する。
- export が保証するのは、CV 公開時に保存した予測（`test.npy` など）が選定・export まで改変されていないことと、ソース・設定の一致まで。export 時にモデルの推論を再実行して同値性を確かめるものではない。報告では「検証済みの保存予測を提出した」と書き、再推論と区別する。
- 候補・優先順・許容差は比較実験の前に `SelectionPlan` として保存し commit する。学習ではその計画を `reserve_cv` に渡し、開始時の SHA-256 を CV 証跡へ残す。選定は、証跡のハッシュと計画のハッシュが一致する候補だけを受け付ける。ハッシュがない run は、この照合を導入する前に公開されたものとして扱う。選定・export の入口は保存済みの計画だけを読み、計画がなければ停止する。事後に計画を書いた場合はその時点を README に記録する。Git の commit 時刻自体は Gate では照合しない。
- 終了後に Private 正解が公開されているコンペでは、採点コードを学習・選定・export のソースから分け、最終選定記録の確定までは Private 評価を実行しない。選定コードが Private を使わないことと、開発者が Private を見ずに方針を決めたことは別の保証なので、観測した時点を README に残す。
- 保証の範囲は申告された入力・ソースと正本に照合するアダプターで決まる。コード・設定・ログを一式置換する権限を持つ第三者、実行途中に改変して元に戻す操作、未宣言の依存、検査を迂回する独自 export は対象外。ラベルリークの設計検査や提出先での採点は別途行う。

## 新規コンペの作業順

新規コンペの既定契約は v3 である。正規の参照はこの文書と `dev new` が置く `templates/competition/quality-gates.toml` である。Phase A〜C.1 の開発経緯は、着手のたびに読まなくてよい。

1. コンペの特性と検証方式を調べる。
2. `quality-gates.toml` を確定する。`task_family = "unconfirmed"` と、未確認の `false` のまま学習しない。`false` は、その特性が設計上無いと決めたあとにだけ残す。
3. `SourceSpec` と `ExecutionContract` を作る。`quality-gates.toml` を `files` に入れる。
4. 外部資産や派生資産があるときだけ、その契約を定義する。無い特性を `[v3.not_applicable]` で消して検査を避けない。
5. `ArtifactContract` と、必要な `required_invariants` を定義する。
6. 正常対照と、契約を破る異常対照を用意する。
7. `reserve_cv` の中で学習し、`publish_cv_run` または `publish_gated_cv` で公開する。検査した対象を、その学習と CV に使う。
8. 選定、必要なホールドアウト、export、`verify_cv_run` と `verify_export` を行う。意味まで再検証するときは `semantic_reverified` を指定する。
9. 報告書の主要な定量は、必要なら `AnalysisManifest` に結ぶ。未検証を PASS と書かない。

共通基盤が保証するのは、ポリシーの解析、ソースと設定の指紋、予約と公開の原子性、宣言した特性に対応する検査の有無、成果物スキーマ、OOF の再採点、選定計画の一致、export の証跡である。指標の定義、分割とリーク、validator の中身が実際の入出力と一致すること、正常対照と異常対照はコンペ側のテストが保証する。

## Quality Gate v2 の入力と再学習契約

v3 はここにある実行契約を含む。新規コンペの雛形は v3 である。既存コンペは、そのディレクトリの `quality-gates.toml` が v1 または v2 なら、そのバージョンのまま扱う。テンプレートを v3 にしても既存コンペのポリシーは変わらない。v2 の CV 予約と export は、実効設定を含む SelectionPlan と、SourceSpec.execution に入れた ExecutionContract を必須にする。従来の CV と export は保存時の契約のまま検証できる。v2 の export を新規作成するには、v2 の契約で CV を公開する。

- data_hash はコンペ側が検証した入力マニフェストの SHA-256。CSV の解析・重みの復元などには照合したバイト列を渡す。反復学習中に開く入力は読み取り時にも照合するか、検証済みの不変スナップショットを使う。データの構造、分割・除外の意味、実際に読んだバイト列の検査はコンペ側に実装する。
- training には学習レシピ、実効ハイパーパラメータ、学習入力や初期重みの識別子、全量再学習で許す行・seed・反復数の変更規則を入れる。CV と export で同じ生成関数を使い、実行コードは封印したレシピの引数から設定を解決する。Gate は CV レコードの data_hash と契約を公開前に照合し、export の開始前に選定 CV のソース・実行契約全体との一致を要求する。
- 派生 CV は親の選定記録を再検証し、verify_parent_execution で共有する学習契約を照合する。再利用するチェックポイントを依存成果物に含め、検証した同一バイト列から復元する。候補 ID とレシピの対応、親の指定などは SelectionPlan.configuration に入れる。構成付き計画は学習時の計画ハッシュを必須とする。

## Quality Gate v3 の意味的正当性と証跡保証

Quality Gate v3（`version = 3`）は、v2 の成果物ハッシュ・実行契約・選定計画固定・原子的公開を維持したまま、成果物の中身・依存先の意味契約・証跡の完全照合・処理境界の不変条件・外部/派生資産の由来と原子的キャッシュ・分析 provenance を共通基盤（`kumite.contracts` + `kumite.quality_gates`）で強制する。既存の v1・v2 の証跡形式・`selection_plan_hash`・過去 run は非破壊互換を維持する。新規コンペの `templates/competition/quality-gates.toml` は `version = 3` である。

### v3 宣言と必須・条件付き・適用除外の運用

- `quality-gates.toml` に `version = 3` と `[v3]`（`task_family`, `uses_external_assets`, `uses_pretrained_model`, `uses_derived_cache`, `has_postprocessing`, `has_dual_execution_path`, `uses_holdout`, `external_evaluation`, `external_evaluation_reason`, `required_invariants`, `[v3.not_applicable]`）を記述し、`SourceSpec.files` に必ず含める。
- **構造的必須（免除不可）**:
  - `artifact_schema`: 書き出す全非証跡成果物に `ArtifactContract(allow_extra=False, roles=...)` を適用し、shape・厳密 dtype・有限性・値域・列スキーマ・未宣言ファイル・未宣言ネストディレクトリ・シンボリックリンク・危険パスを拒否する。`TableSchema` は標準ライブラリで `.csv` を検証し、Parquet 等の未対応形式は `custom_validator` 未指定のまま通過させない。`roles` に `"model"`・`"submission"`・`"holdout_prediction"`・`"holdout_evidence"` 等を明示宣言し、拡張子やファイル名だけに依存しない役割契約を持たせる（拡張子・ファイル名は補助的な矛盾検出として併用）。
  - `oof_schema`: `dense_oof(..., expected_dtype=..., value_range=...)` で OOF の形状・dtype・マスク有限性・値域・再計算スコアを検証する。
  - `dependency_contract`: `inputs` に親 run がある場合、`reserve_cv(..., dependency_contracts=...)` で全親の実行契約を自動照合し、`cv_evidence.json` に封印する（v3 からの依存先は v2/v3 run に限定し、Legacy/v1 は拒否）。
  - `evidence_reconciliation`: `reconcilers` で指定された JSON 証跡を `reconcile_json_evidence` で全キー再帰比較する（許容差は `ReconciliationPolicy.tolerances`、再計算不能キーは `unrecomputable`、整数同士は既定で float 変換せず厳密比較し `int` と `float` の型混同も既定で拒否）。`uses_holdout = true`（`external_evaluation = "unavailable"` の代替評価を含む）の export では、`ArtifactContract.roles` に `"holdout_prediction"` と `"holdout_evidence"` の両方が必須であり、全 `"holdout_evidence"` の再構築照合を強制する。
  - `export_reload`: `roles` で `"model"` と予測・提出成果物（`"submission"` / `"holdout_prediction"`）を出力する export（および拡張子でモデル成果物を出力する export）では、保存→再ロード→再予測パリティ（`export_reload`）を `CheckRecorder.verify_parity("export_reload", boundary="export_reload", ...)` 経路かつ実際の公開成果物ハッシュ結合で必須化する。JSON・NumPy 配列・独自形式で保存したモデルも `"model"` 役割宣言により強制対象となる。一方、Notebook 内部で全量学習して提出を生成するなど保存済みモデル成果物を持たない実行経路では `export_reload` ではなく `has_dual_execution_path = true`（`execution_path_parity`）と `export_files` 封印によってローカル経路と提出実行経路の同値性を担保する。
- **条件付き必須（`[v3]` 宣言と適用除外で管理）**: `model_load`、`pre_postprocess`、`execution_path_parity`、`external_assets`、`derived_cache`、および `required_invariants`。CV 公開と export 公開のそれぞれで、その集合を当該 recorder の通過記録と照合する。CV の通過は export の通過を兼ねない。各必須検査は名前だけでなく期待する `kind`・`boundary`・資産アンカー・実行方式（`execution_path_parity` / `export_reload` は `verify_parity()` 経路のみ許可、`run(..., kind="parity")` は拒否）を強制する。`[v3]` の特性フラグが `true` なのに `[v3.not_applicable]` で除外する矛盾、構造的必須検査や `required_invariants` の免除、および未知の検査 ID 指定は `load_gate_policy` で拒否する。`external_evaluation = "unavailable"` とする場合は理由と `uses_holdout = true` が必須。
- **静的 import 解析の位置付け**: `reserve_cv` は宣言済み `.py` ファイルの AST から `transformers`/`timm`/`safetensors` の import（`if TYPE_CHECKING:` は除外）を補助検出し、`uses_pretrained_model = false` かつ `not_applicable.model_load` 不在の矛盾を拒否する。ただし動的 import・共通ヘルパー経由・別ライブラリ・subprocess は検出できないため、特定 import の不在をモデル不使用の証明とはしない。

### 検査対象結合・失敗永続性・原子的キャッシュ・再検証レベル

- **検査対象の結合と失敗永続性（`CheckRecorder`）**: `reserve_cv`（および `create_export_recorder`）は run / 予約 / ソース / 入力契約へ結合した `CheckRecorder` を発行する。失敗や例外は永続記録されるため、呼び出し側が例外を捕捉して処理を続けても、重複 ID で上書きしようとしても、構造的必須検査 ID と衝突させても、別 run の recorder を流用しても公開は拒否される。`subject_paths` で渡したファイルは検査前後と公開時に再ハッシュされ、`verify_parity` は `bool`・符号付き/符号なし整数・固定長文字列を厳密一致比較（float 変換しない）、`float`・`complex` は許容差比較、未対応 dtype は拒否し、比較実体のハッシュ（`left_sha256` / `right_sha256`）を証跡へ封印する。なお、任意のカスタム validator のドメイン上の正しさや申告された処理境界の実際の時系列自体は自動証明できないため、正常対照・異常対照テスト（targeted mutation）とレビューで補う。
- **外部資産と派生キャッシュ（`PinnedAsset` / `DerivedAssetStore`）**: `PinnedAsset` は `hash_origin` で `upstream_pinned` と `local_observed` を区別し、`stage_pinned_files` で宣言ファイルのみを隔離複写する。`DerivedAssetContract` は既存の `SourceSpec` を再利用して生成コード・依存モジュール・設定を契約化し、`snapshot()` に出力ファイル名だけでなく `output_contract` 全体（スキーマ・カスタム `ValidatorContract` 契約）を含める。`DerivedAssetStore` は排他ロック取得後および生成完了後・`CURRENT` 更新直前に上位原本と生成契約を再照合し、生成途中の原本・コード・設定・出力契約変更を拒否して以前の正常世代を保護する。キャッシュヒット時にも上位 `PinnedAsset`・生成契約・出力ハッシュ・出力スキーマを全照合し、同一契約での値不一致や不完全公開（`CURRENT` 欠落・世代不一致・`.tmp-*` 残存）は黙って再計算せず即拒否する。既定（`lock_timeout_sec=0.0`）は同時生成を `FileExistsError` で明示拒否し、`lock_timeout_sec > 0` で先行完了待ち・ヒット再利用を行える。
- **再検証の保証レベルと契約結合**: 公開時の `ArtifactContract`（スキーマ・役割・`ValidatorContract`）、`valid_masks`、`ReconcilerContract` / `ReconciliationPolicy` の決定的な契約指紋を v3 `assurance` に封印する。正式契約（v3 `publish_*`・`DerivedAssetContract`・`audit_mode="published_contract"`）で使用するカスタム検証器・再構築器は、`SourceSpec`（`GeneratorSpec`）とモジュールトップレベルのクロージャなし関数を結合した `ValidatorContract` / `ReconcilerContract` に限定し、定義ファイル・依存ソース・関数定義ソース・デフォルト引数・実効設定（`settings`）・外部参照ファイルの内容ハッシュ（`input_paths`）の決定的な指紋を共通基盤側で計算・検証する（関数がキーワード引数 `settings` または `input_paths` を受け取る場合は読み取り専用 `MappingProxyType` として明示注入する。`MappingProxyType` は辞書の変更防止であり、参照先ファイルのバイト列は固定しない。入力ファイルの内容 SHA-256 は `ValidatorContract.snapshot` / `ReconcilerContract.snapshot` が採取し、公開処理は成果物生成の直前と検証完了の直後にその指紋を再照合する。`published_contract` の再監査も、渡された契約の `snapshot()` を公開時指紋と比較する。単独の `ValidatorContract.__call__` は呼出直前にファイルを再ハッシュしない。ファイル内容と成果物の意味的な不一致は、各 validator / reconciler が検出する。lambda・ローカル関数・クロージャ・callable instance・未ラップ関数等の追跡不能な動的 callable は `audit_mode="custom_audit"` 等に限定し、正式契約では拒否する。なお、環境変数・非宣言グローバル状態・外部副作用は自動追跡対象外）。公開処理（`publish_gated_cv` / `publish_export`）では、開始時に採取した契約指紋を成果物生成直後・検証完了直後・封印直前に再照合し、実行途中の契約・マスク・設定変更を拒否する。`audit_cv_run` / `audit_export`（および `verify_cv_run` / `verify_export`）も既定の `audit_mode="published_contract"` で実行前後ともに公開時と同一の契約・マスク・照合ポリシーであることを検証し、弱体化契約や検証途中の契約変更を拒否する。別契約で追加監査する場合は `audit_mode="custom_audit"` を明示指定し、`level="custom_audited"` として `semantic_reverified` と区別する。保証レベルは次の 4 区分とする。
  1. `sealed_identity`: 封印済み証跡・全ファイルハッシュ・推移的依存・親実行契約ハッシュ（および CV では OOF 再採点）の一致。
  2. `semantic_reverified`: 上記に加え、公開時と同一契約による全成果物スキーマ再検証と全封印証跡の再構築照合を完了した状態。公開時にのみ実行し再実行していない `model_load`・`pre_postprocess`・パリティ等の項目は `unverified_aspects` に `not_reexecuted:<name>(<kind>@<boundary>)` として明示される。
  3. `custom_audited`: `audit_mode="custom_audit"` で別契約を用いた追加監査を実施した状態（`require_level="semantic_reverified"` は満たさない）。
  4. `reproduced_from_inputs`: 原始入力データからの再学習・再推論（`verify_*` では自動実行せず `unverified_aspects` に明示する）。
- **降格・弱体化対策と低レベル経路保護**: `reserve_cv`・`publish_gated_cv`・`publish_export` は `quality-gates.toml` を単一読み込みして解析バイト列と `policy_hash` の整合性を保ち、最初の v3 予約後であっても予約時と公開時（および export 開始時と封印直前）のゲートバージョン・ポリシー不一致をバージョン別分岐や書込み前に拒否する。既存 v3 run 保有コンペでの降格も拒否する。さらに `RunStore` は `reserve` 時にゲート状態を `Reservation.gate_mode` へ結合し、v3 公開済み run を持つコンペでマーカーが削除された場合の低レベル `reserve` / `publish`、およびマーカー存在時に予約してから削除して低レベル `publish` を呼ぶ誤使用を拒否する（呼び出し元モジュール名検査を含め通常の API 誤使用防止であり、任意コード実行権限者に対するセキュリティ境界ではない）。PR 上での `quality-gates.toml` の削除・降格・必須不変条件削除・特性フラグ弱体化・適用除外追加・外部評価降格は、CI（`.github/workflows/ci.yml` の `pull_request`、checkout の `fetch-depth: 0`、`shell: bash`）が `python -m kumite.policy_check` を実行して検出する。検出、理由の申告、人間の承認は別である。`QUALITY_GATE_WEAKENING_ACK: <相対パス> | <10文字以上の理由>` を PR 本文（`PR_BODY`）または比較範囲のコミットメッセージに書くと `reason_declared` として記録されるが、検査は失敗のまま終了する（標準エラーに `human_approval=not_inferred`）。不正な TOML は理由申告の対象にならず、同じく失敗する。2026-12-08（JST）時点で `main` のブランチ保護は無効で、必須ステータスチェックも無い。人間レビューを GitHub の規則では強制できないため、弱体化を検出した PR は CI を失敗させ、その失敗を見た人間が別途判断するまでマージしない。ACK の存在を人間の承認とは報告しない。実 GitHub Actions 上でのこのステップの成否は、この改訂時点では未観測である。ローカルの bash 再現は Actions の結果ではない。
- **分析 provenance（`AnalysisManifest`）**: 報告書や知見カードの主要定量集計は `write_analysis_bundle` で軽量 JSON（Git 管理可、大容量配列は `outputs/` 管理外として `external_outputs` にハッシュのみ記録）へ保存する。`audit_analysis_bundle` / `verify_analysis_bundle` は、入力・コード・保存結果ハッシュの一致確認（`level="analysis_identity"`）と、`recompute` コールバックで原始成果物から集計結果全体を再構築して照合する検証（`level="analysis_reproduced"`）を明示区別する。`policy.unrecomputable` に未再計算項目が含まれる場合は完全再生成済み（`analysis_reproduced`）とみなさず `level="analysis_identity"`（`results_recomputation_partial`・`unrecomputable_results:<key>`）として扱い、`require_level="analysis_reproduced"` を拒否する。また `external_outputs` が存在する場合はハッシュ照合（`external_outputs_hash`）と再生成を明確に区別し、`unverified_aspects` に `external_outputs_recomputation` を明記する。既存 v1/v2 コンペの読み取り専用再監査にも履歴不変で利用できる。

### 分析証跡の標準経路

1. 計算は読み取り専用の関数にする。運用設定、事前計画、実際に読み込むデータ・active split から期待入力を組み立てる。選定後の分析では `verify_selection(cv_store, plan, receipt, assess)` が返した勝者を使う。比較・監査対象の CLI 指定は最終勝者の決定に使わない。
2. 対象 run ごとに `record.data_hash`・`record.split_hash` を、その run のために復元したデータ・分割と照合する。OOF、checkpoint、前処理情報など実際に読む成果物は `RunStore.input_hashes` で証跡に結合し、`artifact_path` / `load_array` で開く。run 外の原本は `PinnedAsset` や `checked_bytes`、既存キャッシュは `DerivedAssetStore.verify_cached` で照合する。世代・安定した資産キー・digest は `parameters` の一部として記録し、verify でも実入力から再解決する。`external_outputs` の期待集合は、分析設定と予定した出力パスから独立に決め、`external_root` からの相対パスと現存ファイルのハッシュで構成する。出力がなければ空マッピングとする。
3. write は新規の出力名を求め、既存パスは `write_analysis_bundle` の呼出前に拒否する。以下の逐次例は単独 writer が前提。`exists()` と書込みの間には競合窓があり、共通 writer の原子的置換は排他的作成の保証を持たない。並行公開が必要な入口では独立した出力名・単一 writer による運用、または既存成果物を上書きできない出版方式を設計する。
4. verify は既存 manifest を `audit_analysis_bundle` に渡す。保存済み manifest の `input_runs`、`parameters`、`external_outputs` を期待契約の唯一の出所にせず、コールバックで独立に再構成する。外部出力は期待集合とハッシュを照合する。ファイルを読み取るハッシュ照合と、出力生成処理を再実行して再現する検査は別である。results の全体再生を主張する場合は `require_level="analysis_reproduced"` とし、`unverified_aspects` も報告する。verify の成功・失敗にかかわらず manifest、run log、receipt、export、キャッシュを更新しない。欠損時は再生成や再学習を呼ばず、欠損対象と検証できない範囲を示す。訂正や追加監査には別の分析 ID・出力パスを使う。

```python
# compute() は事前計画と、照合した実データ・成果物から AnalysisManifest を組み立てる。
def write():
    if analysis_path.exists():
        raise FileExistsError(analysis_path)
    write_analysis_bundle(analysis_path, compute())


def recompute(saved):
    expected = compute()
    if (
        saved.analysis_id != expected.analysis_id
        or saved.competition_id != expected.competition_id
        or saved.input_runs != expected.input_runs
        or saved.code_files != expected.code_files
        or saved.external_outputs != expected.external_outputs
        or canonical_json(saved.parameters) != canonical_json(expected.parameters)
    ):
        raise ValueError("分析入力契約が違います")
    return expected.results


report = audit_analysis_bundle(
    analysis_path,
    cv_store=cv_store,
    repo_root=repo_root,
    external_root=external_root,
    recompute=recompute,
    require_level="analysis_reproduced",
)
```

実行可能な例は [`test_reference_analysis_write_and_read_only_verify`](../../tests/test_quality_gates.py#L3321)。派生資産の既存世代を照合する API の対照は [`test_p2_2_derived_asset_store_rejects_mid_compute_mutations_and_preserves_prior_generation`](../../tests/test_contracts.py#L929)。

### 選定と隔離 holdout の採点順序

- **新規 export の生成**。事前に固定した `SelectionPlan` から `select_runs`、`write_selection` で完全な receipt を保存し、`publish_export` に渡す。公開 API は receipt 全体と候補の証跡・勝者ソースを確認してから `write(stage, winner)` を呼ぶ。選定済みの構成を用いた隔離 holdout の予測と採点はこの callback 内で行える。予測と採点証跡を `ArtifactContract.roles` で宣言し、予測・正解などから証跡を再構築する reconciler を渡す。この時点で公開済み export は不要。
- **公開済み export の事後分析**。下記の順で現在の選定と封印された選定を照合する。候補 CV 証跡と勝者のデータ／分割も照合し、公開時の `ArtifactContract`、reconciler、マスク、照合ポリシーを用いて `audit_export` を通す。事後分析の scorer はこの後に呼ぶ。意味監査の reconciler による公開時スコアの照合は、現在の選定との結合確認後に実行する。別契約による追加監査は公開時の契約や verdict に上書きしない。
- **提出物の意味照合**。提出 CSV の ID・順序・値、または復号した原寸 RLE を、検証済み入力とモデル・後処理による期待予測に照合する。明示した丸め規則やマスク同値性を使う。数値範囲、列構造、モデルの reload parity はそれぞれ検査し、提出自体の値の照合も含める。重み・閾値・リプレイ入力の依存は契約に含める。

```python
selected = verify_selection(cv_store, plan, current_receipt, assess)
sealed = exports.artifact_path(export_id, "selection.json")
if verify_selection(cv_store, selected.plan, sealed, assess) != selected:
    raise ValueError("export の選定記録が違います")
winner = cv_store.record(selected.winner)
exported = exports.record(export_id)
if (exported.data_hash, exported.split_hash) != (winner.data_hash, winner.split_hash):
    raise ValueError("export のデータまたは分割が違います")
for candidate, digest in selected.evidence.items():
    if exported.inputs.get(f"cv:{candidate}/cv_evidence.json") != digest:
        raise ValueError("export の候補証跡が違います")
audit_export(
    exports,
    export_id,
    artifact_contract=contract,
    reconcilers=reconcilers,
    require_level="semantic_reverified",
)
# ここから事後分析の採点を実行する。
```

実行可能な例は [`test_reference_export_binds_selection_before_holdout`](../../tests/test_quality_gates.py#L3464)。公開時の holdout 役割・照合契約は [`test_p1_4_holdout_requires_prediction_and_evidence_roles_and_reconciliation`](../../tests/test_quality_gates.py#L2379) でも直接検査している。

### データ・分割・推論の境界

- **Active split**。分割を生成した時と読み込んだ時に、対象 ID の型・範囲、fold 内の網羅性・排他性、fold 間の OOF 被覆、group/time の制約、意図した除外集合と理由を検査する。たとえば時系列の warm-up は除外理由と採点集合を固定する。検査・ハッシュ・学習・`dense_oof` に同じ分割を渡し、検証時は対象 run の分割を復元する。診断 split に対して主 split の成功を流用せず、実行対象に適用できる契約を事前に宣言する。
- **資産の実消費**。ルートやパスを先に検査するだけで済ませず、`checked_bytes(path, expected_sha256)` が返したバイトを decode する。大きな資産は検査済み世代の固定と、実際にその世代をロードしたことの照合を設計する。初期重みの暗黙取得も外部原本として扱い、ロード時の不足・余剰・共有構造を検査する。cache は上位入力・生成契約・値のスキーマを確認してから同じ世代を使い、verify の入口では `get_or_compute` を呼ばない。
- **生入力・生出力**。非整数 ID の整数化、クリップやフィルタ、確率変換で不正値が隠れる前に検査する。保存予測・提出スキーマの検査は別境界で行う。正常入力ではローカルと配布経路の parity を検査し、異常入力では両経路が同じ不変条件の違反を拒否して成果物を公開しないことを確かめる。例外の文言や型を揃える必要はない。
- **ラベル独立性**。外側検証ラベルは採点に用いる。変更しても学習特徴、early stopping、checkpoint・温度・閾値の選択、予測が変わらないことを検査する。内側 OOF では、中心化・SVD・スケーリング・統計量作成のうちラベルに依存する fit を内側学習行で行い、内側検証ラベルの変更がその行の特徴量・対象となる判断に戻らないことを確認する。`check_label_independence` の観測値には実際の学習経路を反映させる。

分割の同一性と検証済みバイトを消費する例は [`test_reference_uses_active_split_and_checked_input_bytes`](../../tests/test_quality_gates.py#L3621)。ラベル独立性や失敗時の recorder 契約は [共通テスト](../../tests/test_quality_gates_v3_pilots.py) も参照する。ここでの参照テストは v3 API の組合せを合成データ上で実行する。group/time の妥当性、同一 checkpoint 上の推論、RLE 復号、モデル選択の独立性などは各コンペの本番入口のテストで確認する。

### 最小利用例（v3 CV）

```python
# check_raw_predictions は raw_preds を検査し、違反時は例外を送出する。
with reserve_cv(
    store, "E01", source, inputs, plan, dependency_contracts={"E00": parent_contract}
) as (reservation, start):
    assert start.recorder is not None
    start.recorder.run(
        "pre_postprocess",
        kind="invariant",
        boundary="pre_postprocess",
        subject_hashes={"data_hash": data_hash, "raw": array_sha256(raw_preds)},
        check=check_raw_predictions,
    )
    publish_gated_cv(
        store,
        reservation,
        record,
        write_outputs,
        source=source,
        before_training=start,
        assess=assess,
        artifact_contract=cv_contract,
        valid_masks={"oof.npy": valid_mask},
    )
```

依存 run を含む v3 CV の実行例は [`test_v3_end_to_end_cv_dependency_export_and_reverification_levels`](../../tests/test_quality_gates.py#L769)。
