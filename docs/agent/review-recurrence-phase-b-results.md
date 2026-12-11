# 横断レビュー再発防止 Phase B 実装結果

作業ブランチは `codex/review-recurrence-phase-b`。開始時のローカル `main` は `6718cd7`、分岐元は取得済みの `origin/main` の `fdca3e9`。承認済み [Phase A 監査レポート](review-recurrence-audit.md) は元の #079 worktree の未追跡ファイルを Phase B.1 でバイト同一のまま取り込んだ。未確定のコンペ作業を含めずに実装するため別 worktree を用いた。

## 変更と参照例

| ファイル | 内容と理由 |
|---|---|
| [AGENTS.md](../../AGENTS.md) | 最終 export の規則を選定／隔離 holdout の順序へ統合。標準経路と逸脱時の理由・代替保証・異常対照、外側・内側のラベル独立性、証跡の読み取り専用検証と別 ID での訂正を明記。 |
| [experiment-quality-gates.md](experiment-quality-gates.md) | 分析の write/verify、完全 receipt と公開済み export の結合、実行分割・実消費資産・予測境界の手順を追記。公開時と事後監査で holdout scorer の置き場所を分けた。 |
| [test_quality_gates.py](../../tests/test_quality_gates.py) | 既存の receipt 回帰テストに winner-only 対照を追加。Phase B の参照用に、既存 v3 API で合成 run と export を実際に公開し、標準呼出順を検査。 |
| [review-recurrence-audit.md](review-recurrence-audit.md) | 承認済みの監査記録。RR-01〜RR-16 の定義と根拠を元ファイルのまま保全。 |
| 本書 | 追加した保証の範囲、異常対照の出所、Phase C の判断条件を記録。レビュー差分は worktree 外に出力。 |

| ガイドのパターン | 実行可能な例 |
|---|---|
| 分析の独立計算、write/verify、外部入力と勝者の照合 | `test_reference_analysis_write_and_read_only_verify` |
| 生成時の採点、公開済み export の意味監査と事後採点、提出の意味照合 | `test_reference_export_binds_selection_before_holdout` |
| Active split の再検証と照合済みバイトの decode | `test_reference_uses_active_split_and_checked_input_bytes` |
| 関連する既存 v3 CV・外部資産・派生資産契約 | `test_v3_end_to_end_cv_dependency_export_and_reverification_levels`、`test_p2_2_derived_asset_store_rejects_mid_compute_mutations_and_preserves_prior_generation` |

共通 API の回帰テストは `verify_selection` 単体で不完全な receipt を拒否し、正式 receipt を受理することを固定する。参照テストは v3 の公開・再監査 API とコンペ側の判断を組み合わせた場合の保証。コンペ固有の不変条件は実際の入口で別途検査する。たとえば #078 の donor split と RLE、#087 の notebook 異常入力、#098 の BB 分割の負例は既存コンペ側の証拠として扱う。参照テストはそれらの入口の変更や過去成果物の保証を含まない。

## RR-01〜RR-16 の対応状況

分類は Phase B で到達した主な状態。既存の機械的拒否は Already enforced、組合せの実証は Reference-tested とした。Phase B で新たに全コンペへ適用した機械的強制はない。

| ID | 状態 | 根拠と残り |
|---|---|---|
| RR-01 | Reference-tested | 別 write/verify、逐次の既存宛先拒否、verify 前後のバイト・一覧を検査。排他的出版は未対応。 |
| RR-02 | Reference-tested | results を保つ設定・run・資産の差を独立再計算で拒否。共通の期待入力引数は未導入。 |
| RR-03 | Reference-tested | 読むバイトと照合の結合を実証。実際の timm 初期重み・checkpoint・cache はガイドと既存資産テストに接続。 |
| RR-04 | Already enforced | `verify_selection` は receipt 全体を照合。winner-only を直接検査する回帰対照と分析の使用例を追加。 |
| RR-05 | Reference-tested | 同 winner の別正式 receipt を拒否し、不正な選定・export で事後 scorer を呼ばない。呼出順の遵守が必要。 |
| RR-06 | Reference-tested | 正常な形式・値域の異なる CSV 予測を意味検証で拒否。RLE はガイドと既存 #078 のテストが範囲。 |
| RR-07 | Reference-tested | 同じ OOF 被覆の別分割を実行分割として再検証すると拒否。分割 loader の group/time 検査はタスク側。 |
| RR-08 | Documented | 外・内側それぞれの fit と判断の境界を明記。実モデルの学習経路は個別の異常対照が必要。 |
| RR-09 | Documented | 変換前検査と異常経路の拒否を手順化。正常 parity と失敗動作の一致はコンペ側で確認。 |
| RR-10 | Deferred | 事前計画・依存照合の既存規則を利用。予算や単独対照の標準例は Phase C の候補。 |
| RR-11 | Deferred | 今回は再標本化ルールや共通テストを追加しない。 |
| RR-12 | Deferred | 代理評価の制約は既存文書の範囲。較正・指標・部分集団の追加対照は Phase C。 |
| RR-13 | Documented | AGENTS の既存規範で因果の断定を禁止。人間レビューによる規範であり、コードでの強制は含まない。 |
| RR-14 | Deferred | P4/P6 計画間の採用規則は別途事前定義する。 |
| RR-15 | Already enforced | `RunStore` は同一 ID を拒否し、既存 AGENTS は別 attempt を要求。全レシピでの配線・診断用保存の拡大は別作業。 |
| RR-16 | Documented | 新しい検査を当時の保証に含めない。読み取り専用性は参照テスト、保証水準の違いは既存共通テストで確認。 |

## Negative tests の結果

各行に正常対照がある。新規ケースの失敗結果は期待した拒否としてテストが成功したことを指す。 #078 の `test_p1_2_holdout_gate_and_p2_5_write_verify_separation` は N01・N03〜N07 の一部をコンペ入口で既に検査し、#087 の `test_p7_v2_analysis_overwrite_and_input_mismatch_rejected` は分析入力と上書きを検査する。これらのコンペテストは変更せず、標準呼出順の参照ではモデル学習を含まない合成 fixture を用いた。

| ID | 再利用／追加の判断 | 正常対照と異常対照 |
|---|---|---|
| N01 | 既存の分析再生成テストは results の差を検出する。設定差は新規参照。 | 独立再現は成功。結果を保った閾値差は入力契約で失敗。 |
| N02 | 既存のハッシュ改変・キャッシュ世代照合は再利用。別の有効入力には新規参照。 | 正しい run と資産で成功。同じ OOF の E01、同じ数値に decode される別ファイルを個別に拒否。 |
| N03 | 既存の winner・候補・score 改変に加え、直接回帰対照を既存テストへ追加。 | 完全 receipt は成功。winner-only は `verify_selection` で拒否。 |
| N04 | 既存 export API は封印と依存を照合。期待選定との比較は新規参照。 | 正しい組は成功。独立した合成ストアで正式に選定した同名 winner の receipt は封印済み選定に対する全体照合で拒否。 |
| N05 | 既存の export callback 未呼出対照を使い、v3 生成時と事後の scorer を新規参照で観測。 | それぞれ正常時に一度採点。不完全 receipt、別の正式 receipt、改変済み export では該当 scorer は未呼出。 |
| N06 | 共通 writer の置換は仕様。上書き拒否は標準呼出順の新規参照。 | 初回作成は成功、同一宛先への再 write は拒否。 |
| N07 | 共通単体テストに加え、標準の分析・export 事後入口の新規参照。 | 成功・失敗双方で保護スナップショット完全一致。資産欠損時にも再生成なし。 |
| N08 | 既存のスキーマ違反と holdout 証跡不一致を再利用し、値域内の誤予測を新規参照。 | 正しい CSV と予測保存物の組で成功。正常 ID／値域の誤予測は独立した期待値との照合で拒否。 |
| N09 | 既存の `dense_oof` hash 不一致を再利用。同じ被覆の別 split を用いる参照を追加。 | 元の分割は成功。別分割の採点器では、同じ行集合でも分割ハッシュ不一致で拒否。別オブジェクトを学習に渡すコンペ入口の誤用まで検出するものではない。 |
| N10 | 既存の `PinnedAsset`／cache 改変テストを再利用し、decode 直前の呼出順を参照で実証。 | 照合した入力のみ decode して成功。期待 digest を別の入力パスに適用すると decode 前に拒否。 |

保護スナップショットは fixture 配下の相対パスと全ファイルのバイト列を比較する。分析 manifest、ログ、receipt、CV・export 成果物、実入力を含む。異常 fixture を作る操作は各スナップショットの前に行った。新規参照の資産は合成バイトで、実コンペキャッシュの verify は行っていない。共通の cache hit・変更拒否は従来の `test_contracts.py` で確認した。

## 遵守に依存する保証と Phase C

分析の期待入力の独立再構成、未宣言入力の把握、照合済みバイトや世代の消費、隔離データを開く箇所、active split を同一オブジェクトで渡すこと、raw 境界とラベル依存の観測範囲は実装者に依存する。標準参照はこれらの実装手順を練習・検査できるが、任意の CLI、モデル、notebook に対する一律のゲートではない。分析の逐次 `exists()` には競合窓があり、writer の原子的置換とは保証が異なる。競合する同一宛先の出版を実際に支援する必要が確認された場合に限り、排他的作成の要求と正常／競合の対照を別途設計する。

| 候補 | 推奨パイロットと具体的な検証 | 採否の根拠 |
|---|---|---|
| RR-02 分析入力契約 | **#078 と #087 のパターン**を独立した合成 fixture で再現。前者は同じ予測を出す fold checkpoint と異なる分割を、後者は同じ特徴値へたどり着く別世代の外部入力を用意。どちらも results 一致で入力差を拒否し、旧 manifest の既存照合水準と新規の独立比較を併存させる。 | 二入口で実装する比較項目と漏れ方が一致すれば、既存 `audit_analysis_bundle` に期待入力を任意で渡す案。タスク固有の入力発見や再構築が主因ならガイドの利用を継続。 |
| RR-05 期待選定と export の結合 | **#076 と #078 のパターン**を合成 v3 export で再現。現在の receipt、同 winner の別正式 receipt、同じ receipt 名の候補証跡差、data/split 差、契約水準不足を切り分ける。生成時の scorer は選定ゲート後、事後 scorer は全照合後という呼出順を別々に測る。#098 の winner-only 読み出しは既存 `verify_selection` を適用する比較対照に使う。 | 同じ binding 検査が二入口で必要で、標準アダプターだけでは漏れが再現したときに限り、`audit_export` の任意の期待 `Selection` を検討。公開時の意味監査や holdout scorer 管理を拡張に含めない。 |

いずれも新しい schema や過去の成果物の再封印を前提としない。Phase C の判定には独立対照の実行結果と重複コードを提示する。

## 検証ステータス

- `dev check` の無除外実行は lint・整形・型検査を通過し、共通テストは 259 件成功、既存 2 件で失敗した。失敗のためコンペテストへは進まなかった。
- `test_validate_artifact_dir_rejects_extra_nested_symlinks_and_dangerous_paths` は Windows の `WinError 1314` により異常対照の symlink 自体を作成できない。`test_ci_bash_snippet_resolves_commits_and_keeps_weakening_red` は Bash 実行で `BASE_SHA` が空となり `git cat-file` が 128 で終了した。MSYS Bash を PATH で優先した再試行も同じエラー。どちらも変更していない既存テストで、再実行で再現した。
- 分離 worktree では既存の Windows 用 uv 環境を再利用し、`PYTHONPATH` で専用 worktree の `src` を指定した。pyright は worktree 内の `.venv` 不在を通知したが、型検査結果は 0 errors、0 warnings。未変更コンペの追加検証状況は下記の補足に記録する。

- 最終差分で Ruff の lint・整形チェックと pyright を通過。変更した `tests/test_quality_gates.py` は 66 件成功（標準呼出順の参照 7 件を含む）。対象コンペは別プロセスで #078 が 8 件、#087 が 6 件、#096 が 14 件、#098 が 9 件すべて成功。#076 は分岐元に含まれず、実コンペテストは今回の対象外。
- 上の既存失敗 2 件だけを `PYTEST_ADDOPTS` で除外した補足 `dev check` は終了コード 0。共通テスト 259 件が成功し、78 コンペのテストスイートを最後まで実行した。各スイートの通常の skip は維持した。無除外の完了条件は、symlink と Bash を動作させられる環境で再確認が必要。

## Phase B.1 最終修正

- RR-02 の標準比較に `external_outputs` の期待集合と各ハッシュを追加した。検証側は分析設定で定めた出力名から再構成する。2件とも現存し保存結果も同じまま manifest から片方だけ除外した負例を拒否した。空集合の対照も成功した。`external_outputs_hash` の確認と `external_outputs_recomputation` の未検証を別々に確認した。
- RR-05 の参照テストは、生成 scorer、正式契約の reconciler、事後 scorer の実呼出を観測する。正常時は生成 scorer → reconciler、および reconciler → 事後 scorer。事後の不完全 receipt・同 winner の別正式 receipt・export 依存不一致では reconciler と事後 scorer がともに未呼出だった。正常 receipt に対する意味照合の失敗では reconciler の実行を確認し、事後 scorer は未呼出だった。`audit_export` を選定の結合より前へ移した targeted mutation は、本来拒否すべき receipt で reconciler が呼ばれたことを検出して失敗した。変異を取り除いた正常系と異常系は通過した。
- `reserve_cv` の既存説明に混入していた生予測検査コメントを除去し、後半の予測境界の例にあるコメントは維持した。
- Windows で Ruff の lint・整形、pyright（0 errors、0 warnings）、変更した共通テスト68件（参照テスト9件）が成功した。無除外時の既知の2件を含め、Linux 側の結果を以下に記録する。

- Ubuntu 22.04 WSL2 の独立コピー（分岐元 `fdca3e9`、PowerShell 7.4.22、Python 3.12.16、`uv sync --locked`、CPU 版 PyTorch）で `./dev.ps1 check` を除外なしで実行した。Ruff・整形・pyright と共通テスト263件が通過。Windows で止まった symlink と Bash の既存テストも通過した。変更前の共通テスト261件との差は、外部出力の欠落対照と空集合対照の2件。
- 初回は #033 で処理が長時間停滞した。実行環境だけで OpenMP の上限を設けると #033 は通過したが、全スイートへの上限適用時は #083 で学習損失が NaN となった。最終試行では #033 にだけ上限2を指定し、他のスイートでは上限を外した。#033 の22件と #083 の50件はこの通し実行で通過した。
- 最終の無除外 `dev check` は #092 の既存 `test_fold_predictions_ignore_validation_labels` が厳密一致検査（最大差 `2.602e-05`）で失敗し、終了コード1。共通テスト後、73コンペのスイートが成功し、74番目の #092 で停止した。#092 と `src/kumite` は分岐元から差分なし。同じ WSL の個別実行では一度15件成功した一方、直後の再試行3回は毎回14件成功・同じ1件失敗だった。差の発生原因は未確定。後続の #093・#094・#096・#098 は WSL の個別実行で通過した。既存テストの無効化・新規 skip・CI 設定変更はなし。

## #092 の基点・Phase B 比較と PR 準備

Ubuntu 22.04 WSL2（カーネル `5.15.167.4-microsoft-standard-WSL2`、x86_64）上の同じ checkout パス・仮想環境で、基点 `fdca3e9` と承認済み Phase B.1 の5ファイルを入れ替えた。Python 3.12.16、PyTorch 2.15.0+cpu、NumPy 2.5.4、pytest 9.2.0（`uv sync --locked`）。両条件で `OMP_NUM_THREADS`・`MKL_NUM_THREADS`・`OPENBLAS_NUM_THREADS`・`POLARS_MAX_THREADS` を2、`OMP_THREAD_LIMIT` と `PYTEST_ADDOPTS` を未設定とした。#092 の `test_fold_predictions_ignore_validation_labels` を別 pytest プロセスで基点→Phase B の順に交互に5回ずつ実行した。#092、`src/kumite`、依存ロックの内容は両条件で同一。

| 試行 | 基点 `fdca3e9` | Phase B/B.1 |
|---|---|---|
| 1 | 成功・0 | 成功・0 |
| 2 | 失敗・`1.770e-05` | 失敗・`2.602e-05` |
| 3 | 成功・0 | 成功・0 |
| 4 | 失敗・`2.602e-05` | 失敗・`2.602e-05` |
| 5 | 成功・0 | 成功・0 |

表の値は失敗時の assertion が表示した最大予測差。成功時は厳密比較のため0。両条件で3成功・2失敗となり、最大差 `2.602e-05` の失敗は基点にも発生した。この失敗は Phase B と切り離し、#092 の再現条件と予測差の発生箇所を別タスクで調査する候補とする。原因は未確定で、今回の比較から非決定性やラベルリークの有無は判断しない。

PR の対象は Phase A 監査記録と Phase B/B.1 の指示・ガイド・テスト・成果報告。PR 作成時点で `origin/main` は #076 の取り込み済み `4d0e3d0` で、Phase B の変更対象に重複はなかった。merge は人間が行い、Phase C は未着手。
