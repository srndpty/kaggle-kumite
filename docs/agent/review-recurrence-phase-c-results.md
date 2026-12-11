# 横断レビュー再発防止 Phase C 成果報告

作業ブランチは `codex/review-recurrence-phase-c`。分岐元は PR #85 を取り込んだ `origin/main` の `9b2e685`。Phase A の監査と Phase B の成果報告を根拠に、RR-02 と RR-05 のみ監査 API を opt-in で拡張した。独立した合成パイロットを既存の参照テストに組み込み、既存コンペの学習・選定・提出・再封印は行っていない。

## パイロットと失敗モード

| パイロット | 独立対照と実測 |
|---|---|
| RR-02 / #078 相当 | モデルの scale が同じでも学習 epoch が異なる checkpoint を二つ公開し、同じ run の別 checkpoint を指定する改変を拒否した。同じ OOF の別 run、data/split hash の各差、コードファイルの一部欠落・差替え、出力集合の一部欠落、results 差も個別に検査した。 |
| RR-02 / #087 相当 | 同じ閾値に decode される二つの外部ファイルを用意し、decode 後が同じでもパス・digest の差を拒否した。設定、分析 ID、コンペ ID、出力パスの差替え、資産欠損、不完全な期待契約を個別に拒否。意図的な外部出力なしは空集合で成功した。 |
| RR-05 / #076 相当 | 数値 CSV と保存 holdout 予測を独立な期待予測に照合。 |
| RR-05 / #078 相当 | RLE CSV を復号し、4画素の期待マスクと保存 holdout 予測を照合。 |

両 export パイロットで、winner-only receipt、同 winner の別正式 receipt、同じ候補名で異なる CV 証跡、候補依存の欠落、データ／分割の差、必要な意味契約の不足をそれぞれ拒否し、reconciler と事後 scorer の未呼出を確認した。公開時は選定検証後に生成 scorer と reconciler、事後は結合後に reconciler と scorer の順で呼ばれた。正しい receipt で意味検査だけが失敗する場合は、reconciler の呼出を観測し、事後 scorer の未呼出を確認した。

分析の合成負例は、既存ファイルを指す自己整合した manifest として作成した。結果が同じでも、従来の引数なし監査では `analysis_identity`、期待契約付き監査では拒否となった。export でも、合成 fixture の候補 CV 証跡を依存集合から外し、封印とログの整合を保つと、従来の意味監査では reconciler に到達した。期待選定付きでは到達前に拒否された。

Phase B の比較から `external_outputs` を除く変異は欠落を見逃し、`audit_export` を選定照合の前に移す変異は reconciler を呼び出した。Phase C でも共通比較から出力集合を除く変異と、期待選定の結合を reconciler 後へ移す変異を実行した。前者は負例が通過したため `DID NOT RAISE`、後者は呼出列が `['reconcile']` になったため参照テストが失敗した。変異は復元済み。

## A/B/C の比較と採用

| 方式 | RR-02 | RR-05 |
|---|---|---|
| A. Phase B の標準パターン | 入力解決と結果計算を柔軟に組める。2つの入口で6フィールドの手動列挙が必要で、出力集合の比較漏れを変異で再現した。 | receipt の再検証、data/split、依存、意味監査の順序を各入口が管理する。Phase B の例は封印 receipt の照合のため候補 OOF を二度再採点した。 |
| B. 既存 API の小さな共有 helper | 比較列挙は共有できるが、既存監査の `recompute` 内または別呼出での結合が残る。完全性の確認前に実ファイルを読まない保証まで持たせるなら、manifest の解析と既存検査を重ねるか、監査への hook が必要。 | helper を経由する入口の順序は固定できるが、`audit_export` を直接呼ぶ入口では従来の見逃しが残る。封印済み情報と推移的依存の既存監査を共有するには helper と本体の受け渡しが必要。 |
| C. 既存監査の任意引数 | 保存 schema が持つすべての契約キーを共通側で比較。呼出側は独立な入力解決と results の計算に集中できる。既存 manifest の読み直し不要。 | 封印・推移的依存の既存検証の直後、schema validator や reconciler の前に結合を固定できる。候補の追加再採点ゼロを観測した。 |

両方に C を採用した。必要なのは別サービスや別公開経路ではなく、既存の監査中に完了させる順序と比較項目の完全性だった。再現した見逃しは共通 API の異常対照で検出でき、既存呼出に任意引数を強制する必要はない。

## API・保証・後方互換性

- `audit_analysis_bundle(expected_inputs=...)` の `AnalysisInputContract` は `analysis_id`、`competition_id`、`input_runs`、`code_files`、`parameters`、`external_outputs` が全部必須。空の外部出力は明示的な空マッピング。実行時も項目集合と正規 JSON を照合し、ファイル照合と results の既存 reconciliation を続ける。成功時に `expected_analysis_inputs` を記録する。結果計算は照合成功後に一度だけ起動し、入力契約不一致では起動しない。実際の入力発見、契約の独立性、外部出力生成の再現性は呼出側の責務。
- `audit_export(expected_selection=...)` には、同じ CV Store の `verify_selection` が返した未変更の `Selection` を渡す。選定照合の由来と正規化した内容を実行時だけ保持し、封印 receipt 全体、勝者の data/split、全候補の CV 証跡と export 依存を照合する。手製の同値なオブジェクト、別 Store 由来、確認後に編集した scores を拒否した。Python プロセス内の任意コードに対するセキュリティ境界ではない。従来の推移的依存監査を再利用し、`expected_export_selection` を記録する。意味監査を要求した opt-in 呼出に必要な契約が不足している場合、reconciler の起動前に拒否する。
- v1/v2/v3 の従来呼出と選定 JSON・分析 JSON の書式、`AnalysisVerificationReport`／`VerificationReport` の保証水準は維持。たとえば期待分析契約だけでは `analysis_reproduced` を得られず、外部出力ハッシュ検査は `external_outputs_recomputation` の未検証を解消しない。期待選定の照合は過去の公開時点の検査として扱わず、現時点の追加監査として記録する。全コンペに適用を強制する仕組みは追加していない。
- 正常・異常の監査直前後で合成ツリーのファイル、ディレクトリ一覧、バイト列を比較した。合成負例の再封印は監査外で行い、終了時に元に戻した。Phase A/B 文書、既存コンペ、ログや historical verdict、CI 設定に変更なし。

## RR-01〜RR-16 と Phase D

| ID | Phase C 後の状態 |
|---|---|
| RR-01 | 逐次 write/verify の Phase B 方針を維持。並行 writer は見送り。 |
| RR-02 | 完全な期待分析契約の opt-in 強制と2パイロット。 |
| RR-03 | 実入力解決と資産照合の参照を維持。原本の自動発見は範囲外。 |
| RR-04 | 従来の完全 receipt 検証を再利用。 |
| RR-05 | 期待選定との opt-in 結合、reconciler 前ガード、2パイロット。 |
| RR-06 | 数値 CSV／RLE の対照を参照テストで維持。コンペ共通の指標ゲート化は見送り。 |
| RR-07 | Active split と期待データの照合を参照。コンペ固有 loader は維持。 |
| RR-08 | 外側／内側ラベル独立性の既存ガイドを維持。 |
| RR-09 | raw 境界・配布経路の既存ガイドを維持。 |
| RR-10 | 固定予測／checkpoint、実効学習予算の対照をガイドに追加。 |
| RR-11 | 独立グループの paired resampling の対照をガイドに追加。 |
| RR-12 | 順位と較正の区別・単調変換の対照をガイドに追加。 |
| RR-13 | 既存の観測と因果解釈の区別を維持。 |
| RR-14 | 共通評価集合・段階間採用規則・P6全敗／比較不能の例を追加。 |
| RR-15 | 試行 ID の分離・任意成果物保存の既存方針を維持。 |
| RR-16 | 歴史証跡の保存、追加監査と公開時点の保証の区別を維持。 |

Phase D では新規コンペの事前計画で比較単位・外部資産の実入力と期待出力集合を固定する。分析では `expected_inputs` と純粋な results 計算を分け、最終 export では公開時の holdout と事後監査を分離する。事後 scorer は `verify_selection → audit_export(expected_selection=...)` の成功後に実行する。同値結果の入力差替えと、reconciler が起動しない選定破損をコンペ入口で負の対照にする。既存成果物の遡及対応は行わない。

## 検証結果と見送り

Windows の Ruff・整形・pyright と参照テスト19件（分析16、export 2、既存 active split／消費資産1）が成功。WSL の同一環境比較と無除外チェックは下記のとおり。

- Ubuntu 22.04 WSL2、Python 3.12.16、ロック済み依存と CPU 版 PyTorch の独立コピーで `./dev.ps1 check` を無除外で実行し、終了コード 0。Ruff・整形・pyright、共通273件、79コンペの1278件が成功。3件は既存条件による skip。Windows で再現済みの symlink／Bash 問題は、この Linux 実行では発生しなかった。Phase B.1 と同じく、#033 のみ既存テストの並列度調整（`OMP_THREAD_LIMIT=2`）を使用した。
- #092 の対象テストを同じ WSL checkout・依存・スレッド条件で、`9b2e685` と Phase C を交互に各3回比較した。基点は失敗 `1.770e-05`、成功 0、成功 0。Phase C は成功 0、成功 0、失敗 `2.602e-05`。両方で既存の失敗を再現し、原因は未確定。無除外 `dev check` 内の #092 は15件成功した。テスト・閾値・CI は変更していない。
- レビュー承認前のため commit・push は行わず、Phase C の GitHub Actions 実行は未確認。上記は WSL のリポジトリ標準コマンドの結果。

並行 writer の排他的公開、run store・証跡 schema・v4、既存コンペの一括適用、任意コードの holdout アクセス強制、#092 のテスト変更は見送った。AGENTS.md の標準経路と逸脱時の規範は既存記述で対象を覆うため追記していない。Phase D はレビュー承認後の対象で、今回の変更には含まれない。

## マージ前の Selection 直列化確認

- 共通 `Selection` の型参照、`select_runs`／`verify_selection` の返り値から、`asdict`、JSON、pickle 等の直列化経路を確認した。該当語を含む Python 103ファイルの構文検査と呼出箇所の確認で、共通 `Selection` を汎用 serializer に渡す経路は見つからなかった。同名のコンペ固有辞書・TypedDict は共通型と別である。
- receipt と export に封印する `selection.json` は `write_selection` が従来の `plan`・`winner`・`scores`・`evidence` だけを出力する。基点 `9b2e685` と Phase C の実装で合成 v3 receipt を相互検証し、検証済み・未検証の出力を含めてバイト一致を確認した。既定計画と設定付き `mean_fold` 計画でも基点と一致。選定・holdout の関連テスト15件が成功した。
- 汎用の `dataclasses.asdict` には実行時の `verified_receipt` が現れる。共通型を直接 `json.dumps` に渡す操作は基点・Phase C とも非対応である。リポジトリの永続化経路は `write_selection` を通るため、製品コードの追加変更は行っていない。
- #092 の既存失敗は別の調査候補とし、原因は未確定。Phase D は独立した共通基盤開発として開始せず、Phase C を取り込んだ main から今後の新規コンペで運用を検証する。
