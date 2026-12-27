# Phase 3A　監査台帳の読み方

[レビュー修正後の集計と判定差分](audit-review.md)

## 実行

事前に依存を導入したリポジトリ直下で実行する。PowerShell の dev は uv のオフライン・同期なしで起動する。監査中は学習・提出・Kaggle 照会・run 予約・ファイル補完を行わない。入力側の実験を止め、保存ドライブを接続してから読み取る。Windows の junction と WSL のマウントは別に確認する。リンク先を探して切り替えたり移動したりしない。

```powershell
./dev.ps1 audit --competition 061
./dev.ps1 audit --competition 018 --level integrity
./dev.ps1 audit --competition 100 --level analysis --audit-id santa-check-01
./dev.ps1 audit --all --level inventory
```

番号か全件の一方を指定する。全件は inventory 限定。監査 ID は英数字、ハイフン、下線の1〜80文字。省略時は UUID。既存 ID は未完了の場合も再利用しない。

| 終了コード | 意味 |
|---|---|
| 0 | 対象すべてが要求水準を満たした。範囲外の未確認は残り得る |
| 1 | 調査を完了。少なくとも1件で不一致または必須証拠不足 |
| 2 | 引数、ID、カタログ、入出力または検査処理の異常。個別 ERROR の場合、他の対象は継続 |

## 出力契約 v1

`tmp/audits/<id>/` は Git 管理外。監査自身が書くのはこの新規ディレクトリのみ。集計を読む前に最後に作られる complete.json とそこに記載した4ファイルの SHA-256 を確認する。存在しなければ中断扱い。完走と合格は別に判定する。

| ファイル | 内容 |
|---|---|
| execution.json | schema、audit_id、level、対象、UTC 開始・終了、Git HEAD、作業ツリーの共通 Python、dev.ps1、依存定義、正本、進捗表の実ファイル SHA-256。未コミット版は HEAD だけで識別しない |
| ledger.json | カタログ順のレコード配列。各レコードの hashes に実際に指紋を採った証拠のリポジトリ相対パスと SHA-256 |
| summary.json | catalog、targets、experimented、log_lines、unique_runs、roles、eligibility、export_runs、known_export_refits、契約別、進捗別、外部評価別、項目状態別、met、requested_met、errors。official_rate は Phase 3A では null |
| exceptions.md | 不一致・処理異常と未確認の一覧。範囲外の未実施項目は台帳にのみ記載 |

### レコード

- number と slug の組を主キーとする。title、category、historical_status は当時の記載。requested_met は今回の結果。checks は item、status、reason、required を持つ配列。未確認時は reason と missing、broken を参照する。値がないフィールドは未観測でありゼロを意味しない。
- contract は未導入が 0、導入済みは 1〜3。scope、v3 の適用条件、storage のリンク・接続、runs_lines、exports_lines、checked_files を保存する。
- runs と exports は別の配列。id はコンペ内かつ各配列内で一意。competition_id は原表記を残す。番号2表記、ディレクトリ名、slug を**現行ディレクトリ内のみ**で照合する。旧枠の走査や数値だけのディレクトリ検索をしない。行数は破損行も含む。実験済みは解釈可能な run が1つ以上の現行枠。重複 ID は不一致とし初出だけ集計する。
- 各 run に metric、greater_is_better、seed、データ・分割の版とハッシュ、score、late_score、location、artifacts（ログ宣言値）、evidence の有無、確認できた evidence_version を持つ。実測ハッシュは hashes と区別する。ログ本文・ユーザーの絶対パス・モデル・配列は台帳へ複製しない。
- eligible は特定した選定に含む・含まない・不明の三値。role は基準、比較、初回提出、診断、追加 seed、再試行、ダミー、候補、独立最終学習、未分類を区別する。#018・#061・#100 の事前計画、実行設定、仮説、当時の報告書を根拠に解釈する。comparison はこの範囲で基準を除く独立比較構成数。候補順で基準が決まらない他形式は candidate に留める。追加 seed は診断計画と実際の seed・recipe が一致したもの。#100 の旧対照は README の旧 CSV 記録も参照。全量再学習を伴うことが分かる #018・#061 の export は full_refit で識別し、CV 件数に加算しない。unknown を比較数に足さない。
- selection は選定と計画の相対パス、候補、勝者、指標、方向、許容差、採点方式。段階選定は stages に分ける。export_winner は照合できた final だけ。external の events には役割・提出 ID・状態・Public・Private・対象 run・結果を保持する。method は保存値の確認。公式再照会は実行しない。alternative は公式不能、選定からの隔離、再生の3条件、replay は対象件数等の保存値。

## 保証水準

| 検査 | 実施すること | 保証範囲外 |
|---|---|---|
| inventory | カタログと進捗、ログ解釈、存在・非空、宣言済みの選定と保存履歴の軽量照合 | 実体の全量ハッシュ、再採点 |
| integrity | 上記に加え RunStore のファイルハッシュ、参照、記録と証跡、取得可能な計画の封印、final export 結合 | 予測値の意味、漏洩、未対応の個別契約 |
| rescore | 確認済み3形式の既存入口で選定を再検証し、最終候補を再採点。公開時の ArtifactContract、必要な再照合を使用 | 非候補の全再採点、再学習 |
| analysis | 上記に加え主分析を再計算し AnalysisManifest と照合 | 補足分析すべての再現、外部出力の再生成 |
| reexperiment / leakage | 常に未実施 | Phase 3B の個別調査 |

各必須検査の PASS または根拠のある NOT_APPLICABLE を要求する。FAIL は不一致、UNVERIFIED は保存物・対応経路の不足または未実施、ERROR は検査処理の異常。必須外でも FAIL・ERROR は成功に含めない。外部評価の未達自体はローカルの要求水準と分離する。保存スコアとログの一致は再採点の代用にしない。

### 世代別の扱い

- 未導入では標準ログと保存ファイルまで。当時の p0 / none の空 split_hash は未確認。後付けで v3 の要件を課さない。
- v1 は source と証拠、v2 は execution を含む証拠、v3 は gate_version と共通の validate_v3_assurance を利用。現存マーカーの版だけで過去の run に証跡を推定しない。公開 API で再採点なしの CV 証跡単独照合ができないため、integrity は記録の固定部分と保存物一覧の比較に限定する。計画の封印には selection_plan_hash を使う。
- #018 は両選定の再採点と Notebook 用 CSV・スクリプト・保存履歴照合、#061 は両選定とファイル提出・公式一覧の照合、#100 は開発側の選定・隔離 export・全問再生。分析では各自の analysis.py の検証入口だけを使う。コードの許可版は worker.py にファイル名と内容から作った指紋で固定。Python を -I -B で別プロセス起動し、渡す環境変数を制限する。信頼済み作業ツリーが前提であり、任意のコードを封じるサンドボックスではない。
- #066 は段階別の選定記録と最終採用、提出時のチェックポイント監査ハッシュと OOF の保存値を照合。Notebook 再実行や重みの再生成はしない。#088 の承認待ちは進捗表、#091 の形式エラーは保存履歴を根拠にした。その他の独自形式は Phase 3B で専用経路を追加する。

### 外部評価

final_official のみ confirmed_official に含める。#018・#061 は再採点と提出検証まで、#066 は上記の歴史的記録とハッシュの照合までを要求する。final_unverified、baseline_only、dummy_only、submitted_no_score、failed、approval_pending、alternative_verified、alternative_insufficient、unknown は分子に含めない。COMPLETE 単独で採点成功にせず、有限な 0 と未記入を分ける。複数の試行は events で確認する。API から提出 CSV の受信ハッシュや非公開正解を取得した保証はない。

代替は採点不能の記録、選定時の隔離、ローカル再生をすべて確認した場合に限る。#100 は採点失敗した公式サンプル、事前計画の隔離条件、選定と結合した holdout、再生を検証する。実施時刻そのものや他での非記録の評価までは証明できない。進捗表の完了状態には反映しない。

## レビュー後の検査仕様

- 本番の `--all` は 001〜100 の各番号を1件ずつ要求する。slug の重複、進捗表の番号・タイトル・現行リンク・状態別件数・合計の不一致は集計前に停止する。終了コードは 2 で、完成印を残さない。標本用の範囲指定は Python のテスト用で、CLI では指定できない。
- README と report は UTF-8 の BOM を除き、空または空白だけなら FAIL、ファイル欠落なら UNVERIFIED。JSON 構文、必須フィールド、識別子など明示した証跡違反は FAIL。未知の例外は ERROR として検査項目に残す。
- inventory の `saved_winner` はログと保存集計値の両方で照合する。compare_runs でデータ、指標、方向、分割版、分割ハッシュ、fold 数などを確認し、pooled は OOF の保存値、mean_fold は各 fold の保存値の算術平均を使う。大きいほど良い向きに揃え、最良値との差が許容差以下の候補を計画順に先頭から採る。JSON オブジェクトのキー順は使わない。#066 は saved_p4 と saved_p6 を検査し、P4 の損失から P6 の損失を引いた値が 0.002 を超えた場合のみ P6 を採る。未知の規則は未確認とする。
- 各項目の `_cv` は登録済み SHA-256、選定の evidence、非空の CV 証跡本体を照合した場合だけ PASS。実ファイルの欠落時には保存値から確認できた候補を残し、selection は未確認とする。integrity では export の CV 参照元と参照先も検査する。
- 検証プロセスは要求水準までのマーカーが順に揃い、かつ終了コード 0 の場合に成功する。20 は証跡・依存不足、21 は既存検証の不一致、その他の異常終了・タイムアウト・正常終了時のマーカー不備は ERROR。分析中に失敗した場合、完了マーカーのある再採点は維持し、分析の要求は未達とする。
- external.conditions は最終採点の有無、証跡の結合、前提検査の充足を別々に示す。失敗記録に 0 を含む有効スコアがあれば矛盾とする。#100 は事前計画・原本監査・分割・選定・export の参照に加え、開発側と隔離側の ID、重複と全件の網羅、全件 CSV の順序、手順、件数、手数を照合する。alternative の各条件に加え、必須未確認、FAIL、ERROR がないことを代替確認済みの条件とする。inventory だけでは代替確認済みにしない。

### 依存関係と証跡世代

integrity 以上では、Quality Gate があるコンペの全 CV と全 export を対象にする。baseline や独自名の export にも空でない inputs を要求し、すべてのキーが `cv:` で始まることと、各親の CV 証跡への参照を確認する。CV の依存は公開 API の `verify_dependencies` で再帰的に検査する。親の登録、証跡、実ファイル、ハッシュを照合し、自己参照や循環を拒否する。export と CV は別の ID 空間として扱い、v3 の親に封印された依存契約も照合する。親の実ファイル不足は未確認として記録し、参照不足数には重複加算しない。契約導入前のコンペは従来の参照照合を維持する。

証跡の `gate_version` は明示された場合、JSON の整数 3 に限る。3.0 や真偽値も拒否する。キーがない場合に限り、source 内に execution があれば v2、なければ v1 と判定する。宣言された契約版を超える証跡は不一致とし、v3 では assurance の構造と指紋も検証する。
