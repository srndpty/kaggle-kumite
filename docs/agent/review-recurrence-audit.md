# Kaggle Kumite 横断レビュー再発防止監査 — Phase A

調査日 2026-12-11（JST）。Phase A の成果物は本書。以下の変更案は承認後の作業範囲を示す。

## 1. Executive summary

再発の中心は、検査対象と実際に消費した対象のずれ、および既存の検証経路を分析・再検証の入口で迂回することにある。#098 の診断分割に主分割の PASS を付けた例、#087 の外部初期重みを資産契約から外した例、#076 のサンプル入力・receipt の結合修正がそれぞれ異なる境界でこの問題を示す。一方、学習予算の交絡、再標本化単位、代理評価の限界は、機械的な同一性とは別の判断を要する。

最優先は、現行 v3 の入口を実装ガイドで統一し、保存済み分析の無変更、勝者の由来、採点前のゲート、検査対象の結合を負の対照で確認すること。共通の拡張候補は、分析の独立に再構成した入力契約と、呼出側が期待する選定に対する export の再監査の二箇所に絞る。既存のローカル実装で十分なら追加しない。v4 移行も既存成果物の再封印も前提としない。

## 2. 調査範囲と限界

基盤の行番号は `5ddf2fc`（作業ツリー HEAD）のもの。ローカル `main` は `6718cd7`、取得済み `origin/main` は `fdca3e9`。この範囲で `src/kumite`、共通テスト、AGENTS.md、docs/agent の基盤差分はない。コミット付きのコンペ参照は当該時点の実装を指す。コンペ番号と PR 番号は別である。

ルート [AGENTS.md](../../AGENTS.md)、追跡ファイルおよび作業ツリーの階層別 AGENTS／Skill の存在、docs/agent の全ファイル（[実験の Quality Gate](experiment-quality-gates.md)）、共通テストと指定コンペの本番入口・テスト・報告・修正 diff を調査した。対象ツリーで階層別 AGENTS やレポ内 Skill は見つからなかった。指示ファイルの履歴は v2 導入 `225a5fd`、v3 文書化 `416ec6a`、新規採用 `03e67ab`、追加修正 `695811d` を確認した。共通保証の検査方針は `tests/test_contracts.py`、`test_quality_gates.py`、`test_quality_gate_v3_adoption.py`、`test_quality_gates_v3_pilots.py`、`test_runs.py`、`test_provenance.py` を参照した。

| コンペ | 確認した記録・差分 |
|---|---|
| #076 Reef | ローカルの未追跡 `comp-076-review.diff`（基礎実装の差分。コメント原文ではない）、`619fc86 → c0db684 → a5bee75 → 2ded1df`。別 worktree のコミットを Git で読み取り。対応 PR やレビュー原文は特定できなかった。 |
| #078 HuBMAP Organ | PR #81（merge `6718cd7`）。`842181e → d05aa6c → f4333d4`、report と `test_comp078.py`。GitHub の review submissions・inline threads は空の応答。修正内容は差分と報告に基づく。 |
| #081 Happywhale | PR #78（merge `109b018`）。`16385df → aede65b → 9096ee1`、`test_gate.py`、report。レビュー原文は試行 ID 分離を指摘（レビュー対象 `aede65b`、元の experiment.py:727）。画像・キャッシュ修正は diff で確認。 |
| #087 BirdCLEF | PR #82（merge `a33947a`）。`07fa1c2 → a778392`、report、`test_comp087.py`。レビュー原文は外部初期重みと Mixup／SpecAugment 単独対照を指摘（元の quality-gates.toml:10、selection.toml:59）。単独対照の追記は確認。外部初期重みの固定完了は確認できない。 |
| #096 Single-Cell | PR #79（merge `61f4c76`）。`a7e2ac1`、`3d591d7 → 12c39cd → 5fef322`、`test_comp096.py` と `test_p6_comp096.py`。レビュー原文は SVD 等を介した内側自己ラベル混入（元の p6_experiment.py:275）。 |
| #098 BELKA | PR #80（merge `86bb7a8`）。`77de2fc → ab6670e → ba531c7`、report と `test_comp098.py`。レビュー原文は実行分割と検査分割の不一致、再検証時の分割復元、分子長の因果断定（元の experiment.py:527・1079、report.md:100）。 |
| 補足 | #079 PR #83（merge `fdca3e9`、レビュー取得結果は空）、`f8e01bf` と `5ddf2fc` の修正、`review-audit.json`・`review-submission.json`・`test_vasculature.py`。#004 と #082 は保存不足の報告例。 |

PR の裏付けは [#78](https://github.com/srndpty/kaggle-kumite/pull/78/files)、[#79](https://github.com/srndpty/kaggle-kumite/pull/79/files)、[#80](https://github.com/srndpty/kaggle-kumite/pull/80/files)、[#81](https://github.com/srndpty/kaggle-kumite/pull/81/files)、[#82](https://github.com/srndpty/kaggle-kumite/pull/82/files)、[#83](https://github.com/srndpty/kaggle-kumite/pull/83/files)。GitHub コネクタでレビューと inline threads を取得した。ローカルの `gh` は認証無効・API 接続エラー、ローカルに `refs/pull` はない。PR の一般会話、外部チャット・非公開レビュー、ローカル未取得の履歴は網羅していない。空の応答はレビュー不存在の証明に使わない。本書は静的監査で、過去の実測値や成果物の再現性を再実行で検証していない。

## 3. 現行の保証と境界

| 入口・仕様 | 現在の保証 | 呼出側の責務 |
|---|---|---|
| AGENTS.md:71–94、ガイド:5–20・94–121、テンプレート `quality-gates.toml` | v3 を新規の既定とし、事前計画、分割、依存照合、境界検査、異常対照、分析証跡を要求。CI の `kumite.policy_check` は弱体化を検出。 | タスクに合う宣言・適用除外と意味検査の定義。ACK は承認を意味しない。 |
| [runs.py](../../src/kumite/runs.py#L114) `RunStore.reserve/publish/artifact_path`（188・213・348） | ID の重複防止、予約結合、ステージから公開、追記ログ、成果物の読出時ハッシュ照合、ゲート低水準経路の誤用防止。 | レシピと試行 ID の分離。何を保存するか、保存済みのどの run を読むかの決定。 |
| [quality_gates.py](../../src/kumite/quality_gates.py#L658) `reserve_cv/publish_gated_cv/audit_cv_run/dense_oof`（658・753・1039・1242） | 計画・ソース・実効設定／データ／分割、依存 run の成果物と期待する `ExecutionContract`、予約時ポリシー、保存 OOF 再採点を結合。 | 実際の読み込みを契約に結合し、分割規則と採点の意味をタスク側で検査。 |
| 同 `select_runs/verify_selection/write_selection`（1310–1355） | 全候補を再採点して比較可能性・事前計画を照合、順序と同点幅で決定。receipt の全体を再選定結果と比較し、新規作成は排他的。 | 分析・親 run の決定にも検証済み `Selection` を渡す。計画外候補の優劣や実験設計の妥当性は判定しない。 |
| 同 `publish_export/audit_export`（1565・1404） | 公開時に receipt を再検証し、候補成果物・勝者ソースを照合して `selection.json` を自動保存（1877）。監査時に封印・依存を照合、公開時と同じスキーマ・再構築契約を渡せば `semantic_reverified`。 | 現在の別 receipt との一致は `audit_export` 自体では確認しない。元の推論・reload 検査の再実行は別途記録する。 |
| [contracts.py](../../src/kumite/contracts.py#L758) `ArtifactContract`・`ValidatorContract`・`ReconcilerContract`・`CheckRecorder`（758・457・1159・1640） | 型・形・範囲・意味検査、設定／入力パス指紋、結果再構築、検査種別・境界・被検査対象・watch の照合。v3 holdout では予測と証跡の役割と reconciler を要求（quality_gates.py:1740）。 | 検査を実際の入力と境界へ配線する。集約スコアの型検査だけでは再構築にならず、一般 parity は同じ拒否動作を保証しない。 |
| 同 `PinnedAsset`・`DerivedAssetStore.verify_cached/get_or_compute`（2141・2456・2492）、[provenance.py](../../src/kumite/provenance.py#L14) `checked_bytes`（22） | 宣言済みの外部原本、派生契約・上位入力・値ハッシュ・スキーマを照合。検証した原本バイトを直接利用可能。 | 自動取得・暗黙ファイルを含む実消費入力を宣言。未登録資産の発見や、別の open が同じバイトを読むことは保証しない。 |
| 同 `AnalysisManifest/write_analysis_bundle/audit_analysis_bundle`（2613・2663・2694） | 記録済み run 成果物・コード・外部**出力**・結果ハッシュを照合。再計算は results 全体を比較し、部分再生は `analysis_identity` に留める。 | writer は原子的に置換できるため出版時の新規限定は呼出側の責務。読取専用経路、期待 parameters・入力集合・データ／分割の独立再構成、run 外入力の照合は現状呼出側。 |
| [checks.py](../../src/kumite/checks.py#L53) `check_label_independence` | 指定したラベル変更に対して指定した観測値の不変性を検査。 | 外側特徴だけでなく早期終了・モデル選択・閾値、内側 fit 全体も対象にする。 |

`sealed_identity`、`semantic_reverified`、`custom_audited` と原始入力からの再実行は別の報告水準。分析の `analysis_reproduced` も `external_outputs_recomputation` が未検証ならその旨を残す。

## 4. 再発の根拠、原因、配置マトリクス

原因コードは **A** 共通保証の欠落、**B** 既存 API の利用不備、**C** 指示・手順不足、**D** 負の対照不足、**E** 実験者の判断。配置番号は **1** AGENTS、**2** ガイド／Skill、**3** 現行 Gate の利用、**4** 最小拡張、**5** 共通テスト、**6** コンペ固有テスト、**7** 任意／見送り。コストは変更面の相対評価（小＝文書または単一境界、中＝複数入口／互換分岐）。件数・効果の量的推計は行っていない。

| ID | 観測・根本原因 | 配置と理由 | 優先・コスト |
|---|---|---|---|
| RR-01 | #096 `a7e2ac1` の旧 `write_and_verify_p7`、#078 `d05aa6c` と #098 `ab6670e` の生成・検証分割。上書き後に照合すると誤差が消える。**B/C/D** | 2,3,6。既存読取 API で分離し、コンペ CLI の副作用を検査。 | 最優先・小 |
| RR-02 | #078 `f4333d4:analyze.py:805` が `input_runs/parameters` の再照合を追加。#096 `5fef322:analyze.py:233` の data 照合、#076 `2ded1df:analyze_reef.py:181` の契約比較、#098 `ba531c7:analyze.py:145` の run 間データ照合。同じ結果でも期待入力と一致するとは限らない。**A/B/D** | 2,3,5,6。既存ハッシュ照合と独立契約を先に使い、重複が確認されたら 4。 | 最優先・中 |
| RR-03 | #078 `f4333d4` の TTA checkpoint／768px provenance、#081 `aede65b` の画像バイト・キャッシュ世代、#087 PR #82 の timm 初期重み、#076 `a5bee75` の公式サンプル。入力の宣言と実消費が別経路。**B/C/D**（分析用の型付き run 外入力は **A**） | 2,3,5,6。資産・validator 契約の利用を優先、分析は RR-02 で扱う。 | 最優先・中 |
| RR-04 | #076 `619fc86:analyze_reef.py:106` の winner 読み出し、#098 `ba531c7:analyze.py:153` は JSON の winner と候補集合だけを比較。winner-only が通る。CLI が対象 run を指定しても最終勝者はその引数から決めない。**B/D** | 2,3,5,6。完全 receipt の既存 API を分析でも使う。 | 最優先・小 |
| RR-05 | #076 `2ded1df:export_reef.py:208` は同じ winner の別選定、候補ハッシュ、データ／分割を追加照合。#078 `f4333d4:analyze.py:62` は選定と export の意味監査を採点前に要求。公開時の封印だけでは現在の選定との結合や手動分析の先行採点を防げない。**A/B/C/D** | 1,2,3,5,6。順序はタスク入口、封印との照合のみ 4 の候補。 | 最優先・中 |
| RR-06 | #078 `d05aa6c/f4333d4` の F00 RLE と #079 `5ddf2fc` の提出照合。テンソルの再ロードだけでは原寸マスクや最終 CSV との一致が確定しない。#078 report:21–22 は追加診断と保存済み F00 を区別。**B/C/D** | 2,3,6。実提出形式の規則を成果物 reconcile と比較対象へ。 | 最優先・中 |
| RR-07 | #076 `2ded1df:experiment.py:58` のロード時網羅性修正、#098 PR #80 と `ba531c7` の実行分割・復元修正。生成検査や別分割の PASS を流用した。**B/C/D** | 2,3,6。集合意味論はコンペ側、識別子は既存 `dense_oof`。 | 最優先・中 |
| RR-08 | #098 `ab6670e` の外側ラベルを使う checkpoint 選択、#096 PR #79 と `12c39cd` の内側中心化／SVD／統計。外側特徴の不変性の検査範囲が学習判断・内側経路を覆わない。**B/C/D** | 1,2,3,6。ラベル依存の意味はモデル側で検査。 | 最優先・中 |
| RR-09 | #076 `2ded1df:reef_model.py:86` と `test_review.py:70` の RPN 非有限、#087 `test_comp087.py:283` の notebook 異常入力、#096 `a7e2ac1` の submission ID、#098 `ab6670e` の `mol_id` 順序／CSV 検査、#078 `test_comp078.py:449` の ID と閾値。後処理・型変換の前を見ず、正常 parity だけで分岐を覆った。**B/D** | 2,3,5,6。基本スキーマ負例とタスク入口の境界負例を置く。 | 最優先・中 |
| RR-10 | #078 `f4333d4:report.md:46–47` の別 checkpoint での TTA 比較、解像度と batch、backbone と LR。#087 `07fa1c2:report.md:57–58` の step 差と PR #82 の複合変更（単独対照 `a778392`）。**B/C/E** | 1,2,3,6。親ハッシュ・設定は検査でき、許容予算の判断は設計レビュー。 | 次に実施・小 |
| RR-11 | #078 `d05aa6c` の donor、#081 `aede65b` の個体クラスタ、#096 `5fef322:analyze.py:78–97` の行／クラスタ区別。分割の依存構造と不確実性の単位が混同された。**C/E** | 2,6。推定対象と再標本化単位の選定は解析側。 | 次に実施・小 |
| RR-12 | #087 `07fa1c2:report.md:24–34,59,82` の短録音代理 CV、温度と順位指標、padding による部分集団の下限。#079 `5ddf2fc:report.md:79` の独立採点と同点順差、#098 `ab6670e` の tie-aware AP。指標の目的・母集団・同点規則を区別する工程が不足。**C/D/E** | 2,6。独立参照との一致は検査、代理の妥当性は報告。 | 次に実施・中 |
| RR-13 | #098 PR #80 と `ba531c7:report.md` の分子長帰属、#078 report:46 の交絡。層別差を機序・転移性能の証拠に拡張した。**E** | 1,2。既存原則に接続し、人が観測と仮説をレビュー。 | 次に実施・小 |
| RR-14 | P6 が全敗する条件は横断的な設計リスク。#087 report:71 は P6 が改善した実例で、全敗から復帰できなかった実例は確認できなかった。現行 `select_runs` は事前計画ごとの同一性を要求し、計画間の採用規則は表現しない。**C/E** | 2,6。P4 と P6 の独立した計画を維持し、事前定義した段階間ルールをテスト。 | 次に実施・小 |
| RR-15 | #081 PR #78 と `9096ee1`、#076 `2ded1df` の試行分離と分析ソース保全。#004 report:64 の前処理未保存、#082 report:98 の epoch 損失未保存により診断不能。モデル・予測双方未保存という個別事例はこの証拠からは確定しない。**B/C/E** | 2,3,6,7。試行分離は明示し、診断用保存は費用と目的で選定。 | 試行は最優先・小、保存拡大は将来・中 |
| RR-16 | #076 `a5bee75/2ded1df` と #078 `f4333d4` の歴史証跡・追加診断の分離。新しい検査を昔の公開条件として説明することがリスク。意図的な遡及再封印は確認していない。**B/C/D** | 1,2,3,5。監査水準と過去の verdict の不変性を固定。 | 最優先・小 |

## 5. 改善仕様とテスト

各項目の対象、検査できる失敗、制約を以下に定める。「新規」は承認後に対象として選んだ入口・新規成果物を指す。既存コンペに導入する場合は合意済みの新規入口か読み取り専用追加監査に限る。

| ID | 変更対象と検出する失敗モード | Positive／Negative | 誤検知・互換性・既存への影響 |
|---|---|---|---|
| RR-01 | ガイドと将来の分析 CLI。計算を副作用なしにし、write は新規パス、verify は保存済みを `audit_analysis_bundle` で開く。検証前の置換と副成果物の更新を検出。 | 正しい manifest の verify、破損した結果・既存宛先での write を拒否。成功・失敗ともファイルのバイトと出力一覧が同じ。 | 一時診断出力は公開済みパスと分ける。共通 writer の既存置換挙動は Phase B で変更しない。 |
| RR-02 | ガイド、`tests/test_contracts.py`、将来の `audit_analysis_bundle`（必要時）。実データ／split を run 記録と照合し、期待する入力 run・追加資産・parameters を入口から再構築。 | 同じ入力で再生。results を維持し別の有効 run、別 seed、split、checkpoint に差し替える。宣言済みファイル改変と宣言漏れも別々に拒否。 | 実数許容差は結果の宣言済み項目に限定。アーカイブは当時の分割・ソースで検査。v1 manifest を強制移行しない。 |
| RR-03 | `PinnedAsset`、`DerivedAssetContract/Store`、`checked_bytes`、`ValidatorContract/ReconcilerContract.input_paths` の指南。デコーダ・モデルロードが確認済みバイトを消費し、分析で読んだ fold 重みやメタデータは実入力一覧に含める。 | 固定版と cache hit。CSV 不変で画像／音声を1件変更、初期重みだけ更新、cache 世代交換、公式サンプル1バイト変更を拒否。 | リビジョン不明の原本は `local_observed` として由来の保証を限定。全ファイル再読込のコストは設計時に計測。過去 cache を再生成しない。 |
| RR-04 | 分析・親選び・export の入口を `verify_selection` に統一。検証済み `Selection.winner` を使い、選択 run の CLI は比較・監査対象の指定に限定。 | 正式 receipt。winner-only、同 winner の得点・候補・計画改変、対象 run 集合から winner 欠落を拒否。 | 診断では対象 run の直接指定を許す。旧記録の形式不足は監査結果に残す。 |
| RR-05 | `publish_export/audit_export`、holdout 入口。候補証跡・保存 receipt を確認後に限り予測・正解を採点。必要時の共通結合は §8。 | 一致する receipt と export。winner 同じ別 receipt、export の依存・data/split の不一致、意味契約の不足でスコア関数が未呼出。 | 事前の分割作成・ラベル無しリプレイは許す。別選定による過去 export も当時の文脈で監査可能。 |
| RR-06 | `ArtifactContract.roles`、`CheckRecorder.verify_parity`、成果物 validator/reconciler。実際の CSV を再読込し ID と値、RLE は独立復号し原寸マスクまで比較。 | 一致する CSV／RLE。行交換、1画素変更、同じ shape でスコア改変、正常モデルだが異なる提出を拒否。 | 生 CSV の改行・丸め・RLE の表現差は規定に従い意味比較。旧 export への独立リプレイは別報告。 |
| RR-07 | コンペ split loader、`make_assess_oof`、`dense_oof`。run の分割を復元し同じオブジェクトを検査・学習・採点で使う。除外集合も契約化。 | 主／診断の正当な各分割。欠落・重複・範囲外・不正な除外、診断に別分割の合格証跡を付す mutation を拒否。 | 時系列の warm-up、隔離群、未採点行は明示すれば許す。古い診断 run の verdict は据え置く。 |
| RR-08 | `check_label_independence`、コンペ fit・inner OOF。外側検証を採点専用にし、前処理・checkpoint・温度も内側学習境界へ。 | 外側ラベル改変で特徴・学習判断・予測不変。内側対象ラベル改変で当該行特徴不変。漏洩版の SVD・early stopping で差が出ることを確認。 | 指標値の変化は正常。乱数を固定し小規模 fixture で観測。過去モデルは再学習しない。 |
| RR-09 | `ArraySchema/TableSchema` と推論アダプター／生成 notebook。変換前の ID・有限性・範囲、後処理後の成果物を検査。 | 有効境界値。非整数・NaN/Inf・範囲外・重複・不正順序をローカルと配布経路の双方で拒否し、成果物が公開されない。 | 正当な欠損・許容される 0/1・ID 表記はタスク契約で定める。任意の例外文字列一致は求めない。 |
| RR-10 | ガイド、`ExecutionContract`、依存指定と事前計画。推論変更は同じ checkpoint を使用、学習変更は実測 steps・有効 batch・LR・サンプル数を列挙。複合変更は単独対照と比較。 | 同一親の対実験。別 fold 重み、意図しない設定差、単独要因と称する複合差を検出。 | 純粋効果と同予算で比較できない構成比較を区別して許す。過去比較の数値はそのまま。 |
| RR-11 | ガイド、タスク分析テスト。独立とみなすグループ単位で paired resampling、層化や重みは推定対象から決める。 | 小さな手計算例で全グループが一緒に抽出され、モデル間で共通抽出。行だけを復元する mutation で失敗。 | 行単位が妥当なタスクを許す。少数群では CI の限界を記載。過去 CI を差し替えない。 |
| RR-12 | ガイド、競技固有 scorer、report の代理評価節。評価単位・ラベル・集約・tie/padding・提出後処理を比較。公式と代理で重なる観測範囲を独立採点、公式ラベルが得られなければ未観測と記載。較正は BCE/Brier 等、部分集団は陽性数・ダミー・同一集団内の差を併記。 | 独立実装／人工例で一致。tie 順、無陽性、集約規則差、単調変換で AP が同じでも較正が変わる例で誤用を検出。 | 公式情報や正解不足時に一致を要求しない。古い代理 CV の指標・数値は保持。 |
| RR-13 | AGENTS の因果原則へリンクするガイド／report 質問。層別差、想定機序、対照の有無、外部評価の対象範囲を区別。 | 観測と未検証の説明を分けた記述を合格例、観測から衝突率・転移を断定する例をレビューで差し戻す。 | 文言 lint や因果ハードゲートを入れない。旧 report は一括更新しない。 |
| RR-14 | 選定ガイド。P4/P6 各 receipt を切り離し、共通分割・採点母集団で事前定義した段階間の採用条件を適用。P4 採用時もその計画・receipt を export に渡す。 | P6 改善で採用、全敗・実質同点で事前規則どおり P4、比較不能または receipt 改変で判定停止。 | 事前の採用条件に応じ同点順を変更できる。旧候補を後付け計画へ混ぜない。 |
| RR-15 | ガイド・新規テンプレートの例、`RunStore` 利用。recipe と attempt を別にし、候補・依存・export を一貫解決。P2 で必要な OOF・重み・軽量診断ログの保存方針を決める。 | 既存ログ入り fixture で別 attempt 成功、同一 ID は変更なしで拒否。想定診断が保存物から動く。 | 大きいモデル一律保存は避ける。欠けた旧成果物は未再現と記載、補完目的の再学習なし。 |
| RR-16 | ガイド、`audit_export/audit_cv_run` の `audit_mode`、分析アーカイブ。追加契約を `custom_audited`／別分析 ID として扱う。 | 当時の契約での監査と追加監査が共存。custom で semantic 要求、未再生項目を完全再生と表記、原 manifest の改変を拒否。 | 当時のコード不在なら保証水準を限定。旧 verdict、hash、CSV、receipt、ログは維持。 |

## 6. AGENTS.md の変更案

「実験の原則」の重なる段落を集約し、追加する規範は三点に絞る。

- 既存の分析・選定・export 証跡の検証は読み取り専用とし、訂正・追加監査は別 ID へ記録する。検査の実行時点と再検証水準を報告する。
- 最終勝者は事前計画から再検証した選定記録に従う。隔離 holdout の最終採点を行う入口は、対象 export と選定記録の結合確認を先に行う。
- 外側・内側のラベル独立性に含める判断として、ラベル由来の前処理の fit、early stopping、checkpoint、閾値の選択を既存のリーク防止原則へ明記する。

実験予算・因果・negative test・外部原本の既存原則は維持し、詳細手順へのリンクを付ける。ルートに API シグネチャやコンペ固有例を転記しない。機械的拒否の仕様とテストはガイドおよび本番入口に置く。

## 7. 実装ガイドと現行 API の利用統一案

`docs/agent/experiment-quality-gates.md` の実行時点表と最小例を更新する。既存のガイドを単一の正本とし、Phase B で Skill は新設しない。

1. **P1–P2** — データ、分割、評価、保持する診断入力を事前に決める。ロード時にも対象行、除外、group の不変条件を再検査。主・診断のそれぞれの分割で採点できることを負の対照込みで確認する。
2. **P3–P6** — `SourceSpec` にポリシーを含め、`reserve_cv(..., dependency_contracts=...)` → `publish_gated_cv`。親 checkpoint・cache を読み直す場合も同じ世代を照合する。生値チェックを `CheckRecorder` に結合し、後処理後の値は成果物スキーマで検査する。
3. **選定・提出** — `select_runs → write_selection → verify_selection`。`publish_export` で receipt を自動保存させ、再監査は `artifact_path` で封印済みコピーを開く。現在の選定との一致を確認し、同一契約で `audit_export`。holdout の集計・スコア表示はこの後。公開時の採点は `publish_export` の選定検査後の処理に置き、holdout prediction/evidence と reconciler を使う。
4. **分析** — 明示した write と verify を別コマンドにする。verify は `audit_analysis_bundle` で記録済み artifact・code hash を確認し、コールバックで保存 manifest を期待値の唯一の出所にせず、実際の入力一覧・設定・data/split を独立に解決して照合する。分析外で作成した外部入力を `external_outputs` と偽装しない。Phase B の run 外入力は `PinnedAsset`・`DerivedAssetStore` 等で照合し、照合した安定キー・digest を parameters に記録して再解決する。診断用 checkpoint は可能な限り `RunStore.input_hashes` に含める。
5. **報告** — 使用した scorer・母集団・公式との差・再標本化単位・実測予算・解釈の限界を report テンプレートに整理する。公式スコアと代理 CV の差を比較できる条件が揃わない場合は、比較不能の理由と利用可能な独立診断を書く。

## 8. 共通基盤の最小拡張候補

### RR-02 分析入力契約の照合

Phase B では既存コールバック内で比較する。Phase C の二つの独立した入口で同じ漏れ・照合コードが確認された場合、既存 `audit_analysis_bundle` の任意引数で、呼出側が実行時に独立構築した `AnalysisManifest` 相当の期待入力を受ける案を比較する。先に `competition_id/analysis_id/input_runs/code_files/parameters/external_outputs` を正規比較し、results は従来の reconcile を使用する。型や書式の追加を初手で行わない。run 外入力の照合はコンペ側で検証した値を渡す方式とし、共通 API が未宣言 read を発見できるとは主張しない。標準呼出で試行間の置換事故が残る場合のみ、既存 writer の明示的な新規作成モードを別に検討する。

### RR-05 既存 export 監査への期待選定の結合

複数入口で同じ照合が必要な場合、既存 `audit_export` に任意の期待 `Selection`（呼出側が `verify_selection` で取得）を受ける引数を検討する。封印済み `selection.json` を `artifact_path` で読み、正規化した選定全体と比較し、勝者記録の data/split と export の記録も照合する。既存の `record.inputs` と推移的依存チェックを再利用し、期待候補の CV 証跡がそこから欠けていれば拒否する。引数未指定の従来監査は従来水準。追加照合を `verified_checks` に示し、意味監査や holdout の実行順を代用しない。既存 scope で保証できるため、別 receipt 型や新しい選定サービスは不要。

## 9. Negative test の実施順

1. **分析の改変と副作用（RR-01/02）** — 正しい synthetic fixture の生成後に1要素だけ変える。results が同一でも有効 run／parameters の差を拒否し、失敗の前後で保存ファイルと出力一覧が一致する。既存 `tests/test_contracts.py:653,1077,1556` の水準・外部出力の検査を再利用する。
2. **選定・採点順序（RR-04/05）** — 完全 receipt に対し winner-only と同 winner 別計画を作り、先行採点を spy で検出。候補欠落と data/split 不一致も個別に検査する。既存 `tests/test_quality_gates.py:157,276,1299,2370` の負例と重複させない。
3. **入力の同一性と前処理境界（RR-03/06/09）** — 実際のロード入口に変更バイトを渡す。RLE／CSV を一要素改変し、別経路に NaN/Inf・非整数を流す。正解は小さな独立実装か手書き fixture で与える。共通 cache の改変・並行テスト（`tests/test_contracts.py:448,929`）と、実消費経路のテストを分担する。
4. **分割とラベルの干渉（RR-07/08）** — 欠落・不正除外を loader に渡し、別 split の成功を付与する変異と、内側ラベルが SVD を介して戻る変異を作る。外側では checkpoint 選択まで観測する。
5. **履歴と再実行（RR-15/16）** — 既存ログ付き fixture で別 attempt の一連の流れを検査し、過去証跡はバイト一致。追加監査が published-contract 水準を満たさないことを検査する。既存 `test_runs.py:53,260` と `test_quality_gate_v3_adoption.py:246,572` を土台とする。
6. **実験の解釈（RR-10–14）** — 手計算できる群・採点・タイブレーク fixture と P6 全敗ケース。因果文の妥当性はレビュー例で扱う。

## 10. 後方互換性と証跡保護

既存 v1/v2/v3 の契約と当時の選定、履歴判定を保持する。過去の再学習・再選定・Late Submission を伴う移行は対象外。監査入力は既存記録・成果物を読み取り、訂正集計は別の名前に保存し、元の ID・hash・使用契約・未検証項目を参照する。旧成果物を当時の公開時契約で検証できる場合はそのレベルで報告する。別契約の追加監査は `custom_audited`、入力欠損・未再実行はその範囲を明記する。新規必須手順は承認後に採用する新規の実験／コンペ入口から適用。任意の API 引数の追加を超えて既存形式を変更する場合は別の設計判断とする。

## 11. Phase B/C/D と推奨優先順

**最優先（RR-01–09、RR-15 の試行分離、RR-16）**。Phase B の提案ブランチは `codex/review-recurrence-phase-b`、分岐元は着手時に確認した `origin/main`（本監査で読んだ参照は `fdca3e9`）。他のコンペ作業から分離する。対象は `AGENTS.md` の三点、`docs/agent/experiment-quality-gates.md` の write/verify・選定→export→holdout・active split／資産／境界の標準例、および `tests/test_contracts.py`・`tests/test_quality_gates.py` の既存公開 API を使う synthetic 負例。既存テストで覆う拒否は増設せず、結果不変の入力差、winner-only／同 winner 別計画、採点未呼出、証跡の無変更を優先する。コンペ本体や新しい共通 schema は Phase B の範囲外。完了条件は例が現在のシグネチャで実行でき、負例を本番 API またはその標準呼出順で検査し、`dev check` と証跡無変更確認を通すこと。

**次に実施（RR-10–14 と Phase B 採用例）**。Phase C の横断作業ブランチ案は `codex/review-recurrence-phase-c`、分岐元は承認・取り込み済み Phase B を含む `origin/main`。実装対象コンペごとに同基点の専用ブランチを用意する（候補 `codex/comp-087-review-recurrence` と `codex/comp-098-review-recurrence`、対象コードが分岐元で利用可能かを着手時に確認）。既存証跡に触れず、新規 fixture／入口で外部入力と分割・選定・較正のパターンを実証する。計画間の P4/P6 採用ルールと指標の対照を、ガイド／report テンプレートに追加する。§8 の拡張は、同じ不変条件が複数の入口で必要で、利用統一だけで同じ誤用を防ぎにくい場合に限り採用する。

**将来検討（RR-15 の診断保存拡大と採用範囲の見直し）**。Phase D の横断ブランチ案は `codex/review-recurrence-phase-d`、分岐元は承認・取り込み済み Phase C を含む `origin/main`。その後に着手する新規コンペの専用ブランチで標準手順を適用し、追加資産・再計算時の欠損・検査の重複を見直す。計算・容量の小さい OOF、診断ログ、再利用価値の高いモデルをタスクごとに決める。全既存コンペへの遡及導入は前提にしない。

## 12. 今回採用しない案

- **v4 への刷新・一括移行**。確認した問題の多くは既存 API の使い方と意味検査の配線で改善できる。過去の保証時点も曖昧になる。
- **全コンペで統一する分割／指標／ブートストラップ実装**。データ単位・除外・指標が異なる。共通化候補はハッシュ結合や構造上の拒否条件に限る。
- **新規の receipt API と分析用 run store**。既存 `verify_selection` と `RunStore` を利用し、横断不足は既存監査の引数として検討する。
- **静的にあらゆる未宣言入力・ラベル漏洩・因果断定を拒否する仕組み**。実消費境界の負例と設計レビューの方が対象を限定できる。
- **旧成果物の再封印や一律の重み保存**。過去の事実は変えず、必要な場合は新しい試行と証跡を別に扱う。

Phase A は本書の提出で終了する。Phase B の着手は本書のレビュー承認後とする。
