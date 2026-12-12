# #075 実験報告

## 公式評価と再開条件

P0 の全 No finding ダミーは Public 0.052、Private 0.045。提出経路の確認に使用した。P2 承認済みの reader-linkage-proxy-v2、split v1、実験 ID E00〜E05 を維持した。学習前の2解像度の実測、初期重み SHA-256、Transfer Syntax の件数は [preflight.json](preflight.json) に保存した。

合成 fixture で、別計画に含めた P4 run は v3 の計画ハッシュ照合で拒否された。P6 の新規候補を E04・E05 とし、両段階を元の正式 receipt で検証してから差を比較する。改善が 0.001 超なら P6 を採用し、それ以外は P4 の receipt を使う。比較不能や証跡の不一致は停止条件である。

本番 E00 の初回起動で、Windows pinned-memory が stride 0 の3チャネルビューを拒否した。CV の学習は step 0、正式公開もゼロだった。メモリ配置を連続にした後、本番と同じ転送設定で GPU smoke を再確認した。これは自然発生した DataLoader の実行時障害で、Quality Gate が検出した意味契約違反や注入した負例とは区別する。

## 実験・最終評価

各 run と最終採点は後掲の実測結果を参照。

## Phase D

| 項目 | 配線と検査 |
|---|---|
| RR-01 | 分析 write と verify を分離。成功、拒否の両方で保護対象のハッシュと一覧を比較する fixture。 |
| RR-02 | 事前計画、検証済み receipt、実入力、コードから `AnalysisInputContract` を独立構成し、`audit_analysis_bundle(expected_inputs=...)` で照合する。同じ結果を持つ別入力を拒否する fixture。 |
| RR-03 | `PinnedAsset`、`checked_bytes`、ZIP 内の消費 DICOM バイト、固定 checkpoint、監査入力を結合。検証済みのバイトを実際のデコード・ロードに使用。 |
| RR-04 | 各段階の `verify_selection` を通し、winner だけを渡す操作では選定しない。 |
| RR-05 | 事後採点入口は `verify_selection` → `audit_export(expected_selection=...)` → scorer。同じ winner の別 receipt で reconciler・scorer が未呼出となる fixture。 |
| RR-06 | 実際の CSV を再読込し、正規化した原寸 bbox・confidence・行順を期待予測と照合する。正常形式内で confidence を改変した負例。 |
| RR-07 | split v1 の期待ハッシュ、実際の分割 ID、OOF の対象画像全件を照合する。 |
| RR-08 | fold ごとに外側ラベルを変えて学習ターゲットが不変であることを確認。モデルへの評価ラベル受け渡しを避け、固定 step で学習する。 |
| RR-09 | RPN objectness・deltas・decode、ROI logits・deltas・decode の非有限値をクリッピング・フィルタ前に拒否する。原寸候補・スコア・提出クラスを別途検査する。 |
| RR-10 | E03 は E00 の fold checkpoint と ROI pre-NMS 候補、E05 は P4 winner の fold checkpoint に依存する。E04 は入力解像度を変更し、batch・提示数・optimizer steps を固定。 |
| RR-11 | paired bootstrap は確認した重複画像群を代理独立単位にする。正例欠損時は試行全体を引き直し、クラス集合を維持する。患者単位の独立性は未確認。 |
| RR-12 | 公式隠しテストの読影合意、半開座標を採用した代理採点、同点順、No finding の差を明記した。 |
| RR-13 | エラー診断は FP、TP、bbox 面積、近接所見、DICOM 層別の観測として解釈する。機序の断定や外部一般化には使わない。 |
| RR-14 | 異なる P4/P6 receipt を独立検証する。改善・全敗・同点・比較不能・receipt 改変の正負例を実 API で検査する。 |
| RR-15 | レシピと attempt を分離。OOF、ROI pre-NMS 候補、fold checkpoint、実効 step と GPU 時間を保存する。 |
| RR-16 | 旧 v3 run の再封印は発生しない。P0 採点値と split v1 を保持し、新しい証跡は別 ID として出力する。 |

Phase D の実運用結果は後掲。

## 実装の検証状況

Linux の対象コンペ `dev check` は共通273件と #075 固有45件が通過した。Linux 上での並列 split fixture に Python 3.12 の fork 警告が2件あった。RTX 4090 上の本番学習とは別に、原本ハッシュを照合した公式テスト画像2件で ROI pre-NMS・固定候補の NMS 比較・水平反転 TTA・提出 CSV の意味照合を確認した。モデルの評価や Kaggle 提出はこの小規模チェックに含めていない。

### 公開済み E00

pooled OOF mAP 0.3167361615。fold 0/1/2 は 0.3262416830 / 0.3301262120 / 0.3127559831。各 fold で batch 4、12,000 updates、48,000 提示を完了した。総実行時間 11,633.4秒。ピーク GPU 配列使用量 1,945.9 MiB。公開後の `audit_cv_run` は `semantic_reverified` に到達した。公開時に実行した学習・生値検査を、再学習して再生したという保証は含まない。

公式テスト DICOM 全3,000件について原本 SHA-256、復号寸法・値域・実効スケーリングを事前点検し、追加の未登録異常は見つからなかった。ここでテスト画像のモデル採点や選定は行っていない。

### 公開済み E01

学習時の読影者間 bbox 統合だけを変更した。pooled OOF mAP は 0.3073704396（E00 比 -0.0093657219）。fold 0/1/2 は 0.3145148237 / 0.3239721619 / 0.3046425508。各 fold の batch 4、12,000 updates、48,000 提示は E00 と同じ。総実行時間 12,226.3秒。同じ代理正解で観測したスコア差を記録し、重複 FP への影響は P7 で検証する。

## P5 上位解法調査

P4 の選定後に公開資料を確認した。2位チームは高解像度の追加学習と左右反転推論を用いた。E04 は 640→800px、E05 は同一 checkpoint で原画像と左右反転の候補を比較する。1位の複数モデル WBF と外部データ事前学習、3位のクラス専用検出器と画像分類による再判定は今回の実験外。3位の報告では解像度を上げても改善しない構成があった。

- [1位チームの解法](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/writeups/s-1st-place-solution)
- [2位チームの解法](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/writeups/szi-2nd-place-solution-quick-overview)
- [3位チームの解法](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/writeups/scumed-3rd-place-solution-summary)

## P4〜P7 OOF と選定

| Run | 変更 | Pooled | Fold 0 | Fold 1 | Fold 2 | 旧正解での感度分析 |
|---|---|---:|---:|---:|---:|---:|
| E00 | 基準 | 0.316736 | 0.326242 | 0.330126 | 0.312756 | 0.256877 |
| E01 | 学習 bbox の読影者間統合 | 0.307370 | 0.314515 | 0.323972 | 0.304643 | 0.243665 |
| E02 | 強度の p01/p99 正規化 | 0.309592 | 0.318859 | 0.320630 | 0.308608 | 0.251203 |
| E03 | 固定候補の ROI NMS 0.50 → 0.35 | 0.325061 | 0.333522 | 0.340378 | 0.318579 | 0.238578 |
| E04 | E03 の設定で 640 → 800 px | 0.324798 | 0.330579 | 0.337505 | 0.319634 | 0.238219 |
| E05 | E03 の checkpoint に水平反転 TTA | 0.325982 | 0.337666 | 0.337897 | 0.319282 | 0.241378 |

P4 の正式 winner は E03（receipt SHA-256 `c866c27eeae6302097930d681f687068ca175e62a2585904cbbdf98d4ec601c5`）。P6 は E05（`eacfa4a4e200382733c84a539583b6f058f0020668b2e01be9cb5310920dc40e`）。両 receipt と比較可能性を検証した。差は +0.000921451 で、事前登録した 0.001 超の採用条件に届かず、E03 の P4 receipt を採用した。E04 の差は −0.000263115。

- E01 は重複 FP が 14,950 → 13,301 に減ったものの、主評価は −0.009366。
- E02 は主評価 −0.007144。大きな層の例として MONOCHROME2 / 14 bit（正解 bbox 5,948）では TP 4,342 → 4,305、FP 40,449 → 40,027。
- E03 は基準より +0.008325。重複 FP は 14,950 → 2,442、近接病変の recall は 4,712/6,708 → 4,129/6,708。正解が完全一致除去だけの場合は −0.018298 に反転した。この旧方式の集計は採用に使用していない。
- E04 は面積比 1% 未満の TP が E03 の 5,051 → 5,175。学習時間は E00 の3 fold 合計 10,570秒に対して 11,140秒で、各 fold 12,000 step / 48,000画像提示と実効 batch 4 を維持した。
- E05 は E03 に対して正解 bbox の照合を 878件獲得、294件喪失し、所見 FP は純増 24,560。3 fold 推論は合計 1,051秒。E03 の元候補を生成した E00 の推論は合計 1,022秒。E03 の候補再利用と NMS の実験自体は公開ログで 30.6秒。
- paired bootstrap の E03−E00 は 200 回、棄却 0 回。95% パーセンタイル区間は [0.006361, 0.010191]。確認した画素重複を再標本化の代理グループにした。選定後に同じ OOF から得た記述的区間で、患者単位の独立性は未確認。

fold・クラス別 AP、層別の正例数と TP/FP、実効予算は [p7-analysis.json](p7-analysis.json) に保存した。全6 run の実入力と事前計画から期待契約を再構成し、読み取り専用の verify を実行した。標準監査の結果は `analysis_reproduced`。

## P7 最終評価と P8 知見

2026-12-13 05:47:52 JST に、正式選定 E03 に基づく最終 export `F00-r3` を Kaggle Late に提出した。開発画像 12,750 件で学習し直し、batch 4・12,000 step・48,000 画像提示を実測した。隔離 holdout 2,250 件の reader-linkage-proxy-v2 mAP は **0.327366**。Kaggle は **Public 0.176 / Private 0.185**。P0 は **0.052 / 0.045** のまま保持した。E00 の単独 Late は実施していないため、公式評価上の E03−E00 は未検証。公式隠し正解と代理正解の生成差があるため、OOF / holdout と公式スコアの差に単一の原因は割り当てない。

`export075.py audit` は `verify_selection`、`audit_export(expected_selection=..., require_level="semantic_reverified")` の順に実行し、CSV を固定した期待予測と意味照合した後に事後 scorer を実行した。監査前後で封印済み export の全ファイル SHA-256 と一覧が一致した。checkpoint を再ロードした全 5,250 画像の予測照合は公開時に実施した。事後監査は封印と意味契約を再検証する。最終証跡と公式採点は [final-evaluation.json](final-evaluation.json) に記録した。固定候補 NMS の知見を [K082](../../knowledge/K082-roi-nms-and-reader-overlap.md) に保存した。

## Phase D の実運用結果

- 自然発生し Quality Gate が拒否した欠陥は2件。最初の `F00` は再推論の tuple と保存 JSON の list の型不一致を検出し、厳密な比較を維持して JSON 表現を統一した。`F00-r2` では隔離予測の名前が補助証跡のファイル名検査に該当し、公開を拒否した。隔離予測を `isolated-predictions.json`、採点証跡を `holdout-evidence.json` とし、明示的な役割、再推論照合、採点再計算を維持した。両試行とも未公開。先述の pinned-memory 障害は実行時エラー。
- 意図的な負例は、同値 results の別入力、同 winner の別正式 receipt、異常 receipt 下での reconciler/scorer 未呼出、正常な形式・値域の別予測、原本差替え・split 改変と採点対象欠落・外側ラベル非干渉、RPN/ROI の非有限生値、保護対象の証跡不変、正例欠損の bootstrap、再推論比較の別入力。段階間採用では改善・全敗・同点・比較不能・receipt 改変をテストした。
- 共通 API の追加はなし。コンペ側の追加負荷は段階間選定と依存照合、分析の期待入力構築、ROI の生候補取得と検査、提出 CSV・隔離採点の意味検査、入口の回帰テスト。異なる計画に同一 CV run を直接追加できない点は合成 fixture で再現し、独立 receipt とコンペ側の採用判定で処理した。予測ファイル名の最小改善案は、明示的な役割と補助推定が衝突する例を公開前に示せるようガイドに追記すること。
- RR-01〜RR-16 の方針は表のとおり。患者 ID、派生特徴キャッシュ、複数の配布実行経路、過去 v3 run の移行・再封印は対象外。Kaggle はローカル監査済み CSV を採点する。公式採点コード全体と患者単位の独立性は未確認。
- WSL/Linux の `dev check` は lint・整形・型検査、共通273件、#075 固有45件に合格した。並列 split fixture の Python fork 警告は2件。

## 最終レビューでの追加検証

### F00-r3 の正式再監査

Git 管理の Base64 スナップショットは公開時の [export075.py](evidence/F00-r3-export075.py.b64)、[registration.json](evidence/F00-r3-registration.json.b64)、[review-eda.json](evidence/F00-r3-review-eda.json.b64) をバイト単位で保持する。復号後の期待 SHA-256 は `replay_f00.py` に固定した。Git との差は3ファイルの改行で、Python ソースではコメント行1箇所。再監査はリポジトリ直下から次を実行する。外部資産パスは作業環境に合わせて指定する。保存済み run・receipt・ログが別の場所にある場合は `--assets` に当時のコンペディレクトリを指定する。

```text
uv run python -B competitions/075-vinbigdata-chest-xray-abnormalities-detection/src/replay_f00.py --ref HEAD --assets <保存済みコンペディレクトリ> --annotations <train.csv> --split <split-v1.json> --archive <official.zip> --weights <固定重み> --sample <sample_submission.csv> --test-inventory <test-dicom.json>
```

同一ボリュームの一時ディレクトリに Git tree を展開し、成果物はハードリンクで読み取る。Git の LF 版に対する契約不一致を確認し、スナップショットを復元してから同じ入口で事後監査する。正式 P6 receipt を差し込む負例は実際の `reconcile_holdout` と事後 scorer の呼び出しを監視する。成功・拒否の前後で F00-r3 の全ファイル、実験ログ、receipt のハッシュを照合する。 今回、クリーンな Git tree で LF 版と正式 P6 receipt の拒否を確認し、元の P4 receipt で `semantic_reverified` と holdout 0.3273659869 を再現した。ハッシュは一致した。

### 候補と評価の補足

- 歴史的なレシピ設定の「uncapped pre-NMS」は、原寸で正面積の候補を意味していた。旧説明は ROI head の全候補を含むと読めるため訂正した。採点・設定・公開済み run は保持。保存済み候補からクリップで無効になった bbox の score は復元できない。実入口で全無効、全低 score、無効高 score＋有効低 score を検査した。
- 実 CSV と同じ外向き整数丸めを固定 E03 OOF に適用すると、代理 mAP は 0.325061 → 0.324705（−0.000356）。面積比 1% 未満の TP は 5,051 → 5,038（正例 9,110）。クラス別 AP と面積別 TP は [追加分析 bundle](p7-review-supplement.json)。この集計は選定・公式採点に使っていない。
- 最終学習境界を追加検査した。隔離側 2,250 画像に紐づく注釈10,100行のクラスを改変しても、実際の `learning_targets(..., "holdout")` が返す学習 12,750 ID と全ターゲットは一致した。再学習はしていない。
- 追加分析では既存の実 `resolve` に加え、登録 JSON、EDA JSON、依存ロック、現行 NumPy/Python、提出の照合対象バイトを結合した。既存 `p7-analysis.json` は保持した。旧 bundle の DICOM 資産は期待メタデータ digest の項目で結合されている。`review075.py write|verify --manifest p7-review-supplement.json` は、コンペの4つの共通資産引数を取る。保存済み bundle の再生時には実行時 JSON バイトを使用する。 実データで追加 bundle の `analysis_reproduced` を確認した。異なる母集団は実 resolver で、同じ計算結果の異なる期待実行時契約は標準監査で拒否され、manifest のハッシュは不変だった。
- E03 の公開時 `model_load` recorder は fold 0 を直接観測した。3 fold の checkpoint ファイルはそれぞれ E00 の依存ハッシュで照合してコピーし、全3件の SHA-256 が E00・E03・E05 で一致する。
- `nearby_truth` は同一クラスで正解 bbox 同士の IoU が正の所見。200回の bootstrap は探索的記述区間。GPU ピーク値は PyTorch `max_memory_allocated()` によるアロケーション（MiB）。

### 固定 checkpoint の小規模再推論

E05 の原画像側は再推論。fold 0 の先頭24画像で E03 の保存済み原画像候補と、スコア・座標・順序が全件一致した。E00〜E05 の各24画像と F00-r3 checkpoint の隔離24画像では、候補の幾何学無効化による最大値・No finding confidence の変化を観測しなかった。E05 は反転を含む ROI 候補672,000件、その他は各336,000件を観測した。結果・利用した checkpoint と候補ファイルの digest は [診断証跡](evidence/roi-sample-review.json)。全画像における変化の有無は、保存済み候補から判定できない。

F00-r3 公開時の生値検査 recorder は実行済み検査を記録する構造で、RPN/ROI 全体の観測件数を封印していない。追加診断では最終 checkpoint の ROI 出力336,000件を実入口の有限値検査に通し、観測数を別証跡へ保存した。公開時の recorder と封印はそのまま保持した。
