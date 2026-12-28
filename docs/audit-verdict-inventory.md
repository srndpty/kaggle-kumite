# Phase 3D.3　監査時点の100件の判定

内部レビュー用。[定義・判断記録](audit-verdict.md)と[改善範囲](audit-improvement-scope.md)を併読する。

## 内部集計

|指標|分子 / 分母|割合|
|---|---:|---:|
|実験実施|100 / 100|100.0%|
|歴史的完了|97 / 100|97.0%|
|進捗完了案|98 / 100|98.0%|
|最終公式スコア記録|93 / 100|93.0%|
|構造化提出証跡照合|30 / 100|30.0%|
|提出CSV結合確認|6 / 100|6.0%|
|厳密な共通公式確認|2 / 100|2.0%|
|代替評価承認|1 / 100|1.0%|
|公式記載または承認済み代替|94 / 100|94.0%|

判定内訳と個別検査の分母は各100件。

|項目|件数|
|---|---|
|判定|公式記録 93、完了・再審議 4、外部未達 2、代替承認 1|
|R0|PASS 100|
|R1|FAIL 2、PASS 79、UNVERIFIED 19|
|R2|PASS 3、UNVERIFIED 97|
|R3|FAIL 7、PASS 3、UNVERIFIED 90|
|R4|PASS 3、UNVERIFIED 97|
|連続到達|R0 21、R1 76、R4 3|
|関連選定の補助一致|あり 26、未確認 74|
|評価上の注記|分割制約 1、外側利用 5、対照あり 1、未確認 83、検査未完 2、選定制約 8|
|外側検証の独立性|UNVERIFIED 95、外側利用確認 5|

保存物不足は575参照。別集計の旧形式入力不足は17参照。補助照合は不足以外の関連入力を含み、R1 の判定には用いない。

## 個別判断

番号は原資料へのリンク。未達は実装・学習完了、外部評価未達。C は R0 からの連続到達。独立性の包括確認は全件未達。

|番号|履歴→案|監査判定|C|根拠|残課題・主張の限界|
|---|---|---|---|---|---|
|[001](../competitions/001-otto-group-product-classification-challenge/report.md#L15)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。E09・E10 の漏洩経路と nested 再測定を区別。LightGBM は外側で停止。|
|[002](../competitions/002-porto-seguro-safe-driver-prediction/report.md#L11)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。検証 fold で停止。3 seed の比較でも停止依存は残る。|
|[003](../competitions/003-santander-customer-transaction-prediction/report.md#L38)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。選定監査記録は採点後に作成。|
|[004](../competitions/004-home-credit-default-risk/report.md#L7)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。検証で停止。顧客間依存や時点の制約も残る。|
|[005](../competitions/005-home-credit-credit-risk-model-stability/report.md#L49)|完了→完了|公式記録|R0|原資料に最終 Private 記載|共通の公式確認は未達。旧形式入力3参照を共通検査で解決できず（関連入力の補助照合は未確認3件）|
|[006](../competitions/006-amex-default-prediction/report.md#L64)|完了→完了|公式記録|R0|原資料に最終 Private 記載|共通の公式確認は未達。保存物18参照が不足|
|[007](../competitions/007-ieee-fraud-detection/report.md#L59)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[008](../competitions/008-microsoft-malware-prediction/report.md#L83)|完了→完了|公式記録|R0|原資料に最終 Private 記載|共通の公式確認は未達。保存物54参照が不足|
|[009](../competitions/009-talkingdata-adtracking-fraud-detection/report.md#L55)|完了→完了|公式記録|R0|原資料に最終 Private 記載|共通の公式確認は未達。保存物18参照が不足|
|[010](../competitions/010-bnp-paribas-cardif-claims-management/report.md#L36)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[011](../competitions/011-allstate-claims-severity/report.md#L37)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[012](../competitions/012-mercedes-benz-greener-manufacturing/report.md#L28)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。外部評価後に保存予測から選定記録を再作成。|
|[013](../competitions/013-bosch-production-line-performance/report.md#L87)|完了→完了|公式記録|R0|最終値と構造化記録を照合|共通の公式確認は未達。保存物40参照が不足|
|[014](../competitions/014-zillow-prize-1/report.md#L60)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[015](../competitions/015-elo-merchant-category-recommendation/report.md#L16)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[016](../competitions/016-petfinder-adoption-prediction/report.md#L18)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[017](../competitions/017-riiid-test-answer-prediction/report.md#L5)|完了→完了|完了・再審議|R0|歴史的完了を維持|配布 API 非互換と HTTP 400。隔離79,124人と104問の再生記載はあるが、保存物不足で選定からの隔離・再生を再照合できない。。保存物18参照が不足|
|[018](../competitions/018-mercari-price-suggestion-challenge/report.md#L63)|完了→完了|公式記録|R4|最終値と構造化記録を照合、共通公式確認済み|上記の共通制約のみ|
|[019](../competitions/019-rossmann-store-sales/report.md#L13)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。3窓の検証で停止。全行再学習の提出とは手順が異なる。。主評価から除く対照 時間順に対するランダム分割|
|[020](../competitions/020-favorita-grocery-sales-forecasting/report.md#L67)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[021](../competitions/021-m5-forecasting-accuracy/report.md#L87)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[022](../competitions/022-m5-forecasting-uncertainty/report.md#L52)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[023](../competitions/023-ashrae-energy-prediction/report.md#L44)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[024](../competitions/024-recruit-restaurant-visitor-forecasting/report.md#L13)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。予約時刻の摂動は原本不足。E05L は漏洩対照。。主評価から除く対照 E05L とランダム分割|
|[025](../competitions/025-optiver-realized-volatility-prediction/report.md#L27)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[026](../competitions/026-optiver-trading-at-the-close/report.md#L46)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[027](../competitions/027-drw-crypto-market-prediction/report.md#L9)|完了→完了|公式記録|R1|最終値と提出CSVを結合|共通の公式確認は未達|
|[028](../competitions/028-web-traffic-time-series-forecasting/report.md#L9)|完了→完了|公式記録|R1|最終値と提出CSVを結合|共通の公式確認は未達。P02 は内側の停止指標も変更。損失単独の効果は未分離。|
|[029](../competitions/029-ventilator-pressure-prediction/report.md#L9)|完了→完了|公式記録|R1|最終値と提出CSVを結合|共通の公式確認は未達|
|[030](../competitions/030-grupo-bimbo-inventory-demand/report.md#L3)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[031](../competitions/031-LANL-Earthquake-Prediction/report.md#L26)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[032](../competitions/032-santander-value-prediction-challenge/report.md#L5)|完了→完了|公式記録|R1|最終値と提出CSVを結合|共通の公式確認は未達|
|[033](../competitions/033-h-and-m-personalized-fashion-recommendations/report.md#L5)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[034](../competitions/034-santander-product-recommendation/report.md#L41)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[035](../competitions/035-kkbox-music-recommendation-challenge/report.md#L57)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。選定文書と export のハッシュ不一致。改行差の診断のみで結合は未確認|
|[036](../competitions/036-kkbox-churn-prediction-challenge/report.md#L40)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。選定文書と export のハッシュ不一致。改行差の診断のみで結合は未確認|
|[037](../competitions/037-shopee-product-matching/report.md#L15)|完了→完了|公式記録|R0|最終値と構造化記録を照合|共通の公式確認は未達。旧形式入力9参照を共通検査で解決できず（関連入力の補助照合は一致9件）|
|[038](../competitions/038-humpback-whale-identification/report.md#L9)|完了→完了|公式記録|R1|最終値と提出CSVを結合|共通の公式確認は未達|
|[039](../competitions/039-quickdraw-doodle-recognition/report.md#L12)|完了→完了|公式記録|R1|最終値と提出CSVを結合|共通の公式確認は未達|
|[040](../competitions/040-otto-recommender-system/report.md#L10)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[041](../competitions/041-jigsaw-toxic-comment-classification-challenge/README.md#L157)|完了→完了|公式記録|R0|原資料に最終 Private 記載|共通の公式確認は未達。旧形式の重み参照。外部リビジョン未確認|
|[042](../competitions/042-jigsaw-unintended-bias-in-toxicity-classification/report.md#L65)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[043](../competitions/043-jigsaw-multilingual-toxic-comment-classification/report.md#L76)|完了→完了|完了・再審議|R0|歴史的完了を維持|最終 Notebook 中止では公式不能を確定できない。公開ラベル閲覧と選定の前後関係、F00 の対応と再生証跡を確認する。。保存物42参照が不足|
|[044](../competitions/044-jigsaw-toxic-severity-rating/report.md#L44)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。選定文書と export のハッシュ不一致。改行差の診断のみで結合は未確認|
|[045](../competitions/045-quora-question-pairs/report.md#L16)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。外部評価判明後の選定記録。|
|[046](../competitions/046-quora-insincere-questions-classification/report.md#L9)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[047](../competitions/047-google-quest-challenge/report.md#L28)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[048](../competitions/048-tweet-sentiment-extraction/report.md#L22)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[049](../competitions/049-commonlitreadabilityprize/report.md#L13)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[050](../competitions/050-commonlit-evaluate-student-summaries/report.md#L31)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[051](../competitions/051-feedback-prize-2021/report.md#L78)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[052](../competitions/052-feedback-prize-effectiveness/report.md#L45)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。選定文書と export のハッシュ不一致。改行差の診断のみで結合は未確認|
|[053](../competitions/053-feedback-prize-english-language-learning/report.md#L30)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。選定文書と export のハッシュ不一致。改行差の診断のみで結合は未確認|
|[054](../competitions/054-us-patent-phrase-to-phrase-matching/report.md#L19)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。提出は E05、E05-r2 は再評価のみ。|
|[055](../competitions/055-nbme-score-clinical-patient-notes/report.md#L57)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[056](../competitions/056-llm-detect-ai-generated-text/report.md#L32)|完了→完了|公式記録|R0|原資料に最終 Private 記載|共通の公式確認は未達。保存物15参照が不足|
|[057](../competitions/057-kaggle-llm-science-exam/report.md#L61)|完了→完了|公式記録|R0|原資料に最終 Private 記載|共通の公式確認は未達。保存物110参照が不足|
|[058](../competitions/058-eedi-mining-misconceptions-in-mathematics/report.md#L46)|完了→完了|公式記録|R0|最終値と構造化記録を照合|共通の公式確認は未達。旧形式入力3参照を共通検査で解決できず（関連入力の補助照合は一致2件、改行差1件）|
|[059](../competitions/059-cassava-leaf-disease-classification/report.md#L42)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[060](../competitions/060-state-farm-distracted-driver-detection/report.md#L11)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。運転手単位の主評価と画像ランダム分割の対照を分離。。主評価から除く対照 画像単位ランダム分割|
|[061](../competitions/061-statoil-iceberg-classifier-challenge/report.md#L10)|完了→完了|公式記録|R4|最終値と構造化記録を照合、共通公式確認済み|上記の共通制約のみ|
|[062](../competitions/062-rsna-pneumonia-detection-challenge/report.md#L71)|完了→完了|公式記録|R0|原資料に最終 Private 記載|共通の公式確認は未達。保存物26参照が不足|
|[063](../competitions/063-ranzcr-clip-catheter-line-classification/report.md#L29)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[064](../competitions/064-rsna-breast-cancer-detection/report.md#L62)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[065](../competitions/065-rsna-2022-cervical-spine-fracture-detection/report.md#L8)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[066](../competitions/066-rsna-2023-abdominal-trauma-detection/report.md#L11)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達。P6 候補内容の差し替え等。段階選定の数値再現と事前固定を区別。|
|[067](../competitions/067-rsna-2024-lumbar-spine-degenerative-classification/report.md#L7)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[068](../competitions/068-siim-isic-melanoma-classification/README.md#L57)|完了→完了|公式記録|R0|原資料に最終 Private 記載|共通の公式確認は未達。保存物43参照が不足|
|[069](../competitions/069-isic-2024-challenge/report.md#L40)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[070](../competitions/070-tgs-salt-identification-challenge/report.md#L42)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。提出後の選定監査。重複グループ除外集計は事後診断。|
|[071](../competitions/071-carvana-image-masking-challenge/report.md#L80)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。選定文書と export のハッシュ不一致。改行差の診断のみで結合は未確認|
|[072](../competitions/072-severstal-steel-defect-detection/report.md#L53)|完了→完了|公式記録|R0|最終値と構造化記録を照合|共通の公式確認は未達。旧形式入力1参照を共通検査で解決できず（関連入力の補助照合は改行差1件）|
|[073](../competitions/073-airbus-ship-detection/report.md#L77)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[074](../competitions/074-global-wheat-detection/report.md#L43)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[075](../competitions/075-vinbigdata-chest-xray-abnormalities-detection/report.md#L84)|完了→完了|公式記録|R0|最終値と構造化記録を照合|共通の公式確認は未達。保存物42参照が不足|
|[076](../competitions/076-tensorflow-great-barrier-reef/report.md#L5)|完了→完了|完了・再審議|R0|歴史的完了を維持|配布 API 非互換。動画0の隔離と3フレーム再生の記載はあるが、保存物不足で選定と再生 CSV の対応は未確認。。保存物14参照が不足|
|[077](../competitions/077-sartorius-cell-instance-segmentation/report.md#L10)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[078](../competitions/078-hubmap-organ-segmentation/report.md#L9)|完了→完了|完了・再審議|R1|歴史的完了を維持|隔離76枚とマスク一致記録は照合。直接提出400では Notebook 経路の不能を確定できず、選定隔離と再生の共通確認も未達。。ドナー代理群による分割。本人単位の独立性は未確認。|
|[079](../competitions/079-hubmap-hacking-the-human-vasculature/report.md#L60)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[080](../competitions/080-uw-madison-gi-tract-image-segmentation/report.md#L45)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[081](../competitions/081-happy-whale-and-dolphin/report.md#L7)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[082](../competitions/082-google-research-identify-contrails-reduce-global-warming/report.md#L71)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[083](../competitions/083-tensorflow-speech-recognition-challenge/report.md#L11)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[084](../competitions/084-freesound-audio-tagging-2019/report.md#L31)|完了→完了|公式記録|R0|最終値と構造化記録を照合|共通の公式確認は未達。旧形式入力1参照を共通検査で解決できず（関連入力の補助照合は要調査1件、一致2件）。旧提出参照と選定文書のバイト差。提出記録の一致まで|
|[085](../competitions/085-rfcx-species-audio-detection/report.md#L45)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。選定文書と export のハッシュ不一致。改行差の診断のみで結合は未確認|
|[086](../competitions/086-birdclef-2021/report.md#L48)|完了→完了|公式記録|R0|原資料に最終 Private 記載|共通の公式確認は未達。保存物54参照が不足|
|[087](../competitions/087-birdclef-2023/report.md#L117)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[088](../competitions/088-birdclef-2026/report.md#L52)|未達→未達|外部未達|R0|外部未達を維持|外部登録の承認待ち。承認結果と実行権限を確認する。公開音源の反復は外部評価に含めない。。保存物63参照が不足|
|[089](../competitions/089-hms-harmful-brain-activity-classification/report.md#L92)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[090](../competitions/090-child-mind-institute-detect-sleep-states/report.md#L47)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[091](../competitions/091-tlvmc-parkinsons-freezing-gait-prediction/report.md#L5)|未達→未達|外部未達|R1|外部未達を維持|6件の提出に形式エラー。見本との ID 順・列型・件数の差を再現できるまで原因は未確定。|
|[092](../competitions/092-g2net-gravitational-wave-detection/report.md#L58)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。合成テストの差はラベル不変対照でも発生。原因は未確定。|
|[093](../competitions/093-lish-moa/report.md#L35)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[094](../competitions/094-stanford-covid-vaccine/report.md#L6)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。最終計画は E07 実行後。P3 後の Private 観測が P4 以降の方針に影響した可能性は未確認。|
|[095](../competitions/095-open-problems-multimodal/report.md#L8)|完了→完了|公式記録|R1|最終値と構造化記録を照合|共通の公式確認は未達|
|[096](../competitions/096-open-problems-single-cell-perturbations/report.md#L10)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[097](../competitions/097-stanford-ribonanza-rna-folding/report.md#L29)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達|
|[098](../competitions/098-leash-BELKA/report.md#L25)|完了→完了|公式記録|R1|原資料に最終 Private 記載|共通の公式確認は未達。既存10件で外側の停止・最良 epoch 選択。P6B の小差に注意。。主評価から除く対照 E02-rand|
|[099](../competitions/099-vesuvius-challenge-ink-detection/report.md#L110)|完了→完了|公式記録|R0|原資料に最終 Private 記載|共通の公式確認は未達。保存物18参照が不足|
|[100](../competitions/100-santa-2023/report.md#L3)|未達→完了|代替承認|R4|E05 の代替3条件を確認。公式・隠しテスト採点なし|上記の共通制約のみ|
