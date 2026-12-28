# Phase 3D.2　暫定判定一覧

[判定基準](final-verdict-policy.md)・[改善候補](final-verdict-backlog.md)。内部審議用。歴史的な判定は保持し、最終判定は全件保留。

## 指標別の内訳

分母は各行の現行コンペ数。分子は区分ごとの件数。同じ案件が異なる軸に現れるため行間の合計は取らない。

|指標|分母|分子|
|---|---:|---|
|実験実施|100|PASS 100|
|当時の契約|100|0 38、1 27、2 9、3 26|
|外部評価|100|代替審議 4、代替承認候補 1、公式記載 93、未達 2|
|共通確認|100|alternative_verified 1、final_official 2、unverified 97|
|公式記載の照合|100|document 63、export_csv 6、receipt 24、公式記載なし 7|
|R0|100|PASS 100|
|R1|100|FAIL 2、PASS 79、UNVERIFIED 19|
|R2|100|PASS 3、UNVERIFIED 97|
|R3|100|FAIL 7、PASS 3、UNVERIFIED 90|
|R4|100|PASS 3、UNVERIFIED 97|
|連続到達|100|R0 21、R1 76、R4 3|
|関連選定の補助一致|100|あり 26、未確認 74|
|評価上の注記|100|分割制約 1、外側利用 5、対照あり 1、未確認 83、検査未完 2、選定制約 8|
|外側検証の独立性|100|UNVERIFIED 95、外側利用確認 5|
|歴史的判定と暫定案|100|完了 → 公式記載候補 93、完了 → 追加審議 4、実装・学習完了、外部評価未達 → 代替承認候補 1、実装・学習完了、外部評価未達 → 未達 2|
|歴史的判定との差|100|変更審議 1、完了再審議 4、未達継続 2、維持候補 93|

## コンペ別の根拠

番号から評価資料へ移動できる。C の5文字は R0〜R4 の個別状態で、○ は PASS、× は FAIL、? は UNVERIFIED、! は ERROR。補助は最終構成に関係する選定文書の一致数。履歴の「未達」は実装・学習完了、外部評価未達。

|番号・slug|履歴|暫定案|A|B 経路・証拠|C 到達・個別|補助|D 注記|改善|
|---|---|---|---|---|---|---:|---|---|
|[001 otto-group-product-classification-challenge](../competitions/001-otto-group-product-classification-challenge/report.md#L15)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|[外側利用](../competitions/001-otto-group-product-classification-challenge/report.md#L49)|E|
|[002 porto-seguro-safe-driver-prediction](../competitions/002-porto-seguro-safe-driver-prediction/report.md#L11)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|[外側利用](../competitions/002-porto-seguro-safe-driver-prediction/report.md#L13)||
|[003 santander-customer-transaction-prediction](../competitions/003-santander-customer-transaction-prediction/report.md#L38)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|[選定制約](../competitions/003-santander-customer-transaction-prediction/report.md#L43)||
|[004 home-credit-default-risk](../competitions/004-home-credit-default-risk/report.md#L7)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|[外側利用](../competitions/004-home-credit-default-risk/report.md#L9)||
|[005 home-credit-credit-risk-model-stability](../competitions/005-home-credit-credit-risk-model-stability/report.md#L49)|完了|公式記載候補|PASS|reported / document|R0 ○????|0|未確認||
|[006 amex-default-prediction](../competitions/006-amex-default-prediction/report.md#L64)|完了|公式記載候補|PASS|reported / document|R0 ○????|0|未確認|C|
|[007 ieee-fraud-detection](../competitions/007-ieee-fraud-detection/report.md#L59)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[008 microsoft-malware-prediction](../competitions/008-microsoft-malware-prediction/report.md#L83)|完了|公式記載候補|PASS|reported / document|R0 ○????|0|未確認|C|
|[009 talkingdata-adtracking-fraud-detection](../competitions/009-talkingdata-adtracking-fraud-detection/report.md#L55)|完了|公式記載候補|PASS|reported / document|R0 ○????|0|未確認|C|
|[010 bnp-paribas-cardif-claims-management](../competitions/010-bnp-paribas-cardif-claims-management/report.md#L36)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[011 allstate-claims-severity](../competitions/011-allstate-claims-severity/report.md#L37)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[012 mercedes-benz-greener-manufacturing](../competitions/012-mercedes-benz-greener-manufacturing/report.md#L28)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|[選定制約](../competitions/012-mercedes-benz-greener-manufacturing/report.md#L63)||
|[013 bosch-production-line-performance](../competitions/013-bosch-production-line-performance/report.md#L87)|完了|公式記載候補|PASS|reported / receipt|R0 ○????|0|未確認|C|
|[014 zillow-prize-1](../competitions/014-zillow-prize-1/report.md#L60)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[015 elo-merchant-category-recommendation](../competitions/015-elo-merchant-category-recommendation/report.md#L16)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[016 petfinder-adoption-prediction](../competitions/016-petfinder-adoption-prediction/report.md#L18)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[017 riiid-test-answer-prediction](../competitions/017-riiid-test-answer-prediction/report.md#L5)|完了|追加審議|PASS|runtime / document|R0 ○????|0|未確認|B C|
|[018 mercari-price-suggestion-challenge](../competitions/018-mercari-price-suggestion-challenge/report.md#L63)|完了|公式記載候補|PASS|final_official / receipt|R4 ○○○○○|0|未確認||
|[019 rossmann-store-sales](../competitions/019-rossmann-store-sales/report.md#L13)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|[外側利用](../competitions/019-rossmann-store-sales/report.md#L16)|E|
|[020 favorita-grocery-sales-forecasting](../competitions/020-favorita-grocery-sales-forecasting/report.md#L67)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[021 m5-forecasting-accuracy](../competitions/021-m5-forecasting-accuracy/report.md#L87)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[022 m5-forecasting-uncertainty](../competitions/022-m5-forecasting-uncertainty/report.md#L52)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[023 ashrae-energy-prediction](../competitions/023-ashrae-energy-prediction/report.md#L44)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[024 recruit-restaurant-visitor-forecasting](../competitions/024-recruit-restaurant-visitor-forecasting/report.md#L13)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|[検査未完](../competitions/024-recruit-restaurant-visitor-forecasting/report.md#L36)||
|[025 optiver-realized-volatility-prediction](../competitions/025-optiver-realized-volatility-prediction/report.md#L27)|完了|公式記載候補|PASS|reported / document|R1 ○○???|1|未確認||
|[026 optiver-trading-at-the-close](../competitions/026-optiver-trading-at-the-close/report.md#L46)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[027 drw-crypto-market-prediction](../competitions/027-drw-crypto-market-prediction/report.md#L9)|完了|公式記載候補|PASS|reported / export_csv|R1 ○○???|0|未確認||
|[028 web-traffic-time-series-forecasting](../competitions/028-web-traffic-time-series-forecasting/report.md#L9)|完了|公式記載候補|PASS|reported / export_csv|R1 ○○???|1|[選定制約](../competitions/028-web-traffic-time-series-forecasting/report.md#L47)||
|[029 ventilator-pressure-prediction](../competitions/029-ventilator-pressure-prediction/report.md#L9)|完了|公式記載候補|PASS|reported / export_csv|R1 ○○???|1|未確認||
|[030 grupo-bimbo-inventory-demand](../competitions/030-grupo-bimbo-inventory-demand/report.md#L3)|完了|公式記載候補|PASS|reported / document|R1 ○○???|1|未確認||
|[031 LANL-Earthquake-Prediction](../competitions/031-LANL-Earthquake-Prediction/report.md#L26)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[032 santander-value-prediction-challenge](../competitions/032-santander-value-prediction-challenge/report.md#L5)|完了|公式記載候補|PASS|reported / export_csv|R1 ○○???|1|未確認||
|[033 h-and-m-personalized-fashion-recommendations](../competitions/033-h-and-m-personalized-fashion-recommendations/report.md#L5)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[034 santander-product-recommendation](../competitions/034-santander-product-recommendation/report.md#L41)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[035 kkbox-music-recommendation-challenge](../competitions/035-kkbox-music-recommendation-challenge/report.md#L57)|完了|公式記載候補|PASS|reported / document|R1 ○○?×?|0|未確認|D|
|[036 kkbox-churn-prediction-challenge](../competitions/036-kkbox-churn-prediction-challenge/report.md#L40)|完了|公式記載候補|PASS|reported / document|R1 ○○?×?|0|未確認|D|
|[037 shopee-product-matching](../competitions/037-shopee-product-matching/report.md#L15)|完了|公式記載候補|PASS|reported / receipt|R0 ○????|0|未確認||
|[038 humpback-whale-identification](../competitions/038-humpback-whale-identification/report.md#L9)|完了|公式記載候補|PASS|reported / export_csv|R1 ○○???|1|未確認||
|[039 quickdraw-doodle-recognition](../competitions/039-quickdraw-doodle-recognition/report.md#L12)|完了|公式記載候補|PASS|reported / export_csv|R1 ○○???|1|未確認||
|[040 otto-recommender-system](../competitions/040-otto-recommender-system/report.md#L10)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[041 jigsaw-toxic-comment-classification-challenge](../competitions/041-jigsaw-toxic-comment-classification-challenge/README.md#L157)|完了|公式記載候補|PASS|reported / document|R0 ○×???|0|未確認|D|
|[042 jigsaw-unintended-bias-in-toxicity-classification](../competitions/042-jigsaw-unintended-bias-in-toxicity-classification/report.md#L65)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[043 jigsaw-multilingual-toxic-comment-classification](../competitions/043-jigsaw-multilingual-toxic-comment-classification/report.md#L76)|完了|追加審議|PASS|public_labels / document|R0 ○????|0|未確認|B C|
|[044 jigsaw-toxic-severity-rating](../competitions/044-jigsaw-toxic-severity-rating/report.md#L44)|完了|公式記載候補|PASS|reported / document|R1 ○○?×?|1|未確認|D|
|[045 quora-question-pairs](../competitions/045-quora-question-pairs/report.md#L16)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|[選定制約](../competitions/045-quora-question-pairs/report.md#L64)||
|[046 quora-insincere-questions-classification](../competitions/046-quora-insincere-questions-classification/report.md#L9)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[047 google-quest-challenge](../competitions/047-google-quest-challenge/report.md#L28)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|1|未確認||
|[048 tweet-sentiment-extraction](../competitions/048-tweet-sentiment-extraction/report.md#L22)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|0|未確認||
|[049 commonlitreadabilityprize](../competitions/049-commonlitreadabilityprize/report.md#L13)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[050 commonlit-evaluate-student-summaries](../competitions/050-commonlit-evaluate-student-summaries/report.md#L31)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[051 feedback-prize-2021](../competitions/051-feedback-prize-2021/report.md#L78)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|0|未確認||
|[052 feedback-prize-effectiveness](../competitions/052-feedback-prize-effectiveness/report.md#L45)|完了|公式記載候補|PASS|reported / document|R1 ○○?×?|1|未確認|D|
|[053 feedback-prize-english-language-learning](../competitions/053-feedback-prize-english-language-learning/report.md#L30)|完了|公式記載候補|PASS|reported / document|R1 ○○?×?|2|未確認|D|
|[054 us-patent-phrase-to-phrase-matching](../competitions/054-us-patent-phrase-to-phrase-matching/report.md#L19)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|[選定制約](../competitions/054-us-patent-phrase-to-phrase-matching/report.md#L25)||
|[055 nbme-score-clinical-patient-notes](../competitions/055-nbme-score-clinical-patient-notes/report.md#L57)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|1|未確認||
|[056 llm-detect-ai-generated-text](../competitions/056-llm-detect-ai-generated-text/report.md#L32)|完了|公式記載候補|PASS|reported / document|R0 ○????|0|未確認|C|
|[057 kaggle-llm-science-exam](../competitions/057-kaggle-llm-science-exam/report.md#L61)|完了|公式記載候補|PASS|reported / document|R0 ○????|0|未確認|C|
|[058 eedi-mining-misconceptions-in-mathematics](../competitions/058-eedi-mining-misconceptions-in-mathematics/report.md#L46)|完了|公式記載候補|PASS|reported / receipt|R0 ○????|0|未確認||
|[059 cassava-leaf-disease-classification](../competitions/059-cassava-leaf-disease-classification/report.md#L42)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[060 state-farm-distracted-driver-detection](../competitions/060-state-farm-distracted-driver-detection/report.md#L11)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|[対照あり](../competitions/060-state-farm-distracted-driver-detection/report.md#L23)||
|[061 statoil-iceberg-classifier-challenge](../competitions/061-statoil-iceberg-classifier-challenge/report.md#L10)|完了|公式記載候補|PASS|final_official / receipt|R4 ○○○○○|0|未確認||
|[062 rsna-pneumonia-detection-challenge](../competitions/062-rsna-pneumonia-detection-challenge/report.md#L71)|完了|公式記載候補|PASS|reported / document|R0 ○????|0|未確認|C|
|[063 ranzcr-clip-catheter-line-classification](../competitions/063-ranzcr-clip-catheter-line-classification/report.md#L29)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|1|未確認||
|[064 rsna-breast-cancer-detection](../competitions/064-rsna-breast-cancer-detection/report.md#L62)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[065 rsna-2022-cervical-spine-fracture-detection](../competitions/065-rsna-2022-cervical-spine-fracture-detection/report.md#L8)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|1|未確認||
|[066 rsna-2023-abdominal-trauma-detection](../competitions/066-rsna-2023-abdominal-trauma-detection/report.md#L11)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|1|[選定制約](../competitions/066-rsna-2023-abdominal-trauma-detection/report.md#L396)||
|[067 rsna-2024-lumbar-spine-degenerative-classification](../competitions/067-rsna-2024-lumbar-spine-degenerative-classification/report.md#L7)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|1|未確認||
|[068 siim-isic-melanoma-classification](../competitions/068-siim-isic-melanoma-classification/README.md#L57)|完了|公式記載候補|PASS|reported / document|R0 ○????|0|未確認|C|
|[069 isic-2024-challenge](../competitions/069-isic-2024-challenge/report.md#L40)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|0|未確認||
|[070 tgs-salt-identification-challenge](../competitions/070-tgs-salt-identification-challenge/report.md#L42)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|[選定制約](../competitions/070-tgs-salt-identification-challenge/report.md#L49)||
|[071 carvana-image-masking-challenge](../competitions/071-carvana-image-masking-challenge/report.md#L80)|完了|公式記載候補|PASS|reported / document|R1 ○○?×?|0|未確認|D|
|[072 severstal-steel-defect-detection](../competitions/072-severstal-steel-defect-detection/report.md#L53)|完了|公式記載候補|PASS|reported / receipt|R0 ○????|0|未確認||
|[073 airbus-ship-detection](../competitions/073-airbus-ship-detection/report.md#L77)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|0|未確認||
|[074 global-wheat-detection](../competitions/074-global-wheat-detection/report.md#L43)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|0|未確認||
|[075 vinbigdata-chest-xray-abnormalities-detection](../competitions/075-vinbigdata-chest-xray-abnormalities-detection/report.md#L84)|完了|公式記載候補|PASS|reported / receipt|R0 ○????|0|未確認|C|
|[076 tensorflow-great-barrier-reef](../competitions/076-tensorflow-great-barrier-reef/report.md#L5)|完了|追加審議|PASS|runtime / document|R0 ○????|0|未確認|B C|
|[077 sartorius-cell-instance-segmentation](../competitions/077-sartorius-cell-instance-segmentation/report.md#L10)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[078 hubmap-organ-segmentation](../competitions/078-hubmap-organ-segmentation/report.md#L9)|完了|追加審議|PASS|cli_only / document|R1 ○○???|1|[分割制約](../competitions/078-hubmap-organ-segmentation/report.md#L10)|A|
|[079 hubmap-hacking-the-human-vasculature](../competitions/079-hubmap-hacking-the-human-vasculature/report.md#L60)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|1|未確認||
|[080 uw-madison-gi-tract-image-segmentation](../competitions/080-uw-madison-gi-tract-image-segmentation/report.md#L45)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[081 happy-whale-and-dolphin](../competitions/081-happy-whale-and-dolphin/report.md#L7)|完了|公式記載候補|PASS|reported / document|R1 ○○???|1|未確認||
|[082 google-research-identify-contrails-reduce-global-warming](../competitions/082-google-research-identify-contrails-reduce-global-warming/report.md#L71)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[083 tensorflow-speech-recognition-challenge](../competitions/083-tensorflow-speech-recognition-challenge/report.md#L11)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|0|未確認||
|[084 freesound-audio-tagging-2019](../competitions/084-freesound-audio-tagging-2019/report.md#L31)|完了|公式記載候補|PASS|reported / receipt|R0 ○×???|0|未確認|D|
|[085 rfcx-species-audio-detection](../competitions/085-rfcx-species-audio-detection/report.md#L45)|完了|公式記載候補|PASS|reported / document|R1 ○○?×?|1|未確認|D|
|[086 birdclef-2021](../competitions/086-birdclef-2021/report.md#L48)|完了|公式記載候補|PASS|reported / document|R0 ○????|0|未確認|C|
|[087 birdclef-2023](../competitions/087-birdclef-2023/report.md#L117)|完了|公式記載候補|PASS|reported / document|R1 ○○???|1|未確認||
|[088 birdclef-2026](../competitions/088-birdclef-2026/report.md#L52)|未達|未達|PASS|approval_pending / document|R0 ○????|0|未確認|A C|
|[089 hms-harmful-brain-activity-classification](../competitions/089-hms-harmful-brain-activity-classification/report.md#L92)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|0|未確認||
|[090 child-mind-institute-detect-sleep-states](../competitions/090-child-mind-institute-detect-sleep-states/report.md#L47)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|0|未確認||
|[091 tlvmc-parkinsons-freezing-gait-prediction](../competitions/091-tlvmc-parkinsons-freezing-gait-prediction/report.md#L5)|未達|未達|PASS|failed / document|R1 ○○???|0|未確認|A|
|[092 g2net-gravitational-wave-detection](../competitions/092-g2net-gravitational-wave-detection/report.md#L58)|完了|公式記載候補|PASS|reported / document|R1 ○○???|1|[検査未完](../docs/audit-phase3b.md#L89)||
|[093 lish-moa](../competitions/093-lish-moa/report.md#L35)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[094 stanford-covid-vaccine](../competitions/094-stanford-covid-vaccine/report.md#L6)|完了|公式記載候補|PASS|reported / document|R1 ○○???|1|[選定制約](../competitions/094-stanford-covid-vaccine/report.md#L31)||
|[095 open-problems-multimodal](../competitions/095-open-problems-multimodal/report.md#L8)|完了|公式記載候補|PASS|reported / receipt|R1 ○○???|1|未確認||
|[096 open-problems-single-cell-perturbations](../competitions/096-open-problems-single-cell-perturbations/report.md#L10)|完了|公式記載候補|PASS|reported / document|R1 ○○???|0|未確認||
|[097 stanford-ribonanza-rna-folding](../competitions/097-stanford-ribonanza-rna-folding/report.md#L29)|完了|公式記載候補|PASS|reported / document|R1 ○○???|1|未確認||
|[098 leash-BELKA](../competitions/098-leash-BELKA/report.md#L25)|完了|公式記載候補|PASS|reported / document|R1 ○○???|1|[外側利用](../competitions/098-leash-BELKA/report.md#L28)||
|[099 vesuvius-challenge-ink-detection](../competitions/099-vesuvius-challenge-ink-detection/report.md#L110)|完了|公式記載候補|PASS|reported / document|R0 ○????|0|未確認|C|
|[100 santa-2023](../competitions/100-santa-2023/report.md#L3)|未達|代替承認候補|PASS|alternative_verified / document|R4 ○○○○○|0|未確認||
