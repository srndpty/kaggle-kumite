# Kaggle 100本ノックの全体進捗

更新日 2026-12-28

コンペ番号と分類は [カタログ CSV](catalog/kaggle100_catalog.csv) に準拠する。着手済みのコンペ名から個別 README を開ける。
進捗を変更したときは、個別 README のチェックリストに合わせて、この表の該当行と集計を更新する。
**次のコンペを選ぶ前に、この表と `competitions/` の実態が一致しているか確かめる**
（2026-12-24 に、37 件の「未着手」が実際には着手済みだったことが分かり、着手済みのコンペを選びかけた）。

補足の欄は特記事項だけを書く。実験ごとのスコアは各コンペの `report.md` と `experiments.jsonl` を正とする。

## 集計

| 状態 | 件数 |
|---|---:|
| 完了 | 98 |
| 実装・学習完了、外部評価未達 | 2 |
| **合計** | **100** |

完了は個別の進捗チェックリストを終えたコンペを指す。#100 は代替評価を承認。#088・#091 は最終外部評価未達のため、完了件数から除く。

2026-12-28 の照合では、現行の番号と slug が一致する100件のうち、**実験済み100件、監査前の完了97件、代替承認後の完了98件**。#061 Statoil が異なる100件目。[Phase 2A](docs/phase2a-selection.md) で差し替えた旧 #018・旧 #061 は集計対象外。Phase 3 の内部集計と Phase 5 の公表値は区別する。

集計・カテゴリ・README リンクの照合は `uv run pytest tests/test_progress.py` で実行できる。

## A. 表形式・ビジネス予測（18）

| # | コンペ | 状態 | 補足 |
|---:|---|---|---|
| 001 | [Otto Group Product Classification Challenge](competitions/001-otto-group-product-classification-challenge/README.md) | 完了 | — |
| 002 | [Porto Seguro’s Safe Driver Prediction](competitions/002-porto-seguro-safe-driver-prediction/README.md) | 完了 | — |
| 003 | [Santander Customer Transaction Prediction](competitions/003-santander-customer-transaction-prediction/README.md) | 完了 | — |
| 004 | [Home Credit Default Risk](competitions/004-home-credit-default-risk/README.md) | 完了 | — |
| 005 | [Home Credit - Credit Risk Model Stability](competitions/005-home-credit-credit-risk-model-stability/README.md) | 完了 | F00 の Late Private 安定性スコア 0.36145。 |
| 006 | [American Express - Default Prediction](competitions/006-amex-default-prediction/README.md) | 完了 | — |
| 007 | [IEEE-CIS Fraud Detection](competitions/007-ieee-fraud-detection/README.md) | 完了 | — |
| 008 | [Microsoft Malware Prediction](competitions/008-microsoft-malware-prediction/README.md) | 完了 | — |
| 009 | [TalkingData AdTracking Fraud Detection Challenge](competitions/009-talkingdata-adtracking-fraud-detection/README.md) | 完了 | — |
| 010 | [BNP Paribas Cardif Claims Management](competitions/010-bnp-paribas-cardif-claims-management/README.md) | 完了 | — |
| 011 | [Allstate Claims Severity](competitions/011-allstate-claims-severity/README.md) | 完了 | E02 の Late Private MAE 1144.12303。 |
| 012 | [Mercedes-Benz Greener Manufacturing](competitions/012-mercedes-benz-greener-manufacturing/README.md) | 完了 | — |
| 013 | [Bosch Production Line Performance](competitions/013-bosch-production-line-performance/README.md) | 完了 | E04 の時系列 OOF MCC 0.130845。F00 の Late Private MCC 0.22586。 |
| 014 | [Zillow Prize: Zillow’s Home Value Prediction](competitions/014-zillow-prize-1/README.md) | 完了 | — |
| 015 | [Elo Merchant Category Recommendation](competitions/015-elo-merchant-category-recommendation/README.md) | 完了 | — |
| 016 | [PetFinder.my Adoption Prediction](competitions/016-petfinder-adoption-prediction/README.md) | 完了 | — |
| 017 | [Riiid Answer Correctness Prediction](competitions/017-riiid-test-answer-prediction/README.md) | 完了 | — |
| 018 | [Mercari Price Suggestion Challenge](competitions/018-mercari-price-suggestion-challenge/README.md) | 完了 | E02 の OOF RMSLE 0.495190、[提出60565832](competitions/018-mercari-price-suggestion-challenge/submissions.json) の Late Private 0.49216。[旧 Data Science Bowl](competitions/018-data-science-bowl-2019/README.md) |

## B. 時系列・金融・予測（14）

| # | コンペ | 状態 | 補足 |
|---:|---|---|---|
| 019 | [Rossmann Store Sales](competitions/019-rossmann-store-sales/README.md) | 完了 | — |
| 020 | [Corporación Favorita Grocery Sales Forecasting](competitions/020-favorita-grocery-sales-forecasting/README.md) | 完了 | — |
| 021 | [M5 Forecasting - Accuracy](competitions/021-m5-forecasting-accuracy/README.md) | 完了 | — |
| 022 | [M5 Forecasting - Uncertainty](competitions/022-m5-forecasting-uncertainty/README.md) | 完了 | — |
| 023 | [ASHRAE - Great Energy Predictor III](competitions/023-ashrae-energy-prediction/README.md) | 完了 | F00 の Late Private RMSLE 1.442。 |
| 024 | [Recruit Restaurant Visitor Forecasting](competitions/024-recruit-restaurant-visitor-forecasting/README.md) | 完了 | — |
| 025 | [Optiver Realized Volatility Prediction](competitions/025-optiver-realized-volatility-prediction/README.md) | 完了 | F00 の Late Private RMSPE 0.25143。 |
| 026 | [Optiver - Trading at the Close](competitions/026-optiver-trading-at-the-close/README.md) | 完了 | E01-r2 の OOF MAE 5.93363、F00 の Late Private MAE 5.5239。 |
| 027 | [DRW - Crypto Market Prediction](competitions/027-drw-crypto-market-prediction/README.md) | 完了 | — |
| 028 | [Web Traffic Time Series Forecasting](competitions/028-web-traffic-time-series-forecasting/README.md) | 完了 | — |
| 029 | [Google Brain - Ventilator Pressure Prediction](competitions/029-ventilator-pressure-prediction/README.md) | 完了 | — |
| 030 | [Grupo Bimbo Inventory Demand](competitions/030-grupo-bimbo-inventory-demand/README.md) | 完了 | E03 の Private RMSLE 0.52047。 |
| 031 | [LANL Earthquake Prediction](competitions/031-LANL-Earthquake-Prediction/README.md) | 完了 | E04 の OOF MAE 2.24701、F00 の Late Private MAE 2.62490。 |
| 032 | [Santander Value Prediction Challenge](competitions/032-santander-value-prediction-challenge/README.md) | 完了 | R00 の OOF RMSLE 0.5622、F00 の Late Private 0.58524（復元値の置換を含む）。 |

## C. 推薦・検索・ランキング（8）

| # | コンペ | 状態 | 補足 |
|---:|---|---|---|
| 033 | [H&M Personalized Fashion Recommendations](competitions/033-h-and-m-personalized-fashion-recommendations/README.md) | 完了 | E06 の OOF MAP@12 0.03348、F00 の Late Private 0.02899。 |
| 034 | [Santander Product Recommendation](competitions/034-santander-product-recommendation/README.md) | 完了 | — |
| 035 | [WSDM - KKBox's Music Recommendation Challenge](competitions/035-kkbox-music-recommendation-challenge/README.md) | 完了 | — |
| 036 | [WSDM - KKBox's Churn Prediction Challenge](competitions/036-kkbox-churn-prediction-challenge/README.md) | 完了 | — |
| 037 | [Shopee - Price Match Guarantee](competitions/037-shopee-product-matching/README.md) | 完了 | E04 の Late Private F1 0.638。 |
| 038 | [Humpback Whale Identification](competitions/038-humpback-whale-identification/README.md) | 完了 | — |
| 039 | [Quick, Draw! Doodle Recognition Challenge](competitions/039-quickdraw-doodle-recognition/README.md) | 完了 | P04 の OOF MAP@3 0.86782、F00 の Late Private 0.90642。 |
| 040 | [OTTO – Multi-Objective Recommender System](competitions/040-otto-recommender-system/README.md) | 完了 | E02-final の OOF 加重 Recall@20 0.48643、F00 の Late Private 0.49002。 |

## D. NLP・LLM（18）

| # | コンペ | 状態 | 補足 |
|---:|---|---|---|
| 041 | [Jigsaw Toxic Comment Classification Challenge](competitions/041-jigsaw-toxic-comment-classification-challenge/README.md) | 完了 | — |
| 042 | [Jigsaw Unintended Bias in Toxicity Classification](competitions/042-jigsaw-unintended-bias-in-toxicity-classification/README.md) | 完了 | 公式公開データで最終モデルをローカル採点。 |
| 043 | [Jigsaw Multilingual Toxic Comment Classification](competitions/043-jigsaw-multilingual-toxic-comment-classification/README.md) | 完了 | — |
| 044 | [Jigsaw Rate Severity of Toxic Comments](competitions/044-jigsaw-toxic-severity-rating/README.md) | 完了 | — |
| 045 | [Quora Question Pairs](competitions/045-quora-question-pairs/README.md) | 完了 | — |
| 046 | [Quora Insincere Questions Classification](competitions/046-quora-insincere-questions-classification/README.md) | 完了 | E02 の OOF F1 0.62319、Late Private F1 0.63519。 |
| 047 | [Google QUEST Q&A Labeling](competitions/047-google-quest-challenge/README.md) | 完了 | F01 の Late Private Spearman 0.28560。CV 勝者 F00 は採点形式エラー。 |
| 048 | [Tweet Sentiment Extraction](competitions/048-tweet-sentiment-extraction/README.md) | 完了 | — |
| 049 | [CommonLit Readability Prize](competitions/049-commonlitreadabilityprize/README.md) | 完了 | — |
| 050 | [CommonLit - Evaluate Student Summaries](competitions/050-commonlit-evaluate-student-summaries/README.md) | 完了 | — |
| 051 | [Feedback Prize - Evaluating Student Writing](competitions/051-feedback-prize-2021/README.md) | 完了 | — |
| 052 | [Feedback Prize - Predicting Effective Arguments](competitions/052-feedback-prize-effectiveness/README.md) | 完了 | — |
| 053 | [Feedback Prize - English Language Learning](competitions/053-feedback-prize-english-language-learning/README.md) | 完了 | — |
| 054 | [U.S. Patent Phrase to Phrase Matching](competitions/054-us-patent-phrase-to-phrase-matching/README.md) | 完了 | E05 の Late Private Pearson 0.4864。 |
| 055 | [NBME - Score Clinical Patient Notes](competitions/055-nbme-score-clinical-patient-notes/README.md) | 完了 | dropout 修正後の E03-dropout は OOF micro-F1 0.79770、F02 の Late Private 0.81945。 |
| 056 | [LLM - Detect AI Generated Text](competitions/056-llm-detect-ai-generated-text/README.md) | 完了 | E02-r3 の OOF AUC 0.96844、F01 の Late Public 0.67359、Private 0.49414。診断の文字 n-gram（F02）は Private 0.63741 で順位が逆転。 |
| 057 | [Kaggle - LLM Science Exam](competitions/057-kaggle-llm-science-exam/README.md) | 完了 | — |
| 058 | [Eedi - Mining Misconceptions in Mathematics](competitions/058-eedi-mining-misconceptions-in-mathematics/README.md) | 完了 | — |

## E. Computer Vision（24）

| # | コンペ | 状態 | 補足 |
|---:|---|---|---|
| 059 | [Cassava Leaf Disease Classification](competitions/059-cassava-leaf-disease-classification/README.md) | 完了 | — |
| 060 | [State Farm Distracted Driver Detection](competitions/060-state-farm-distracted-driver-detection/README.md) | 完了 | — |
| 061 | [Statoil/C-CORE Iceberg Classifier Challenge](competitions/061-statoil-iceberg-classifier-challenge/README.md) | 完了 | [選定モデルを公式採点](competitions/061-statoil-iceberg-classifier-challenge/report.md)。[旧 Planet](competitions/061-planet-understanding-the-amazon-from-space/README.md) |
| 062 | [RSNA Pneumonia Detection Challenge](competitions/062-rsna-pneumonia-detection-challenge/README.md) | 完了 | — |
| 063 | [RANZCR CLiP - Catheter and Line Position Challenge](competitions/063-ranzcr-clip-catheter-line-classification/README.md) | 完了 | E01 の Private macro AUC 0.94553。 |
| 064 | [RSNA Breast Cancer Detection](competitions/064-rsna-breast-cancer-detection/README.md) | 完了 | — |
| 065 | [RSNA 2022 Cervical Spine Fracture Detection](competitions/065-rsna-2022-cervical-spine-fracture-detection/README.md) | 完了 | — |
| 066 | [RSNA 2023 Abdominal Trauma Detection](competitions/066-rsna-2023-abdominal-trauma-detection/README.md) | 完了 | E06 の OOF 0.501537、[提出60473184](competitions/066-rsna-2023-abdominal-trauma-detection/analysis/p7-submission-60473184.json) の Late Private 0.52839。 |
| 067 | [RSNA 2024 Lumbar Spine Degenerative Classification](competitions/067-rsna-2024-lumbar-spine-degenerative-classification/README.md) | 完了 | — |
| 068 | [SIIM-ISIC Melanoma Classification](competitions/068-siim-isic-melanoma-classification/README.md) | 完了 | — |
| 069 | [ISIC 2024 - Skin Cancer Detection with 3D-TBP](competitions/069-isic-2024-challenge/README.md) | 完了 | E04 の OOF pAUC 0.15543、F01 の Late Private pAUC 0.14107。 |
| 070 | [TGS Salt Identification Challenge](competitions/070-tgs-salt-identification-challenge/README.md) | 完了 | — |
| 071 | [Carvana Image Masking Challenge](competitions/071-carvana-image-masking-challenge/README.md) | 完了 | — |
| 072 | [Severstal: Steel Defect Detection](competitions/072-severstal-steel-defect-detection/README.md) | 完了 | E04 の OOF Dice 0.92488、Late Private Dice 0.88359。 |
| 073 | [Airbus Ship Detection Challenge](competitions/073-airbus-ship-detection/README.md) | 完了 | — |
| 074 | [Global Wheat Detection](competitions/074-global-wheat-detection/README.md) | 完了 | — |
| 075 | [VinBigData Chest X-ray Abnormalities Detection](competitions/075-vinbigdata-chest-xray-abnormalities-detection/README.md) | 完了 | — |
| 076 | [TensorFlow - Help Protect the Great Barrier Reef](competitions/076-tensorflow-great-barrier-reef/README.md) | 完了 | — |
| 077 | [Sartorius - Cell Instance Segmentation](competitions/077-sartorius-cell-instance-segmentation/README.md) | 完了 | S00 の OOF AP 0.23359、F00 の Late Private AP 0.268。 |
| 078 | [HuBMAP + HPA - Hacking the Human Body](competitions/078-hubmap-organ-segmentation/README.md) | 完了 | — |
| 079 | [HuBMAP - Hacking the Human Vasculature](competitions/079-hubmap-hacking-the-human-vasculature/README.md) | 完了 | F01 の Late Private AP 0.248。[全体CI](https://github.com/srndpty/kaggle-kumite/actions/runs/52056227157/job/160958566832) で #092 を含む検査が通過。 |
| 080 | [UW-Madison GI Tract Image Segmentation](competitions/080-uw-madison-gi-tract-image-segmentation/README.md) | 完了 | — |
| 081 | [Happywhale - Whale and Dolphin Identification](competitions/081-happy-whale-and-dolphin/README.md) | 完了 | E00 の OOF MAP@5 0.01131、F00 の Late Private 0.04969。P6 診断の P6AB は Private 0.07625。 |
| 082 | [Google Research - Identify Contrails to Reduce Global Warming](competitions/082-google-research-identify-contrails-reduce-global-warming/README.md) | 完了 | — |

## F. 音声・波形・センサ（10）

| # | コンペ | 状態 | 補足 |
|---:|---|---|---|
| 083 | [TensorFlow Speech Recognition Challenge](competitions/083-tensorflow-speech-recognition-challenge/README.md) | 完了 | — |
| 084 | [Freesound Audio Tagging 2019](competitions/084-freesound-audio-tagging-2019/README.md) | 完了 | — |
| 085 | [Rainforest Connection Species Audio Detection](competitions/085-rfcx-species-audio-detection/README.md) | 完了 | — |
| 086 | [BirdCLEF 2021 - Birdcall Identification](competitions/086-birdclef-2021/README.md) | 完了 | E00-final の CV F1 0.637083、Late Public 0.5422、Private 0.4535。 |
| 087 | [BirdCLEF 2023](competitions/087-birdclef-2023/README.md) | 完了 | — |
| 088 | [BirdCLEF+ 2026](competitions/088-birdclef-2026/README.md) | 実装・学習完了、外部評価未達 | E03-final の OOF AUC 0.649173。最終モデルは外部登録の承認待ち。 |
| 089 | [HMS - Harmful Brain Activity Classification](competitions/089-hms-harmful-brain-activity-classification/README.md) | 完了 | — |
| 090 | [Child Mind Institute - Detect Sleep States](competitions/090-child-mind-institute-detect-sleep-states/README.md) | 完了 | — |
| 091 | [Parkinson's Freezing of Gait Prediction](competitions/091-tlvmc-parkinsons-freezing-gait-prediction/README.md) | 実装・学習完了、外部評価未達 | P0・P7 の外部評価が未完了。E04 を選定済み。形式エラーのため再提出を保留。 |
| 092 | [G2Net Gravitational Wave Detection](competitions/092-g2net-gravitational-wave-detection/README.md) | 完了 | E04 の OOF AUC 0.78815、F00 の Late Private AUC 0.79573。 |

## G. 科学・分子・最適化（8）

| # | コンペ | 状態 | 補足 |
|---:|---|---|---|
| 093 | [Mechanisms of Action (MoA) Prediction](competitions/093-lish-moa/README.md) | 完了 | — |
| 094 | [OpenVaccine: COVID-19 mRNA Vaccine Degradation Prediction](competitions/094-stanford-covid-vaccine/README.md) | 完了 | — |
| 095 | [Open Problems - Multimodal Single-Cell Integration](competitions/095-open-problems-multimodal/README.md) | 完了 | — |
| 096 | [Open Problems – Single-Cell Perturbations](competitions/096-open-problems-single-cell-perturbations/README.md) | 完了 | — |
| 097 | [Stanford Ribonanza RNA Folding](competitions/097-stanford-ribonanza-rna-folding/README.md) | 完了 | — |
| 098 | [NeurIPS 2024 - Predict New Medicines with BELKA](competitions/098-leash-BELKA/README.md) | 完了 | — |
| 099 | [Vesuvius Challenge - Ink Detection](competitions/099-vesuvius-challenge-ink-detection/README.md) | 完了 | — |
| 100 | [Santa 2023 - The Polytope Permutation Puzzle](competitions/100-santa-2023/README.md) | 完了 | 代替評価承認。 E05 は全398問のローカル再生で1,199,151手。公式サンプルの採点が2回とも異常終了。 |
