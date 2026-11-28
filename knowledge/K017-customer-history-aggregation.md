# K017: 顧客内の履歴集約は主表に追加情報を持つ

- 状態: 再現
- 分類: 特徴量 / リレーショナル集約

## 仮説

申込時点までの顧客内履歴を1行に集約すると、申込主表だけでは表せない借入・申込・返済状況を補える。

## 観測

Home Creditの主表LightGBMのfold平均AUCは0.756908。他社借入集約は0.762628（+0.005721）、過去申込集約は0.762574（+0.005666）、返済集約は0.762466（+0.005559）。それぞれ他の履歴を追加せずに比較し、seed42の全3foldで改善した。どの履歴群が最良かは小差で確定しない。

#005 では、静的な申込情報に判断日より前の過去申込件数・経過日数を追加すると、3つの時系列窓の平均安定性スコアが 0.50292 → 0.50804。第2・第3窓は改善し、第1窓は −0.00010 だった。

## 適用条件

Home Creditの顧客1行の申込主表、ラベルを使わない顧客内集約、層化3fold、LightGBM31葉・学習率0.05。申込後更新・支払実績を除外し、集約してから一対一で結合した。履歴なしの件数は0、金額統計は欠損。#005 でもラベルを使わず過去申込を1行に集約し、各検証窓より前だけで LightGBM を学習した。

## 未検証

各集約統計量の個別寄与、顧客履歴の因果効果、別seedでの各履歴追加の単独効果、履歴同士の組合せは未検証。#004 で他社借入の全期間＋直近集約を採用した最終モデルは Private で baseline を +0.01122 上回った。全期間集約だけの外部効果の切り分けは未実施。

## 次の検証機会

EloやAmerican Expressの取引履歴で、主表・全履歴集約・期間別集約を分けて比較する。

## 証跡

| コンペ | run | 結果 |
|---|---|---|
| [#015 Elo](../competitions/015-elo-merchant-category-recommendation/report.md) | E01 → E03 | 新規加盟店の取引ソースの追加で OOF RMSE −0.04385 |
| #004 Home Credit | E01→E02 / E03 / E04 | seed42のfold平均AUC差 +0.005721 / +0.005666 / +0.005559 |
| [#007 IEEE-CIS Fraud Detection](../competitions/007-ieee-fraud-detection/report.md) | E01 → E05 | カード近似キーの過去平均額に対する取引額の比率を追加し、時系列 CV の平均 AUC は +0.003303。キー欠損の集団では低下。全行再学習では Public +0.001907、Private −0.001518。 |
| [#005 Home Credit Stability](../competitions/005-home-credit-credit-risk-model-stability/report.md) | E00 → E01 | 過去申込件数・経過日数を追加し、3窓平均安定性スコア +0.00512。 |
| [#036 KKBox Churn](../competitions/036-kkbox-churn-prediction-challenge/report.md) | E00 → E01 | 最新取引に全履歴の集約を加えると翌月 LogLoss −0.001306。２月にもいた会員では +0.00001、３月のラベル集合に初登場の会員では −0.01434。 |

[実験ログ](../competitions/004-home-credit-default-risk/experiments.jsonl) / [振り返り](../competitions/004-home-credit-default-risk/report.md)
