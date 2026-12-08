# K076: 行単位 RMSE が右裾に歪む多出力回帰では MRRMSE 損失の直接最適化が有効

- 状態: 仮説
- 分類: モデル・損失関数

## 仮説

数千〜数万次元の多出力回帰で行単位 RMSE の平均（MRRMSE）を評価指標とし、行ごとの応答振幅が強く右裾に歪んでいる場合、二乗誤差（MSE）最小化では少数の極端振幅行が勾配を支配して通常行の予測を歪める。行単位 RMSE をそのまま 1 乗スケールで平均する MRRMSE 損失を直接最適化するモデルへ切り替えることで、低〜中活性行の過大予測を抑え全体 MRRMSE を大きく改善できる。

## 観測

- #096 Open Problems – Single-Cell Perturbations（614 行 × 18,211 遺伝子、主分割 `celltype-anchor-v1` 514 非アンカー検証行、MRRMSE）:
  - ゼロ予測の行 RMSE は中央値 0.6605・95% 点 4.3626・最大 20.8164 と強く右裾に歪み、MSE では最大行が中央値行の約 900 倍の二乗誤差重みを持つ。
  - 同一の One-Hot 入力（`cell_type` + `sm_name`）に対し、MSE 最小化 Multi-Output Ridge（`E00`）は OOF MRRMSE **1.526703** で全 0 予測（1.006599）を大きく下回った。
  - 行単位 MRRMSE 損失（$\sqrt{\frac{1}{G}\sum_g (\hat{y}_{ig}-y_{ig})^2 + 10^{-8}}$ の平均）を直接最適化する 1 層 PyTorch MLP（`E04`）は OOF MRRMSE **1.167209**（差 **−0.359493**、化合物クラスタ bootstrap 95% CI `[-0.4154, -0.3018]`、全 4 fold で大幅改善）。全量再学習の Late Submission（`F-P4`）でも Public **0.658** / Private **0.885** と全 0 ダミー（0.666 / 0.902）を上回った。
  - 活性強度四分位（Q1〜Q4）別では、Q1（低活性）が 1.1756 → 0.6772、Q2 が 1.4067 → 0.8620、Q3 が 1.4076 → 1.0514 と低〜中活性行での過大予測が劇的に縮小した（`analysis/p7.json`）。
  - 一方、`E04` の損失を `0.5 * MRRMSE + 0.5 * LogCosh` に変えた `P6B` は **1.195503**（+0.028294 悪化、95% CI `[+0.0209, +0.0355]`）であり、単独では純粋な MRRMSE 損失の方が優れていた。

## 適用条件

- 多出力回帰で行単位の L2 ノルム（MRRMSE 等）の平均が評価指標であり、サンプル間の振幅に 1 桁以上の右裾歪みがある場合。
- 関連する単一出力での MAE 対 L2 の知見（K031, K040）の、行単位多出力版にあたる。

## 未検証

- `E00`（MSE Ridge）→ `E04`（MRRMSE MLP）の改善は「損失関数（MSE→MRRMSE）」と「モデル表現（線形→MLP）」を同時に変更しており、同一 MLP アーキテクチャでの MSE 損失対照との個別切り分けは未実施。
- 学習率・weight decay や `mrrmse_eps` への感度、他コンペ（高次元多出力回帰）での再現。

## 次の検証機会

- #095 Open Problems - Multimodal Single-Cell Integration や #097 Stanford Ribonanza RNA Folding などの高次元多出力回帰コンペで、同一 NN アーキテクチャ上で MSE 損失と行単位 RMSE/MCRMSE 損失を単独比較する。

## 証跡

| コンペ | run | 結果 |
|---|---|---|
| [#096 Single-Cell Perturbations](../competitions/096-open-problems-single-cell-perturbations/experiments.jsonl) | E00・E04・P6B・F-P4、`analysis/p7.json` | OOF MRRMSE 1.526703 → 1.167209（−0.359493、95% CI `[-0.4154, -0.3018]`）、Late Public 0.658 / Private 0.885（全 0 ダミー 0.666 / 0.902 改善） |
