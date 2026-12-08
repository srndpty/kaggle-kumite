# K076: 行単位 RMSE が右裾に歪む多出力回帰では MRRMSE 損失の直接最適化が有効

- 状態: 仮説
- 分類: モデル・損失関数

## 仮説

数千〜数万次元の多出力回帰で行単位 RMSE の平均（MRRMSE）を評価指標とし、行ごとの応答振幅が強く右裾に歪んでいる場合、二乗誤差（MSE）最小化では少数の極端振幅行が勾配を支配して通常行の予測を歪める。同一モデル構造のまま損失関数を行単位 RMSE の平均（MRRMSE 損失）へ切り替えることで、低〜中活性行の過大予測を抑え全体 MRRMSE を大きく改善できる。

## 観測

- #096 Open Problems – Single-Cell Perturbations（614 行 × 18,211 遺伝子、主分割 `celltype-anchor-v1` 514 非アンカー検証行、MRRMSE）:
  - ゼロ予測の行 RMSE は中央値 0.6605・95% 点 4.3626・最大 20.8164 と強く右裾に歪み、MSE では最大行が中央値行の約 900 倍の二乗誤差重みを持つ。
  - 同一の One-Hot 入力（`cell_type` + `sm_name`）に対し、MSE 最小化 Multi-Output Ridge（`E00`）は OOF MRRMSE **1.526703** で全 0 予測（1.006599）を大きく下回った。
  - `E04`（1 層 PyTorch MLP + 行単位 MRRMSE 損失 $\frac{1}{B}\sum_i\sqrt{\frac{1}{G}\sum_g (\hat{y}_{ig}-y_{ig})^2 + 10^{-8}}$）は OOF MRRMSE **1.167209**（`E00` から **−0.359493**、化合物クラスタ bootstrap 95% CI `[-0.4154, -0.3018]`）。全量再学習の Late Submission（`F-P4`）でも Public **0.658** / Private **0.885** と全 0 ダミー（0.666 / 0.902）を上回った。
  - **損失関数の単独因果検証（診断対照 `E04D`）**: `E04` と完全に同一の MLP アーキテクチャ・seed・学習率・epoch・Dropout・LayerNorm・AdamW で、**損失関数だけを MSE に変更した `E04D`** の OOF MRRMSE は **1.401888** であった。
    - モデル族・最適化の変更（`E00`→`E04D`）: **−0.124814**（化合物クラスタ 95% CI `[-0.1853, -0.0639]`、総改善の 34.7%）。
    - **純粋な損失関数変更（MSE `E04D` → MRRMSE `E04`）**: **−0.234679**（化合物クラスタ 95% CI `[-0.2590, -0.2098]`、総改善の **65.3%**、全 4 fold および全 4 活性四分位 Q1〜Q4 すべてで一貫改善）。
  - 活性強度四分位（Q1〜Q4）別では、`E04D`（MSE MLP）→ `E04`（MRRMSE MLP）で Q1 が 0.8552 → 0.6772、Q2 が 1.1483 → 0.8620、Q3 が 1.2925 → 1.0514、Q4 が 2.3087 → 2.0750 と全帯で改善した（`analysis/p7.json`）。MSE MLP は最大外れ行（`NK × IN1451`）のみ 8.26 と最小だが、他行全体を大きく悪化させていた。
  - 一方、`E04` の損失を `0.5 * MRRMSE + 0.5 * LogCosh` に変えた `P6B` は **1.195503**（+0.028294 悪化、95% CI `[+0.0209, +0.0355]`）であり、One-Hot 単独入力では純粋な MRRMSE 損失の方が優れていた（ただしターゲット統計量追加後の `P6AB` では −0.0033 の小幅改善と交互作用 −0.0316 を観測）。

## 適用条件

- 多出力回帰で行単位の L2 ノルム（MRRMSE 等）の平均が評価指標であり、サンプル間の振幅に 1 桁以上の右裾歪みがある場合。
- 関連する単一出力での MAE 対 L2 の知見（K031, K040）の、行単位多出力版にあたる。

## 未検証

- 複数 seed での再現性、`mrrmse_eps`・学習率・weight decay への感度。
- `E04D` の Late Submission 外部評価（主 CV 上の診断対照のみ実施）。
- 他コンペ（高次元多出力回帰）での再現。

## 次の検証機会

- #095 Open Problems - Multimodal Single-Cell Integration や #097 Stanford Ribonanza RNA Folding などの高次元多出力回帰コンペで、同一 NN アーキテクチャ上で MSE 損失と行単位 RMSE/MCRMSE 損失を単独比較する。

## 証跡

| コンペ | run | 結果 |
|---|---|---|
| [#096 Single-Cell Perturbations](../competitions/096-open-problems-single-cell-perturbations/experiments.jsonl) | E00・E04D・E04・P6B・F-P4、`analysis/p7.json` | 同一 MLP で MSE（`E04D` 1.401888）→ MRRMSE（`E04` 1.167209、純粋損失効果 −0.234679、95% CI `[-0.2590, -0.2098]`）。`F-P4` Late Public 0.658 / Private 0.885（全 0 ダミー 0.666 / 0.902 改善） |
