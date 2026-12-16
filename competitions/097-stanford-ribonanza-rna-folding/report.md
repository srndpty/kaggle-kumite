# #097 Stanford Ribonanza RNA Folding 振り返り

## 結果

- **最終モデル**: `S02`（パディング不変 1D Conv Stem + 4 層 Transformer Encoder [ALiBi 位置バイアス + 2 層 3×3 2D ConvNet 対合バイアス + Squeezeformer 風 Depthwise 1D Conv `k=7`]、`d_model=128, n_heads=4, lr=1e-3, 12 epochs`、4-fold 平均）
- **選定・Export・監査の対応**:
  - 事前計画と最終採用規則: `selection.toml`（P4 勝者 `E04`: `0.175561`）および `selection-p6.toml`（P6 勝者 `S02`: `0.162821`）の両選定記録を `src/final_selection.py` で独立再検証し、改善幅 `0.012740 >= 0.0005`（`required_improvement`）を満たしたため `final_selection.json` で `S02` を最終採用。
  - 正式 Export: `EXP-FINAL`（`outputs/exports/outputs/runs/EXP-FINAL/submission.csv.zip`、`probe_max_abs_diff = 0.0`、全 269,796,671 位置のクリップ前生予測検査・全行 Polars 検証通過、`final_selection.json` 結合の独立再監査 **`semantic_reverified`**）
  - 定量集計証跡: `analysis/error_analysis_v2.json`（主 CV 集計・ペア bootstrap・細目エラー分析は保存 `oof_eval.npy` からの完全再計算 **`analysis_reproduced`**。Length-OOD 診断 9 ファイルは保存予測配列を持たないため、診断 JSON の data/cache/split index ハッシュ整合・ファイル SHA-256 照合 **`diagnostic_json_verified`** として保証水準を明示分離。旧 `error_analysis_v1.json` は履歴不変で保持）
- **スコア推移（CV と外部評価の整合性）**:

| 段階 / run | モデル概要 | 主 CV OOF | Length-OOD A (`<=177->206`) | Length-OOD B (`<=170->177`) | Late Public | Late Private |
|---|---|---:|---:|---:|---:|---:|
| P0 | 全 0 ダミー提出 | — | — | — | `0.33975` | `0.33290` |
| `E00` | Baseline: Dilated CNN (`SN=1`, 12ep) | `0.179128` | `0.179555` | `0.224808` | `0.18733` | `0.18354` |
| `E01` | 全配列 SNR 連続重み付き L1 (8ep) | `0.178871` | — | — | — | — |
| `E02` | Conv + 3-layer BiGRU | `0.184502` | — | `0.224917` | — | — |
| `E03` | RoPE Transformer (`lr=1e-3`) | `0.176498` | — | `0.234375` | — | — |
| `E04` | + 配列由来 2D 対合バイアス (1x1) | `0.175561` | `0.192718` | `0.233614` | — | — |
| `S01` | ALiBi + 2 層 3×3 2D ConvNet 対合バイアス | `0.172921` | — | `0.226602` | — | — |
| **`S02`** | **+ Squeezeformer DW-Conv (`k=7`)** | **`0.162821`** | **`0.169108`** | **`0.224692`** | **`0.16967`** | **`0.16478`** |

- **外部採点（Kaggle Late Submission）の証跡**:

| 提出 | Kaggle Submission ID (`ref`) | 提出日時 (UTC) | 状態 | Public / Private | 提出 ZIP SHA-256 |
|---|---|---|---|---|---|
| P0 ダミー | `59968829` | `2026-12-16 14:00:06` | `COMPLETE` | `0.33975` / `0.33290` | （公式 `sample_submission.csv.zip` 複写） |
| `E00` P3 Baseline | `59972560` | `2026-12-16 15:36:18` | `COMPLETE` | `0.18733` / `0.18354` | `e0eb592ff338a56b0f9e2f33dcc5dcb1fcde0aa3e1a16b47be3fadd536953019` |
| `EXP-FINAL` (`S02`) | `59979594` | `2026-12-16 19:16:38` | `COMPLETE` | `0.16967` / `0.16478` | `146e171e54dd0308e5121cfcc76a51cb9496d7f8ca88d9eddbd9370eed6a84e9` |

- **CV と Late の整合性**:
  - `E00 -> S02` の改善幅は、主 CV **`−0.016307`**（クラスタ単位ペア bootstrap 95% CI `[−0.016936, −0.015776]`）、Late Public **`−0.01766`**、Late Private **`−0.01876`** と方向・大きさともに整合した。
  - なお、Late Private（`0.16478`）はテスト全体の集約値であり、全テスト配列の約 0.45%（6,000 配列）を占める最大長 `457` 単独の予測誤差は外部採点からもローカル CV からも未観測である。

## 自力の仮説（P4）で効いたこと・効かなかったこと

- **効いた**:
  - **Self-Attention（`E03`）**: `E00` (`0.179128`) → `E03` (`0.176498`, `−0.002630`)。4/4 fold で改善。
  - **配列由来 2D 対合バイアス（`E04`, K046 関連検証）**: 外部 BPP なしで GC / AU+GU / 3-mer 反平行ステム連続性の 3 チャネルを 1x1 射影で Attention Bias に加算し、`E03 -> E04` で `−0.000936`（95% CI `[−0.001163, −0.000681]`）改善。
  - **SNR 連続重み付き全配列学習（`E01`, K045 関連検証）**: `E00 -> E01` で `−0.000258`（95% CI `[−0.000415, −0.000113]`、4/4 fold 改善）と方向は一致したが、事前基準 `tolerance=0.0005` 内の小幅改善にとどまった（対象データ量・epoch 予算差を含むレシピ比較）。
- **効かなかった（反証）**:
  - **小容量 BiGRU（`E02`）**: `E00` から `+0.005374` 悪化（4/4 fold 悪化）。`d_model=128`（片方向 `hidden=64`）・12 epoch 予算では 6 層 Dilated CNN に及ばなかった。
- **Length-OOD 補助診断での観測**:
  - 主 CV で最良だった RoPE 系レシピ（`E04`: `0.175561`）では、**Length-OOD A (`<=177 -> 206`) で `0.192718`** と Dilated CNN（`E00`: `0.179555`）より **`+0.013163` の劣化**（2 クラスタ両方で劣化）が観測され、Length-OOD B（`<=170 -> 177`）でも `E03` `0.234375` / `E04` `0.233614` vs `E00` `0.224808` となった。ただし `E00` とはアーキテクチャ全体、`S01` とは 2D ConvNet も同時に異なるため、RoPE 単独の因果効果は未切り分けである。

## 上位解法（P5）から学び、再現したこと（P6）

- **調査した上位解法（調査日: `2026-12-16`、出典優先順）**:
  1. **2 位（`Hoyeol Sohn / hoyso48`、本人公開コード・writeup）**: GitHub リポジトリ [`hoyso48/Stanford---Ribonanza-RNA-Folding-2nd-place-solution`](https://github.com/hoyso48/Stanford---Ribonanza-RNA-Folding-2nd-place-solution) および Kaggle Discussion `2nd place solution - Squeezeformer + BPP Conv2D Attention`（`https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding/discussion`）。**Squeezeformer** + **ALiBi 位置バイアス** + **浅い Conv2DNet による BPP Attention Bias** + GRU head + SNR 重み付き損失。
  2. **1 位（`vigg`、本人 writeup 要約経由・Kaggle Discussion）**: `[1st place solution] Transformer model with Dynamic positional encoding + CNN for BPPM features`（`https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding/discussion`）。Dynamic Positional Encoding + **2D CNN による BPPM 空間特徴の Transformer 注入**。
  3. **3 位（`ар ен ка`、本人 writeup 要約経由・Kaggle Discussion）**: `[3rd Place Solution] AlphaFold Style Twin Tower Architecture + Squeezeformer`（`https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding/discussion`）。AlphaFold 風 Twin Tower + **Squeezeformer**。
- **P6 再現結果（`error_analysis_v2.json` 由来）**:
  1. **`S01`（ALiBi + 2 層 3×3 2D ConvNet 対合バイアス）**: `E04 -> S01` で主 CV **`−0.002640`**（`0.172921`, 95% CI `[−0.002886, −0.002386]`, 4/4 fold 改善）、Length-OOD B も `0.233614 -> 0.226602` へ改善。
  2. **`S02`（+ Squeezeformer 風 Depthwise 1D Conv `k=7`, GLU）**: `S01 -> S02` で主 CV **`−0.010100`**（`0.162821`, 95% CI `[−0.010515, −0.009749]`, 4/4 fold 改善）と本コンペ最大の単一改善を記録。Length-OOD A は **`0.169108`**（`E04` 比 `−0.023610`、`E00` 比 `−0.010447`、c62 `0.1716` / c873 `0.1637` とも改善）、Length-OOD B も **`0.224692`** で全モデル中最良となった。

## エラー分析（`error_analysis_v2.json`, `analysis_reproduced`）

- **プローブ・塩基別の観測事実（`E00 -> S02`）**:
  - `DMS_MaP`: `0.15619 -> 0.13947`（`−0.01672`）。塩基別では `A`（`0.2330 -> 0.2029`, `−0.0301`）・`C`（`0.2202 -> 0.1896`, `−0.0306`）で特に大きな改善を観測し、`G`（`0.0987 -> 0.0968`）・`U`（`0.0752 -> 0.0700`）の改善は小幅だった（未検証仮説: DMS 反応性の高い A/C の対合状態識別が改善に寄与した可能性）。
  - `2A3_MaP`: `0.20390 -> 0.18805`（`−0.01586`）。全 4 塩基で `−0.011 〜 −0.022` 一貫改善したが、依然として DMS より誤差が大きい（特に `U`: `0.2126`, `A`: `0.1982`）。
- **配列長別の観測事実（`E00 -> S02`）**:
  - 全 5 配列長で改善し、特に最長学習配列 `206` で `E04` `0.18095` → `S01` `0.16992` → **`S02` `0.14662`**（`−0.03433` vs `E04`）を観測した。
- **SNR 帯別の観測事実（`E00 -> S02`）**:
  - 高 SNR 帯（`snr >= 10`: `0.1576 -> 0.1320`, `−0.0257`、`5..10`: `0.1527 -> 0.1315`, `−0.0212`）ほど改善幅が大きく、低 SNR 帯（`1..2`: `0.1961 -> 0.1821`, `−0.0140`）は依然として誤差が大きい（未検証仮説: 低 SNR 帯は測定誤差由来の既約ノイズが支配的な可能性）。

## 試さなかった着眼点と未検証の点

- **外部 BPP ファイル（`Ribonanza_bpp_files` / EternaFold / CONTRAfold）の導入**: Standard スコープでは配列のみからの決定的 2D 対合行列でアブレーションを完結させた。
- **ALiBi 単体と 2D ConvNet 単体の 2×2 完全切り分け**: `S01` では RoPE→ALiBi と 1x1→3×3 2D ConvNet を同時に変更しているため、両者の個別寄与は未切り分けである。
- **SNR 重み付けと `S02` の組み合わせ・モデル大型化・複数アーキテクチャアンサンブル**: `S02` は `d_model=128, 4 layers, 12 epochs, SN=1 only` の単一アーキテクチャ 4-fold 平均。
- **検証上の限界**: Length-OOD A は 2 クラスタのみ（独立性制約あり）。train 最大長が 206 のため長さ 457 単独の精度外挿は未観測。20-mer 連結成分分割後の fold 間追加 20-mer 共有率は `[43:63]` 2.65%・`[80:100]` 3.66%。Length-OOD 診断 9 件は保存予測配列を持たないため `error_analysis_v2.json` では診断 JSON の整合・ハッシュ照合（`diagnostic_json_verified`）にとどまる。

## 次のコンペに持ち越すこと

- **パディング不変性の設計と学習後テスト**: 学習（固定長パディング）と推論（可変長バッチ）でテンソル長が異なる系列モデルでは、LayerNorm の `beta` や Conv の `bias`・逆方向 RNN 経由のパディング汚染を防ぐマスク設計と、**非ゼロ bias・学習後状態でのパディング不変テスト**が必須。
- **長さ外挿の補助診断**: テストに学習より長い系列が含まれる場合、主 CV だけでなく Length-OOD 補助診断を併設することで、主 CV だけでは見えない外挿劣化を早期発見できる。
- **追加・更新した知見カード**: [K045](../../knowledge/K045-measurement-error-weighting.md)（関連証跡追記、`仮説` 維持）、[K046](../../knowledge/K046-base-pair-probability-features.md)（関連証跡追記、`仮説` 維持）、[K086](../../knowledge/K086-alibi-conv2d-squeezeformer-length-extrapolation.md)（新規作成、`仮説`）。
