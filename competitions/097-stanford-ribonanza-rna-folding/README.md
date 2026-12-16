# #097 Stanford Ribonanza RNA Folding

- URL: https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding
- カテゴリ: G / 難度: 5 / 計算負荷: XL
- 今回の比較実験テーマ: RNA配列の位置別予測・構造特徴
- 深さ: Standard

## コンペ概要

**RNA の塩基配列（A/C/G/U）から、各塩基位置における 2 種類の化学マッピング反応性（`DMS_MaP`・`2A3_MaP`）を予測する位置別回帰コンペ。**

- 分野: バイオ・系列データ（位置別回帰・構造推論）
- 主催: Stanford University (Das Lab) / Eterna
- 背景（なぜこの予測が必要か）: RNA 分子の立体構造・機能は塩基対合などの二次・三次構造に強く依存する。化学プローブ（2A3・DMS）による大規模マッピング実験から配列→反応性の予測モデルを構築できれば、未計測の長鎖 RNA 構造解析を大幅に加速できる。
- 予測するもの: 各 RNA 配列の全塩基位置における 2 種類の反応性（`reactivity_DMS_MaP`, `reactivity_2A3_MaP`、評価時は `[0, 1]` にクリップ）
- 入力:
  - `train_data.csv`（2.36 GB、1,643,680 行、419 列）: 806,573 ユニーク配列 × 2 実験タイプ（重複計測含む）、配列長 115 / 155 / 170 / 177 / 206、`signal_to_noise`、`reads`、`SN_filter`、`dataset_name`（46 種）、`reactivity_0001..0206`、`reactivity_error_0001..0206`
  - `test_sequences.csv`（317 MB、1,343,823 配列）: `id_min`, `id_max`, `sequence_id`, `sequence`, `future`（総位置数 269,796,671）
  - 補助 `Ribonanza_bpp_files`: P4 までは配列のみからの決定的構造特徴で検証し、必要時（P5〜P6 以降）のみ取得・キャッシュ化
- 開催期間・参加チーム数: 2023-09 〜 2023-12 / 約 761 チーム

## 基本情報（P0 で確認済み）

- 公式評価指標: **Clipped MAE（Mean Absolute Error、低いほど良い）**
  - 公式仕様では予測値および正解値を `[0, 1]` にクリップしたうえで、テストの有効位置全体の絶対誤差平均を計算する。
  - **CV 代理指標との区別**: 本リポジトリの主 CV 指標は `train_data.csv` における `SN_filter == 1` かつ `isfinite(reactivity)` の全有効位置（243,009 配列）に対する Clipped MAE であり、公式テスト評価の代理指標として位置づける。
  - **P0 ダミー提出（全 0 予測）の実測**: 2026-12-16 に提出し `COMPLETE` を確認。**Public `0.33975` / Private `0.33290`**。
  - これは EDA で実測した `train` `SN_filter == 1` の全 0 予測 MAE（`2A3_MaP`: `0.3415`, `DMS_MaP`: `0.3376`, 平均 `0.33955`）に近く、高品質データを主 CV 評価対象とする方針と整合的である（参考: `SN_filter == 0` の全 0 MAE は `0.2220` / `0.1885`）。ただし全 0 MAE はクリップ済み真値の平均にすぎないため、公式評価対象の品質条件や評価マスクを確定するものではない。
- 提出形式: File 提出（`submission.csv` / `.zip`、`id,reactivity_DMS_MaP,reactivity_2A3_MaP`、269,796,671 行、`id` は `0..269,796,670` の厳密連番）
- Late Submission 可否: **可能**（2026-12-16 に P0 ダミー提出で `COMPLETE` を確認済み）

## P1 EDA 要点と検証分割の設計（P2）

### EDA 実測の要点
1. **配列構造とプライマー**:
   - `train` 全 1,643,680 行・`test` 全 1,343,823 行の 100% が `{A, C, G, U}` のみで構成され、全配列が共通の 5' プライマー（先頭 26 塩基 `GGGAACGACUCGAGUAGAGUCGAAAA`）および 3' プライマー（末尾 21 塩基 `AAAAGAAACAACAACAACAAC`）を持つ。
   - 長さ 177（学習の 95.4%）では、観測ラベル（非 NaN）は 0-based 位置 `[26, 125]` の中央 100 塩基に集中している。
2. **プローブ別の生化学的特性（`SN_filter == 1` クリップ平均）**:
   - `DMS_MaP`: `A=0.5797, C=0.4346, G=0.1649, U=0.1674`（A/C に強く反応し G/U は極めて低い）
   - `2A3_MaP`: `A=0.3831, C=0.2037, G=0.2731, U=0.4517`（全塩基に反応、特に U/A が高い）
3. **データ品質（`SN_filter`）と重複計測**:
   - `SN_filter == 1` は全体の 26.7%（438,239 行）。`SN_filter == 0` は中央値 `0.0000` の低リード・高ノイズ行が大半。
   - 重複排除前の全行で `sequence_id` と `sequence` は双方向 1 対 1（806,573 ユニーク配列）。うち 4,907 配列（9,814 `(sequence_id, experiment_type)` ペア）は複数データセット（PK90 等）で 2〜5 回重複計測されている。
   - 重複を `SN_filter` 優先 → 最高 `signal_to_noise` → 最高 `reads` → 最小行番号で代表行に正規化する（`SN_filter` 優先と `signal_to_noise` 優先で代表行が変わる件数は 0 件であることを実測確認済み）。正規化後に少なくとも 1 プローブが `SN_filter == 1` であるユニーク配列は **243,009 配列**（両方 `SN_filter == 1` が 167,988、片方のみが 75,021）。
4. **テストの分布シフト（長さ外挿・重複構造）**:
   - `future == 0`（335,823 配列、24.99%）: 長さは全件 `177`。うち `37,677` 配列が `train` と完全一致（train 側では `SN_filter == 0` が 56,020 行、`SN_filter == 1` が 19,334 行）。
   - `future == 1`（1,008,000 配列、**75.01%**）: 長さは **`207` (1,000,000) / `307` (2,000) / `457` (6,000)** であり、`train` 最大長 `206` からの**長さ外挿が必須**（`train` との完全一致は 0 件）。したがって、絶対位置埋め込みは使用せず、全モデルを長さ不変かつ**パディング不変**（`DilatedResBlock` の Conv 前マスク、`ConvBiGRUNet` の `pack_padded_sequence`、`RoPETransformerBlock` の `-inf` キーマスク）とする。
5. **近縁変異体ファミリーとクラスタ残存率の実測**:
   - `SN_filter == 1` の 243,009 配列において、非プライマー先頭 20-mer (`seq[26:46]`) は 170,787 種、中央 20-mer (`seq[60:80]`) は 181,361 種にとどまり、最大 1,000 配列規模の近縁変異体ファミリーが存在する。
   - `seq[26:46]` または `seq[60:80]` を共有する配列を Union-Find で連結成分にまとめると **402,543 クラスタ**となる。最大クラスタ（48,235 配列 = 6.0%）は `DasLabBigLib_OneMil_RNAmake_designs` 系（同一設計基盤の helix 挿入/削除派生群）であり、同一設計ファミリーが適切に 1 クラスタへ閉じ込められている。
   - 4-fold 分割後の fold 間近縁残存率を追加 20-mer で検査したところ、`SN_filter == 1` 配列のうち別 fold と `seq[43:63]` を共有する割合は **2.65%**（6,428 / 243,009）、`seq[80:100]` を共有する割合は **3.66%**（8,903 / 243,009）だった。
6. **計算予算・GPU VRAM 実測（RTX 4090 24 GB）**:
   - 最大メモリモデル `E04`（RoPE Transformer `d=128, L=4, H=4` + 2D Pair Bias、`bf16`）の smoke test 実測ピーク VRAM は、学習 (`bs=256, L=206`) で **1.78 GB**、最長鎖推論 (`bs=64, L=457`) で **0.54 GB**。
   - P3 初回学習で 1 fold・1 epoch の実測時間を確認し、P3 の `E00` 提出は P4 計画（`selection.toml`）の `E00` と重複学習を避けるか、`E00-p3` として独立公開するかを確定する。

### 検証分割とリーク遮断契約（P2）
- **主選定 CV 分割（`cluster20_gkf4_v1`、`selection.toml` に固定）**:
  - `sequence_id` 昇順の 806,573 ユニーク配列に対し、`seq[26:46]` または `seq[60:80]` の 20-mer 連結成分（402,543 クラスタ）単位で 4-fold 均等割当（`SN_filter == 1` 配列数が各 fold で均等になるようサイズ降順 greedy 割当）する。
  - **OOF 評価対象**: `SN_filter == 1` かつ `isfinite(reactivity)` の全有効位置（243,009 配列）に対する Clipped MAE（`[0, 1]` クリップ）。
- **長さ方向 OOD 補助診断（選定規則には使わない、`outputs/diagnostics/` に記録）**:
  - **Length-OOD A（必須：E00 と最終候補、計算予算が許せば E02/E03/E04 でも実施）**: 学習長 `<=177`（検証クラスタ共有の 2 配列を除外、`SN=1` 240,545 配列 / 全 804,072 配列）→ 検証長 `206`（`SN=1` 2,463 配列、**2 クラスタのみ**）。学習テンソルを `177` でスライスし、未知長 `206` への外挿 MAE と 2 クラスタ別 MAE を測定する。なお、検証対象が 2 クラスタに集中しているため独立な標本とはみなせず、配列長と設計ファミリーへの適応性は完全には切り分けられない。
  - **Length-OOD B（相補補助：E00・E02・E03・E04 で実施予定）**: 学習長 `<=170`（検証クラスタ共有の 12,686 配列を除外、`SN=1` 6,959 配列 / 全 7,216 配列）→ 検証長 `177`（`SN=1` 221,267 配列、151,777 クラスタ）。学習データ量が少ない制約はあるがクラスタ多様性が高く、Length-OOD A と相補的に機能する。
  - **外挿評価の限界**: train 最大長が 206 であるため、test `future=1` の長さ `207 / 307 / 457`（特に最大長 457）に対する予測精度の外挿はローカル CV では未検証である。
- **その他の補助診断（選定規則には使わない）**:
  - プローブ別 MAE（`DMS_MaP` / `2A3_MaP`）、配列長別 MAE（115 / 155 / 170 / 177 / 206）、クラスタ単位ペア bootstrap 95% 信頼区間。
- **リーク遮断・Quality Gate v3 契約**:
  1. `sequence_group_disjoint`: 同一クラスタ・同一 `sequence_id` の train/val 跨ぎを禁止し、`active_split` で全行網羅・排他性を検査。
  2. `target_weighting_train_only`: 各 fold で `outer_train_indices` の active split 一致、`inner_train` / `inner_val` の完全分割性・クラスタ非重複、`active_fit` の完全一致、`sample_weights` ハッシュの再計算一致、`best_epoch` 範囲を `verify_target_weighting_train_only` で実質検査し、全インデックスを `fold_train_evidence.npz` として永続化して Export 時にも独立再実行する。
  3. `pre_postprocess`: CV では全 OOF 生予測および固定プローブ生予測、Export では全テストチャンク（269,796,671 位置すべて）を `clip=False` で推論し、クリップ前に有限性・形状検査およびストリーミング SHA-256・集約統計を `CheckRecorder` に封印する。
  4. `submission_id_alignment` & `export_reload`: 全 `(future, seq_len)` バケット（`177 / 207 / 307 / 457`）を網羅する固定プローブ配列で保存モデル再ロードパリティ（`export_reload`）を検証し、さらに提出 ZIP は全 269,796,671 行・全 3 列を Polars チャンクで全行検証する。
  5. `SourceSpec` 依存追跡: コンペ固有ソースに加え、共通基盤 `src/kumite/*.py` を `SourceSpec.files` と `import_roots=("src", "<comp>/src")` で追跡する。

## 進捗

CV run の公開には Quality Gate v3 が必須である。手順は [Quality Gate 仕様](../../docs/agent/experiment-quality-gates.md)。

- [x] P0. 参加・評価環境の確認（Rules 承諾、主要データ取得・展開、P0 ダミー提出で Public `0.33975` / Private `0.33290` を確認）
- [x] 学習前に `quality-gates.toml` の特性・不変条件・外部評価を実験設計に合わせて確定する
- [x] P1. 問題設定・EDA（予測仮説を 4 件記録、プライマー・塩基別反応性・`future=1` 長さ外挿・近縁クラスタ残存率・Length-OOD 成立性・GPU VRAM を実測）
- [x] P2. 検証分割の設計（20-mer 連結成分 4-fold GroupKFold + Length-OOD 補助診断、パディング不変モデル、全行提出検証、実質的 Quality Gate v3 パイプラインと正常/異常対照テスト実装）
- [x] P3. Baseline の固定（`seq_v2` 構築、`E00` OOF `0.179128`、Length-OOD A `0.179555` / B `0.224808`、初回 Late Public `0.18733` / Private `0.18354`）
- [x] P4. 自力の仮説検証（上位解法を読む前に 4 実験 `E01`〜`E04`、P4 勝者 `E04` OOF `0.175561`、Length-OOD A `0.192718` で RoPE 系レシピの長さ外挿劣化を観測）
- [x] P5. 上位解法の調査（1 位 `vigg`・2 位 `Hoyeol Sohn`・3 位の本人 writeup / 公開コードを調査・出典記録）
- [x] P6. 上位解法の着眼点の再現（`S01`: ALiBi + 2 層 3×3 2D ConvNet 対合バイアス `0.172921`、`S02`: + Squeezeformer DW-Conv `0.162821`、P4→P6 最終採用規則 `final_selection.json` で `S02` 採用）
- [x] P7. 最終評価・エラー分析（`S02` Length-OOD A `0.169108` / B `0.224692`、`EXP-FINAL` `semantic_reverified`・Late Public `0.16967` / Private `0.16478`、`error_analysis_v2.json` `analysis_reproduced` + Length-OOD JSON 照合）
- [x] P8. 知見の保存（`report.md`、`knowledge/K045`・`K046` 関連証跡追記、`K086` 新規作成）

## 仮説

| # | 仮説 | 予想する結果 | 根拠（EDA） | 出所 | 結果 |
|---|---|---|---|---|---|
| H1 (`E01`) | `SN_filter == 1` 限定（12 epoch）の Baseline (`E00`) に対し、`SN_filter == 0` を含む全配列を `signal_to_noise` 連続重み付き L1 損失で学習するレシピ（8 epoch、計算予算の異なるレシピ比較）は OOF MAE を改善する（K045 検証） | OOF MAE が E00 から `-0.0020` 〜 `-0.0080` 改善（4/4 fold 改善）。ただし `SN=0` は中央値 0 のため重み過多や step 予算差で悪化するリスクあり | `SN_filter == 1` は全体の 26.7% のみで中品質の `SN=0` 行が大量に残る。#094 (K045) では除外より重み付けが CV で優位だった | 自力 | **方向的中・小幅（`tolerance` 内）**: OOF `0.178871`（`−0.000258`, 95% CI `[-0.000415, -0.000113]`, 4/4 fold 改善） |
| H2 (`E02`) | 局所受容野の 1D Residual Dilated CNN (`E00`) から、配列全体の長距離対合を伝播できる 1D Conv + BiGRU（`pack_padded_sequence` によるパディング不変、同 lr/epoch/データ条件）に変更すると OOF MAE が大きく改善する | OOF MAE が E00 から `-0.0150` 以上改善（4/4 fold 改善） | RNA の化学反応性は数十〜百塩基離れた対合相手との二次構造に依存する。絶対位置埋め込み不使用・パディング不変で長さ 207〜457 外挿にも対応 | 自力 | **反証**: OOF `0.184502`（`+0.005374`, 95% CI `[+0.004840, +0.006132]`, 4/4 fold 悪化） |
| H3 (`E03`) | BiGRU (`E02`, `lr=1.5e-3`) を長さ不変な RoPE (Rotary Position Embedding) 付き Transformer Encoder (`lr=1.0e-3`) へ置き換えるレシピは、遠距離塩基対の直接的な注意計算により OOF MAE をさらに改善する | OOF MAE が E02 から `-0.0050` 〜 `-0.0150` 改善（4/4 fold 改善） | 任意の 2 位置 `(i, j)` の塩基対合は逐次 RNN より Self-Attention で直接捉えやすく、RoPE は長さ 457 への外挿性を持つ | 自力 | **支持**: OOF `0.176498`（`E02` 比 `−0.008004`, `E00` 比 `−0.002630`, 4/4 fold 改善）。ただし Length-OOD B (`0.234375`) では CNN より劣化 |
| H4 (`E04`) | `E03` の RoPE Transformer に対し、配列から決定的に計算する Watson-Crick / Wobble 塩基対合可能行列と 3-mer 反平行ステム連続性の 2D Attention Bias（距離減衰なし、同一モデル規模・lr・epoch）を加算すると OOF MAE がさらに改善する（K046 検証） | OOF MAE が E03 から `-0.0020` 〜 `-0.0080` 改善（4/4 fold 改善） | DMS は不対合の A/C に強く反応し（A=0.580, C=0.435 vs G=0.165, U=0.167）、2A3 も柔軟領域で高い。相補鎖探索の事前知識を 2D バイアスで補助できる | 自力 | **支持（P4 勝者）**: OOF `0.175561`（`E03` 比 `−0.000936`, 95% CI `[-0.001163, -0.000681]`, 3/4 fold 改善）。ただし Length-OOD A (`0.192718`) で RoPE の長さ外挿劣化を確認 |
| H5 (`S01`) | RoPE を ALiBi 位置バイアスへ置換し、2D 対合行列を 2 層 3×3 2D ConvNet（パディング不変）で空間処理して Attention Bias へ加算すると主 CV と長さ外挿がともに改善する | 主 CV が `E04` (`0.175561`) を `tolerance=0.0005` 以上改善し、Length-OOD B の劣化も回復する | 1 位 (`vigg`)・2 位 (`Hoyeol Sohn`) の本人 writeup / 公開コード（ALiBi + Conv2DNet 対合バイアス） | 上位解法 | **支持**: OOF `0.172921`（`E04` 比 `−0.002640`, 95% CI `[-0.002886, -0.002386]`, 4/4 fold 改善）、Length-OOD B `0.233614 -> 0.226602` 回復 |
| H6 (`S02`) | `S01` の各 Transformer ブロックに Squeezeformer 風 Depthwise 1D Conv モジュール (`k=7`, GLU, パディング不変) を内蔵すると局所モチーフと長距離対合の統合でさらに改善する | 主 CV が `S01` (`0.172921`) をさらに改善し、Length-OOD A/B ともに改善する | 2 位 (`Hoyeol Sohn`)・3 位の本人 writeup / 公開コード（Squeezeformer ブロック） | 上位解法 | **強く支持（最終勝者）**: OOF `0.162821`（`S01` 比 `−0.010100`, `E00` 比 `−0.016307`, 4/4 fold 改善）、Length-OOD A `0.169108` / B `0.224692`、Late Public `0.16967` / Private `0.16478` |

## 実験ログ

詳細は `experiments.jsonl`（`kumite.runs.RunStore` で追記。記録は書き換えず、やり直しは別の run_id）。主要な結果のみ抜粋する。

| run | 変更点（1つだけ） | OOF | Length-OOD A / B | Late (Public / Private) | 判定 |
|---|---|---:|---:|---:|---|
| P0 | 全 0 ダミー提出（疎通確認） | — | — | `0.33975` / `0.33290` | 採点疎通確認 |
| E00 | Baseline（1D Residual Dilated CNN, `SN_filter == 1` のみ, 12ep） | `0.179128` | `0.179555` / `0.224808` | `0.18733` / `0.18354` | 基準 |
| E01 | 全配列 SNR 連続重み付き L1 レシピ (8ep) | `0.178871` | — | — | 小幅改善（`tolerance` 内） |
| E02 | 1D Conv + 3-layer BiGRU (`pack_padded_sequence`) | `0.184502` | — / `0.224917` | — | 悪化（反証） |
| E03 | RoPE Transformer Encoder (`lr=1e-3`) | `0.176498` | — / `0.234375` | — | 改善（長さ OOD は劣化） |
| E04 | + 2D 対合可能行列 1x1 Attention Bias (K046) | `0.175561` | `0.192718` / `0.233614` | — | P4 勝者（長さ OOD 劣化確認） |
| S01 | ALiBi + 2 層 3×3 2D ConvNet 対合バイアス（P5 再現 1） | `0.172921` | — / `0.226602` | — | 改善（長さ OOD 回復） |
| **S02** | **+ Squeezeformer Depthwise 1D Conv (`k=7`, P5 再現 2)** | **`0.162821`** | **`0.169108` / `0.224692`** | **`0.16967` / `0.16478`** | **最終勝者 (`EXP-FINAL`)** |
