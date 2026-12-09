# #087 BirdCLEF 2023

- URL: https://www.kaggle.com/competitions/birdclef-2023
- カテゴリ: F / 難度: 4 / 計算負荷: L
- 今回の比較実験テーマ: 録音場所・ドメインシフト・確率較正（padded cMAP5）
- 深さ: Standard
- 作業ブランチ: `feature/comp-087-birdclef-2023`（分岐元: `main`）

## コンペ概要

**ケニア（東アフリカ）の環境録音（10 分間）を 5 秒窓ごとに解析し、264 種の鳥類の鳴き声が含まれる確率を多ラベル予測する音響認識コンペ。**

- 分野: 音声・信号
- 主催: Cornell Lab of Ornithology / LifeCLEF
- 予測するもの: テスト環境録音（`test_soundscapes/*.ogg`、10 分間 = 120 窓）の各 5 秒窓における 264 種の出現確率。
- 入力: Xeno-canto 由来の短い録音（`train_audio/`、16,941 件、32 kHz モノラル OGG）とメタデータ（`train_metadata.csv`、`eBird_Taxonomy_v2021.csv`）。公式データにラベル付き環境録音は含まれない。

## 基本情報（P0・P1 EDA）

- 評価指標: **padded cMAP5**（`padding_factor = 5` の macro-averaged Class-wise Average Precision。大きいほど良い）。
- 提出形式: Code Competition（非公開・インターネット無効・CPU 2 時間以内の Kaggle Notebook から `submission.csv` を出力）。
- Late Submission 可否: 可（2026-12-09 に全 264 種一様確率 `1/264` のダミー CPU Notebook [kumite-087-dummy](https://www.kaggle.com/code/shion5/kumite-087-dummy) v1 を提出し、**Public `0.71704` / Private `0.60218`** で採点疎通を確認。ダミーは選定候補から除外）。
- データ概要（実測）:
  - `train_metadata.csv`: 16,941 行 × 12 列。`primary_label` は 264 種で `sample_submission.csv` の 264 列と完全一致。
  - 欠損は `latitude` / `longitude` 各 227 件のみ。`author` 欠損は 0 件。全 16,941 音声ファイルが存在し、SHA-256 重複は 0 件。
  - クラス不均衡が極端: 最小 1 件（7 種）、5 件未満 17 種、10 件未満 47 種、中央値 29.5 件、最大 500 件。
  - `secondary_labels` 非空行は 2,305 件（13.6%）、全件が 264 種のターゲット内に含まれる。
  - 録音者 `author` は 1,082 人（空白正規化後の連結成分は 1,078 グループ）。東アフリカ録音は 5,398 件（31.9%）。
  - 音声仕様: 32,000 Hz モノラル 100%。全 16,941 件の録音長中央値は 24.62 秒（5 秒超 94.82%、10 秒超 82.00%）。公開テスト音声 `soundscape_29201.ogg` は 600.0 秒（120 窓）。

## 検証設計と代理評価の制約（P2）

- 分割 `author-audio-group-5fold-v1`: 同一 `author`（空白正規化）および同一音声 SHA-256 を結んだ 1,078 連結グループに対する 5-fold `StratifiedGroupKFold(shuffle=True, random_state=42)`。
- 評価対象: 全 16,941 録音の先頭 5 秒窓に対する OOF 確率行列 `(16941, 264)` を生成し、公式 `padded_cmap(padding_factor=5)` を主指標、実陽性ありクラスのみの通常 macro AP を補助診断とする。
- **代理評価としての制約（P2-4）**: 公式データにラベル付き環境録音が存在しないため、本 CV は「短い録音（先頭 10 秒キャッシュ・検証は先頭 5 秒）から録音単位の `primary_label` を予測する代理課題」である。全録音の 82.0% が 10 秒超であり、先頭 5 秒窓に発声が含まれない弱ラベルノイズは `primary_label` にも存在するほか、連続環境録音・無音窓・窓単位多ラベルという本番ドメイン差は再現していない。
- 選定計画:
  - P4（[selection.toml](selection.toml)）: `E00`〜`E05`、許容差 `0.002` → 勝者 `E00`（`0.389962`）。
  - P6（[selection-p6.toml](selection-p6.toml)）: `E08`, `E07`, `E06`、許容差 `0.002` → 最終勝者 **`E07`**（`0.487513`）。※ 今後のコンペでは P4 勝者も P6 候補へ含めるか、未改善時に P4 勝者へ戻すフォールバック規則を計画に明示する。

## 進捗

CV run の公開には Quality Gate v3 が必須である。手順は [Quality Gate 仕様](../../docs/agent/experiment-quality-gates.md)。

- [x] P0. 参加・評価環境の確認（Rules 承諾、データ取得、ダミー提出で採点確認: Public `0.71704` / Private `0.60218`）
- [x] 学習前に `quality-gates.toml` の特性・不変条件・外部評価を実験設計に合わせて確定する
- [x] P1. 問題設定・EDA（予測仮説を3件以上。予想する結果も先に書く）
- [x] P2. 検証分割の設計（リーク経路の洗い出し、fold の確定、正常/異常対照テスト通過）
- [x] P3. Baseline の固定（`E00` OOF `0.389962`, 通常 AP `0.180976`）
- [x] P4. 自力の仮説検証（`E01`〜`E05` の 5 実験を実施・選定）
- [x] P5. 上位解法の調査（1 位・2 位・4 位解法および CEUR-WS 公式オーバービュー）
- [x] P6. 上位解法の着眼点の再現（`E08`, `E07`, `E06` の 3 実験をアブレーション）
- [x] P7. 最終評価・エラー分析（`F00` export、`semantic_reverified`、`analysis_p7.json` / `analysis_p7_v2.json` `analysis_reproduced`、Kaggle Late Submission 採点完了）
- [x] P8. 知見の保存（[report.md](report.md)、[K080](../../knowledge/K080-sed-temporal-attention-weak-audio.md)、[K032](../../knowledge/K032-class-weighting-and-per-class-recall.md)）

## 仮説と結果

| # | 仮説 | 根拠（EDA / 上位解法） | 予想する結果 | 出所 | 結果（OOF padded cMAP5 Δ vs E00） |
|---|---|---|---|---|---|
| E01 | `secondary_labels` にソフトターゲット（0.5）を付与 | 13.6% にターゲット内副ラベルあり | 改善（+0.005〜+0.02） | 自力 | `-0.00977`（通常 AP `-0.00907`、悪化） |
| E02 | Mixup（`alpha=0.4`, p=0.5）＋ SpecAugment | 複数種混在・背景ノイズ耐性 | 改善（+0.01〜+0.03） | 自力 | `-0.09130`（悪化。単独対照 `E02A`/`E02B` で SpecAugment 単独が主因と判明） |
| E02A | 診断対照: Mixup のみ（`alpha=0.4`, p=0.5） | `E02` の単独切り分け（[selection-diag-e02.toml](selection-diag-e02.toml)） | 単独効果の切り分け | 自力（診断） | **`+0.00862`**（通常 AP `+0.00946`、BCE も改善） |
| E02B | 診断対照: SpecAugment のみ（freq/time mask） | `E02` の単独切り分け（[selection-diag-e02.toml](selection-diag-e02.toml)） | 単独効果の切り分け | 自力（診断） | **`-0.07792`**（通常 AP `-0.07852`、悪化の主因） |
| E03 | クラス頻度逆数平方根サンプラー | 最小 1 件・10 件未満 47 種 | 希少種と全体が改善 | 自力 | `-0.00632`（通常 AP 希少種 `+0.00748`・頻出種 `-0.01053`、fold ステップ差 ±8） |
| E04 | 品質（`rating`）＋東アフリカ地域サンプル重み | 東アフリカ 31.9%・低品質 847 件 | 東アフリカと全体が改善 | 自力 | `-0.00320`（微減） |
| E05 | 外側学習 fold のみでの温度スケーリング較正 | padded cMAP5 の確率スケール確認 | 微増または中立 | 自力 | `-0.00000`（順位指標に対する不変性診断。候補先頭 `T=0.5` が選択され BCE は `0.01237→0.01896` と悪化） |
| E08 | 10 秒窓学習 → 5 秒窓推論 | 弱ラベル鳴き声の取りこぼし低減 | 改善 | 上位解法 | `+0.01235`（通常 AP `+0.01388`、改善） |
| E07 | SED 時間アテンションヘッド | 発声フレームへ重み集中 | 大幅改善 | 上位解法 | **`+0.09755`（通常 AP `+0.10626`、大幅改善・採用）** |
| E06 | `eca_nfnet_l0` バックボーン | 4 位解法等で採用 | 改善 | 上位解法 | `+0.01621`（通常 AP `+0.02242`、改善・fold 分散大） |

## 実験ログ（抜粋）

詳細は `experiments.jsonl`（`kumite.runs.RunStore` で追記）。なお、`E00` の Late Submission は未実施のため、`F00` の Late スコアは「`E07` が一様確率ダミーを上回ったこと」の確認であり、SED ヘッド単独の外部改善幅ではない。

| run | 変更点（1つだけ） | OOF padded cMAP5 | OOF 通常 AP | Late (Public / Private) | 判定 |
|---|---|---:|---:|---|---|
| E00 | Baseline (`tf_efficientnet_b0`, 5s log-mel, primary BCE) | 0.389962 | 0.180976 | 未提出 | P4 基準・勝者 |
| E01 | `secondary_labels` ソフトターゲット 0.5 | 0.380188 | 0.171907 | — | 悪化 |
| E02 | Mixup + SpecAugment（併用） | 0.298664 | 0.088490 | — | 悪化（負の交互作用あり） |
| E02A | 診断対照: Mixup のみ（[selection-diag-e02.toml](selection-diag-e02.toml)） | 0.398579 | 0.190437 | — | 単独では改善（`semantic_reverified`） |
| E02B | 診断対照: SpecAugment のみ（[selection-diag-e02.toml](selection-diag-e02.toml)） | 0.312046 | 0.102455 | — | 大幅悪化・`E02` 悪化の主因（`semantic_reverified`） |
| E03 | 希少クラス逆頻度平方根サンプラー（近似ステップ予算） | 0.383638 | 0.173651 | — | 悪化（希少種は改善） |
| E04 | 品質 + 東アフリカ地域ドメイン重み | 0.386759 | 0.177939 | — | 微減 |
| E05 | 外側学習 fold 温度スケーリング診断（順位不変） | 0.389962 | 0.180976 | — | 中立（BCE 悪化） |
| E08 | P6: 10 秒窓学習 → 5 秒窓推論 | 0.402311 | 0.194854 | — | 改善 |
| **E07** | **P6: SED 時間アテンションヘッド** | **0.487513** | **0.287235** | — | **最終採用** |
| E06 | P6: `eca_nfnet_l0` バックボーン | 0.406173 | 0.203393 | — | 改善 |
| F00 | `E07` 5-fold export + CPU Notebook ([kumite-087-submit](https://www.kaggle.com/code/shion5/kumite-087-submit)) | 0.487513（参照値） | — | Public `0.76823` / Private `0.66235` | `semantic_reverified`・採点済み |

## 再現手順

```powershell
$env:HF_HOME = 'competitions/087-birdclef-2023/outputs/hf_cache'
$env:HF_HUB_OFFLINE = '1'
uv run python competitions/087-birdclef-2023/src/experiment.py --prepare-cache
foreach ($r in 'E00','E01','E02','E03','E04','E05') {
    uv run python competitions/087-birdclef-2023/src/experiment.py --recipe $r
}
uv run python competitions/087-birdclef-2023/src/experiment.py --select --receipt outputs/selection-p4.json
foreach ($r in 'E08','E07','E06') {
    uv run python competitions/087-birdclef-2023/src/experiment.py --plan selection-p6.toml --recipe $r
}
uv run python competitions/087-birdclef-2023/src/experiment.py --plan selection-p6.toml --select --receipt outputs/selection-p6.json
uv run python competitions/087-birdclef-2023/src/experiment.py --plan selection-p6.toml --export F00 --receipt outputs/selection-p6.json --kernel-id shion5/kumite-087-submit --title kumite-087-submit --dataset-source shion5/kumite-087-model-f00
uv run python competitions/087-birdclef-2023/src/experiment.py --plan selection-p6.toml --verify-cv E07
uv run python competitions/087-birdclef-2023/src/experiment.py --plan selection-p6.toml --verify-export F00 --receipt outputs/selection-p6.json
uv run python competitions/087-birdclef-2023/src/analyze.py --write --output analysis_p7_v2.json
uv run python competitions/087-birdclef-2023/src/analyze.py --verify --output analysis_p7_v2.json
```
