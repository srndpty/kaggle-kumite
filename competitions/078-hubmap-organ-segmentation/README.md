# #078 HuBMAP + HPA - Hacking the Human Body

- URL: https://www.kaggle.com/competitions/hubmap-organ-segmentation
- カテゴリ: E / 難度: 4 / 計算負荷: L
- 今回の比較実験テーマ: 臓器組織切片・高解像度分割（物理スケール・染色シフト・臓器別較正）
- 深さ: **Standard**
- 作業ブランチ: `feature/comp-078-hubmap-organ-segmentation`（分岐元: `main`）

## コンペ概要

**5 臓器（腎臓・前立腺・大腸・脾臓・肺）の高解像度病理組織切片画像（`.tiff`）から、機能組織単位（FTU: Functional Tissue Unit）の二値マスクを予測するセマンティックセグメンテーションコンペ。**

- 分野: 画像（医療病理・セマンティックセグメンテーション）
- 主催: NIH HuBMAP / Human Protein Atlas (HPA)
- 背景: 人体の機能組織単位（FTU）を自動抽出することで、単一細胞レベルの空間アトラス構築を加速する。
- 予測するもの: 各テスト画像に対する FTU の二値マスク（1 始まり列優先 `order="F"` の RLE）
- 入力: 高解像度 RGB TIFF 画像（学習は主に 3000×3000）とメタデータ（`organ`, `data_source`, `pixel_size`, `tissue_thickness`, `img_height`, `img_width`, `age`, `sex`）

## 基本情報（P0・P1 で確認）

- 評価指標: **Mean Dice Coefficient**（画像ごとの二値 Dice 係数の単純平均。予測・正解ともに空の場合は 1.0）
- 提出形式: Code Competition（`id,rle`、`order="F"` 1 始まり RLE）
- Late Submission 可否: **不可（API 制約）** — P0 で `kaggle competitions submit` による直接提出を実行し `400 Client Error: Bad Request` を確認。Quality Gate v3 規約に従い `external_evaluation = "unavailable"`・`uses_holdout = true` とし、全 351 枚からドナー代理グループ単位で隔離したホールドアウト（76 枚・8 ドナー代理グループ）＋ローカル `test.csv`（`10078.tiff`）の提出 CSV 再生検証で代替評価した（隠しテスト検証済みとは明確に区別する）。
- データ概要（P1 EDA 実測）:
  - 学習: 351 枚（欠損 0、空マスク 0、サイズ不一致 0、ファイル SHA-256 重複 0）。全件 `data_source = HPA`、`pixel_size = 0.4` μm/px、`tissue_thickness = 4` μm。326/351 枚が 3000×3000。
  - テスト公開サンプル: 1 枚（`id = 10078`, `organ = spleen`, `data_source = Hubmap`, `2023×2023`, `pixel_size = 0.4945`, `tissue_thickness = 4`）。
  - 臓器別枚数と前景面積率（`fg_ratio`）: `kidney` 99 枚 (3.02%)、`prostate` 93 枚 (15.40%)、`largeintestine` 58 枚 (19.34%)、`spleen` 53 枚 (10.10%)、`lung` 48 枚 (2.08%、最小 0.073%)。
  - リーク経路（ドナー代理グループ構造）: 351 枚に対し `(organ, age, sex)` の組は **37 グループ**（各臓器 7〜8 グループ、最大 23 枚/グループ）。真のドナー ID ではないが同一ドナー由来の複数コア切片を代理するグループ鍵として、`donor-group-holdout20-cv5-v1`（CV 275 枚 / 29 グループ、隔離ホールドアウト 76 枚 / 8 グループ）を固定した。

## 進捗

- [x] P0. 参加・評価環境の確認（Rules 承諾、データ取得、提出可否確認）
- [x] 学習前に `quality-gates.toml` の特性・不変条件・外部評価を実験設計に合わせて確定
- [x] P1. 問題設定・EDA（予測仮説 4 件を事前記録）
- [x] P2. 検証分割の設計（ドナー代理グループ単位の隔離ホールドアウト＋5-fold 層化グループ CV、Quality Gate v3 テスト 8/8 PASS）
- [x] P3. Baseline の固定（`E00`: OOF Mean Dice 0.665171）
- [x] P4. 自力の仮説検証（`E01`〜`E05` 実施、P4 選定勝者 `E04`: 0.709505）
- [x] P5. 上位解法の調査（Nature Communications Biology 総括論文および 1st/2nd/上位の Kaggle writeup・公開コード）
- [x] P6. 上位解法の着眼点の再現（`P6A`〜`P6C` 3 段階アブレーション、最終勝者 `P6C`: 0.738703）
- [x] P7. 最終評価・エラー分析（`F00` export・`semantic_reverified`・隔離ホールドアウト 0.747087・[analysis_p7_v3.json](analysis_p7_v3.json) `analysis_reproduced`）
- [x] P8. 知見の保存（`report.md`、`K023`・`K063` 追記、`K079` 新規作成）

## 仮説と検証結果

| # | 仮説 | 根拠（EDA） | 出所 | 結果 |
|---|---|---|---|---|
| H1 | 512px → 768px 化で細い FTU 境界が保たれ OOF Dice が改善（K063 再検証） | 元画像は主に 3000×3000、特に `lung` は最小 0.073% | 自力 | **支持（条件交絡あり）**（`E00→E01`: +0.02555, 5/5 fold, cluster 95% CI `[+0.0116, +0.0411]`。ただし 768px 化に伴い `batch_size: 8→4`（step 数約 2 倍）が交絡し、`resnet34` では `spleen` が −0.0571 低下） |
| H2 | 色空間・染色拡張追加で未知ドナー代理グループへの汎化が改善 | 37 グループ間の染色差、テストに未知ソース（HuBMAP） | 自力 | **部分支持**（`E00→E02`: OOF +0.00512, cluster 95% CI `[-0.0038, +0.0156]`。HPA 内では不確実性が残る） |
| H3 | 外側学習 fold からの臓器別閾値較正で固定 0.5 を上回る | 前景面積率が臓器間で約 10 倍異なる | 自力 | **条件付き支持**（`E00→E03`: +0.00696, cluster 95% CI `[-0.0013, +0.0183]`、`P6B→P6C`: +0.00234, cluster 95% CI `[-0.0030, +0.0078]`。特に `lung` が +0.044〜+0.047 改善する一方、`prostate`/`spleen` で低下） |
| H4 | `convnext_small` への刷新および異種ブレンドで単体 CNN を上回る | 大域文脈と局所境界の両立が必要 | 自力 | **部分支持（条件交絡あり）**（`E00→E04`: +0.04433, 5/5 fold, cluster 95% CI `[+0.0263, +0.0644]`、`lr: 0.0004→0.0002` を同時変更。実力差の大きい `E00+E04` 等重みブレンド `E05` は −0.00150 で単体 `E04` 未満） |
| H5 | `convnext_small` 768px 化 + 4-way geometric TTA + 臓器別閾値の段階適用でさらに改善 | 上位解法（Nature Comms Bio 総括論文・1st/2nd writeup） | 上位解法 | **支持**（`E04→P6A`: +0.02128, cluster 95% CI `[+0.0083, +0.0330]`；同一 checkpoint `P6A` の 4-way geometric TTA 診断: +0.00605, cluster 95% CI `[+0.0020, +0.0105]`；`P6B→P6C`: +0.00234 → **0.738703**） |

## 実験ログ（抜粋）

詳細は `experiments.jsonl` および [analysis_p7_v3.json](analysis_p7_v3.json)（原寸 RLE Dice・cluster bootstrap・同一 checkpoint TTA 診断・既存 `F00` 実データ RLE パリティ・臓器別/面積帯別エラー分析を統合収録）を参照。旧 [analysis_p7.json](analysis_p7.json)・[analysis_p7_v2.json](analysis_p7_v2.json) は履歴証跡として保持している。全 9 run のホールドアウト値は `experiments.jsonl` の成果物ハッシュ照合および実ファイルからの再計算で正本一致を確認済み。

| run | 変更点（学習条件差を含む） | OOF 512px | OOF 原寸 RLE | Holdout 512px (参考) | Holdout 原寸 RLE (参考) | 判定 |
|---|---|---:|---:|---:|---:|---|
| `E00` | Baseline (`resnet34` 512px, bs=8, lr=4e-4, 閾値 0.5) | 0.665171 | 0.665036 | 0.685963 | 0.685854 | 基準 |
| `E01` | 512px → 768px (`batch_size: 8→4`) | 0.690725 | 0.690607 | 0.710805 | 0.710723 | 改善（+0.02555） |
| `E02` | 色空間・染色拡張追加 (`stain_aug=true`) | 0.670294 | 0.670143 | 0.695985 | 0.695877 | 点推定改善（+0.00512） |
| `E03` | `E00` + 外側学習データによる臓器別閾値較正 | 0.672130 | 0.671813 | 0.684626 | 0.684490 | 改善（+0.00696） |
| `E04` | エンコーダ変更 (`convnext_small` 512px, `lr: 4e-4→2e-4`) | 0.709505 | 0.709313 | 0.736860 | 0.736810 | **P4 勝者**（+0.04433） |
| `E05` | `E00 + E04` ロジット等重みブレンド | 0.708000 | 0.707814 | 0.722788 | 0.722664 | 棄却（単体 `E04` 未満） |
| `P6A` | `E04` に対し 512px → 768px (`batch_size: 8→4`) | 0.730786 | 0.730588 | 0.746094 | 0.746054 | 改善（+0.02128） |
| `P6B` | `P6A` 構成に 4-way geometric TTA 追加（独立再学習） | 0.736364 | 0.736123 | 0.746579 | 0.746460 | 改善（+0.00558） |
| `P6C` | `P6B` + 外側学習データによる臓器別閾値較正 | **0.738703** | **0.738361** | **0.747087** | **0.746570** | **最終勝者（export `F00`）** |

※ ホールドアウト評価は最終選定確定（`outputs/selection-p6.json`）および `F00` export 完了後にのみ `src/analyze.py` のガード通過で実行した事後分析であり、モデル選定には一切使用していない。
