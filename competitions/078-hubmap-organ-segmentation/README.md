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
- Late Submission 可否: **不可（API 制約）** — P0 で `kaggle competitions submit` による直接提出を実行し `400 Client Error: Bad Request` を確認。Quality Gate v3 規約に従い `external_evaluation = "unavailable"`・`uses_holdout = true` とし、全 351 枚からドナーグループ単位で隔離したホールドアウト（約 20%）＋ローカル `test.csv`（`10078.tiff`）の提出 CSV 再生検証で代替評価する（隠しテスト検証済みとは明確に区別する）。
- データ概要（P1 EDA 実測）:
  - 学習: 351 枚（欠損 0、空マスク 0、サイズ不一致 0、ファイル SHA-256 重複 0）。全件 `data_source = HPA`、`pixel_size = 0.4` μm/px、`tissue_thickness = 4` μm。326/351 枚が 3000×3000（残り 25 枚は 2416〜2942 の正方形）。
  - テスト公開サンプル: 1 枚（`id = 10078`, `organ = spleen`, `data_source = Hubmap`, `2023×2023`, `pixel_size = 0.4945`, `tissue_thickness = 4`）。
  - 臓器別枚数と前景面積率（`fg_ratio`）:
    - `kidney`: 99 枚（平均 3.02%, 中央値 2.83%, 最小 0.31%）
    - `prostate`: 93 枚（平均 15.40%, 中央値 13.81%, 最大 42.93%）
    - `largeintestine`: 58 枚（平均 19.34%, 中央値 19.55%, 最大 34.83%）
    - `spleen`: 53 枚（平均 10.10%, 中央値 8.58%）
    - `lung`: 48 枚（平均 2.08%, 中央値 1.33%, 最小 0.073%）
  - リーク経路（ドナーグループ構造）: 351 枚に対し `(organ, age, sex)` の組は **37 グループ**（各臓器 7〜8 グループ、最大 23 枚/グループ）のみ。同一ドナー由来の複数コア切片とみられ、ランダム/単純層化分割は学習・検証間リークを起こすため、`(organ, age, sex)` をグループ鍵とした層化グループ分割を隔離ホールドアウトおよび 5-fold CV の両方に適用する。

## 進捗

CV run の公開には Quality Gate v3 が必須である。手順は [Quality Gate 仕様](../../docs/agent/experiment-quality-gates.md)。

- [x] P0. 参加・評価環境の確認（Rules 承諾、データ取得、提出可否確認）
- [x] 学習前に `quality-gates.toml` の特性・不変条件・外部評価を実験設計に合わせて確定する
- [x] P1. 問題設定・EDA（予測仮説を3件以上。予想する結果も先に書く）
- [ ] P2. 検証分割の設計（リーク経路の洗い出し、fold の確定）
- [ ] P3. Baseline の固定（seed・fold・指標・前処理）
- [ ] P4. 自力の仮説検証（上位解法を読む前に 3〜6 実験）
- [ ] P5. 上位解法の調査（アプローチの異なる上位解法を 2〜3 件。出典の種類を記録）
- [ ] P6. 上位解法の着眼点の再現（1〜3 件をアブレーション）
- [ ] P7. 最終評価・エラー分析（隔離ホールドアウト評価・ローカル再生・エラー分析）
- [ ] P8. 知見の保存（`report.md`、`knowledge/` のカード）

## 仮説（P1 時点で事前記録）

| # | 仮説 | 根拠（EDA） | 出所 | 予想する結果・失敗条件 | 結果 |
|---|---|---|---|---|---|
| H1 | 入力解像度を 512×512 から 768×768 へ上げると、`lung`（平均面積 2.08%）や `kidney`（3.02%）の細い FTU 境界が保持され、元解像度評価の OOF Dice が改善する（K063 の条件再検証） | 元画像は主に 3000×3000 で、512 縮小は 1/5.9 倍。特に `lung` は最小 0.073% と極めて小さい | 自力 | 全体 OOF Dice +0.01 以上、特に `lung`/`kidney` が改善。同一エポック数で受容野不足や過学習が起きると低下し得る | 未検証 |
| H2 | 色空間・染色拡張（HSV/ColorJitter・明度/コントラスト変動）を追加すると、未知ドナー（グループ CV）の染色差に対する汎化が上がり OOF Dice が改善する | 37 ドナーグループ間で染色濃度差が存在し、テストには未知ソース（HuBMAP）も含まれる | 自力 | OOF Dice が改善し、fold 間分散が縮小。過度な色破壊は組織境界のコントラストを損ねて低下し得る | 未検証 |
| H3 | 外側学習 fold の OOF 予測から臓器別の二値化閾値を最適化して検証 fold に適用すると、全臓器固定閾値 0.5 より OOF Dice が改善する | 前景面積率が `lung` 2.08% 〜 `largeintestine` 19.34% と約 10 倍異なり、最適確率閾値が臓器ごとにずれる | 自力 | 特に前景率の低い `lung`/`kidney` で改善。学習側での過適合（ドナー数 5〜6/臓器）により検証側で悪化する可能性もある | 未検証 |
| H4 | CNN エンコーダ（`resnet34`）からモダン階層型エンコーダ（`convnext_small`）へ変更し、さらに両者のロジット平均 + D4 反転・回転 TTA を組み合わせると（K023 再検証）、単体 CNN を上回る | 組織切片は向きに不変であり、大域コンテキスト（臓器構造）と局所境界の両方が必要 | 自力 | エンコーダ刷新で +0.015 以上、異種ブレンド + TTA でさらに +0.005 以上改善 | 未検証 |

## 実験ログ

詳細は `experiments.jsonl`（`kumite.runs.RunStore` で追記）。主要な結果のみ抜粋する。

| run | 変更点（1つだけ） | OOF Dice | Holdout Dice | 判定 |
|---|---|---|---|---|
| E00 | Baseline (`resnet34` U-Net, 512px, 固定閾値 0.5) | | | 基準 |
