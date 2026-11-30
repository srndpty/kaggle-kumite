# #080 UW-Madison GI Tract Image Segmentation

- URL: https://www.kaggle.com/competitions/uw-madison-gi-tract-image-segmentation
- カテゴリ: E / 難度: 4 / 計算負荷: M
- 今回の比較実験テーマ: MRIスライス間文脈・3クラス分割
- 深さは Standard
- 作業ブランチは `codex/comp-080-uw-madison-gi-tract-image-segmentation`。分岐元は `origin/main` の `91fb0c4`。

## コンペ概要

放射線治療のために撮像した腹部 MRI から、胃・小腸・大腸の輪郭をスライスごとに推定する。主催は University of Wisconsin–Madison。

## 基本情報（P0 で記入）

- 評価には Dice と 3D Hausdorff を用いる。[Kaggle 評価仕様](https://www.kaggle.com/competitions/uw-madison-gi-tract-image-segmentation/overview/evaluation)
- Code Competition。提出 CSV の列は `id,class,predicted`。マスクは RLE で表現する。
- 公式ファイル一覧へのアクセスを確認済み。疎通用 Notebook は `src/dummy.py` から生成する。
- 画像は患者と撮像日の階層に格納された PNG。学習ラベルは `train.csv` に含まれる。

## 進捗

CV run の公開には共通 Quality Gate が必須。評価単位・分割・採点関数を決めたら、
[Quality Gate 仕様](../../docs/agent/experiment-quality-gates.md) に沿って学習・選定・最終 export の入口を実装する。

- [x] P0. 公式データ取得と Late Submission の採点を確認
- [x] P1. 問題設定・EDA と事前仮説
- [x] P2. 患者単位の検証分割と事前選定計画
- [x] P3. Baseline の固定と保存 OOF の再採点
- [ ] P4. 自力の仮説検証（上位解法を読む前に 3〜6 実験）
- [ ] P5. 上位解法の調査（アプローチの異なる上位解法を 2〜3 件。出典の種類を記録）
- [ ] P6. 上位解法の着眼点の再現（1〜3 件をアブレーション）
- [ ] P7. 最終評価・エラー分析（事前に決めたモデルの外部評価と CV との整合性）
- [ ] P8. 知見の保存（`report.md`、`knowledge/` のカード）

## 仮説

P0 の `shion5/kumite-080-dummy` v1 は Public / Private ともに 0.00000。疎通確認用の全空マスクであり、選定候補は E00–E03 とする。初回の送信時は Notebook 実行中で HTTP 400、実行完了後の再送信で採点された。

ローカル指標はスライス・臓器ごとの Dice 平均を 40%、撮像日・臓器ごとの 3D Hausdorff スコア平均を 60% とする。両方空の Dice は 0。Hausdorff は各軸を単位区間に正規化した対称距離を立方体の対角長で割り、1 から引く。両方空の距離スコアは 1、片方空は 0。欠番は空の面として座標を保つ。公式採点の Hausdorff 集約と空マスク規約を完全には照合できていないため、ローカル近似として記録する。

学習データは 85 患者、38,496 スライス。陽性率と陽性面積中央値は大腸が 36.6%・1,312 画素、小腸が 29.1%・1,600 画素、胃が 22.4%・962 画素。欠番のある撮像日は 0 件。患者をまたぐ同一 PNG バイト列は同一分割グループにまとめる。fold 0–3 は 9,616 / 9,584 / 9,584 / 9,712 枚。近傍画像は同じ撮像日の連番から取得する。

## 再現手順

コンペディレクトリで実行する。分割マニフェストは全画像と正解 CSV の SHA-256 を含む。

```powershell
uv run python src/gi_data.py data outputs/split-v1.json
uv run python src/train.py E01 --smoke
foreach ($trial in 'E00', 'E01', 'E02', 'E03') { uv run python src/train.py $trial }
uv run python src/train.py select
uv run python src/export.py <owner> <export-id>
```

比較は同じ患者 fold と seed 80 を用いる。4 エポック、AdamW、学習率 0.001、バッチ 16、閾値 0.5 を共通とする。最良のローカル OOF スコアから 0.001 以内では `selection.toml` の先頭候補を選ぶ。

| # | 仮説 | 根拠（EDA） | 出所（自力 / 上位解法） | 結果 |
|---|---|---|---|---|
| H1 | 前後 1 枚の入力で臓器境界の欠落が減る | 撮像日内の連続スライスでは臓器が空間的に連続する | 自力 | 合成 OOF は 0.002118 低下 |
| H2 | BCE に soft Dice を足すと小面積の臓器の再現率が改善する | 小面積の陽性画素は BCE への寄与が小さい | 自力 | 未計測 |
| H3 | 320×320 入力で細い境界の距離誤差が減る | 解像度を上げると縮小時に細い構造が残りやすい | 自力 | 未計測 |

## 実験ログ

詳細は `experiments.jsonl`（`kumite.runs.RunStore` で追記。記録は書き換えず、やり直しは別の run_id）。主要な結果のみ抜粋する。

| run | 変更点（1つだけ） | OOF | Late | 判定 |
|---|---|---|---|---|
| E00 | 中心スライスを複製する U-Net | 0.581107 | — | 基準 |
| E01 | 前後 1 枚を入力 | 0.578989 | — | E00 比 −0.002118 |
