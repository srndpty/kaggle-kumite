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
- [x] P4. 自力の仮説検証 3 件と保存 OOF の公開
- [x] P5. 参加者本人の解法記事 3 件を調査
- [x] P6. 連続スライスによる孤立マスク抑制を検証
- [x] P7. 最終選定、OOF のエラー分析、Kaggle の外部採点
- [x] P8. レポートと知見カードを更新

## 仮説

P0 の `shion5/kumite-080-dummy` v1 は Public / Private ともに 0.00000。疎通確認用の全空マスクであり、選定候補は E00–E03 とする。初回の送信時は Notebook 実行中で HTTP 400、実行完了後の再送信で採点された。

ローカル指標はスライス・臓器ごとの Dice 平均を 40%、撮像日・臓器ごとの 3D Hausdorff スコア平均を 60% とする。両方空の Dice は 0。Hausdorff は各軸を単位区間に正規化した対称距離を立方体の対角長で割り、1 から引く。両方空の距離スコアは 1、片方空は 0。欠番は空の面として座標を保つ。公式採点の Hausdorff 集約と空マスク規約を完全には照合できていないため、ローカル近似として記録する。

学習データは 85 患者、38,496 スライス。陽性率と陽性面積中央値は大腸が 36.6%・1,312 画素、小腸が 29.1%・1,600 画素、胃が 22.4%・962 画素。欠番のある撮像日は 0 件。患者をまたぐ同一 PNG バイト列は同一分割グループにまとめる。fold 0–3 は 9,616 / 9,584 / 9,584 / 9,712 枚。近傍画像は同じ撮像日の連番から取得する。

## 再現手順

コンペディレクトリで実行する。分割マニフェストは全画像と正解 CSV の SHA-256 を含む。

```powershell
function Invoke-080 {
    uv run python @args
    if ($LASTEXITCODE -ne 0) { throw "コンペ #080 のコマンドが失敗しました" }
}
Invoke-080 src/gi_data.py data outputs/split-v1.json
Invoke-080 src/train.py E01 --smoke
foreach ($trial in 'E00', 'E01', 'E02', 'E03') { Invoke-080 src/train.py $trial }
Invoke-080 src/train.py select
Invoke-080 src/train.py S00 --plan selection-p6.toml
Invoke-080 src/train.py S01 --plan selection-p6.toml
Invoke-080 src/train.py select --plan selection-p6.toml --receipt outputs/selection-p6.json
Invoke-080 src/analyze.py S01 --baseline S00
Invoke-080 src/sensitivity.py
Invoke-080 src/export.py <owner> <export-id> --plan selection-p6.toml --receipt outputs/selection-p6.json
```

比較は同じ患者 fold と seed 80 を用いる。4 エポック、AdamW、学習率 0.001、バッチ 16、閾値 0.5 を共通とする。最良のローカル OOF スコアから 0.001 以内に入った候補を、選定計画の優先順で選ぶ。

`outputs/split-v1.json` の SHA-256 は `290ece2bdcf6cdf7536121c8a2c413f888ce48123099cef245a53e9328ec6342`。P4 は全候補の OOF 再採点で E00 を選定した。`outputs/selection.json` の SHA-256 は `2d7ee399b161139c7f7a94075638802fcbaf302c08f158224f721f973d691f06`。

既存データで再実行する場合は trial 名にハイフンで接尾辞を付けた新しい run ID を、同じ優先順の選定計画と `--run-id` に指定し、計画を実行前にコミットする。S01 の親は `--parent` で再実行した S00 の ID を指定する。選定記録と export にも新しい保存先を使う。

レビュー前の run と提出は、当時のコミット `fb4d426` の証跡を保持する。現行の分析は保存 OOF を Quality Gate で検証して再利用する。強化したソースで学習・export を再現する場合は新しい run ID と選定記録を使う。

RLE は 1 始まりの行優先。非対称な長方形で走査順を検査する。Kaggle の公開プレビューは、公式 CSV が見出しのみで `test` が存在せず `train.csv` がある場合に限る。本番 CSV が空の状態で `test` が存在する場合は停止する。[Kaggle 評価仕様](https://www.kaggle.com/competitions/uw-madison-gi-tract-image-segmentation/overview/evaluation)

提出には `outputs/exports/outputs/runs/<export-id>/` の確定済み Notebook を使う。チェックポイントと Dataset メタデータを非公開 Kaggle Dataset に登録する。Notebook が各チェックポイントの SHA-256 を照合する。以下の `<version>` には Notebook 登録結果のバージョン番号を使う。

```powershell
$export = (Resolve-Path 'outputs/exports/outputs/runs/<export-id>').Path
$weights = New-Item -ItemType Directory 'outputs/kaggle-weights'
Copy-Item (Join-Path $export 'fold-*.pt') $weights.FullName
Copy-Item (Join-Path $export 'dataset-metadata.json') $weights.FullName
kaggle datasets create -p $weights.FullName
kaggle kernels push -p $export
kaggle kernels status <owner>/kumite-080-final
kaggle competitions submit uw-madison-gi-tract-image-segmentation -k <owner>/kumite-080-final -v <version> -f submission.csv -m 'Kumite 080 final'
kaggle competitions submissions -c uw-madison-gi-tract-image-segmentation
```

| # | 仮説 | 根拠（EDA） | 出所（自力 / 上位解法） | 結果 |
|---|---|---|---|---|
| H1 | 前後 1 枚の入力で臓器境界の欠落が減る | 撮像日内の連続スライスでは臓器が空間的に連続する | 自力 | 合成 OOF は 0.002118 低下 |
| H2 | BCE に soft Dice を足すと小面積の臓器の再現率が改善する | 小面積の陽性画素は BCE への寄与が小さい | 自力 | 3 臓器で小面積の再現率が上昇。合成 OOF は 0.028929 低下 |
| H3 | 320×320 入力で細い境界の距離誤差が減る | 解像度を上げると縮小時に細い構造が残りやすい | 自力 | HD スコアと合成 OOF が低下 |

## 実験ログ

詳細は `experiments.jsonl`（`kumite.runs.RunStore` で追記。記録は書き換えず、やり直しは別の run_id）。主要な結果のみ抜粋する。

| run | 変更点（1つだけ） | OOF | Late | 判定 |
|---|---|---|---|---|
| E00 | 中心スライスを複製する U-Net | 0.581107 | — | 基準 |
| E01 | 前後 1 枚を入力 | 0.578989 | — | E00 比 −0.002118 |
| E02 | BCE に soft Dice を追加 | 0.552178 | — | E00 比 −0.028929 |
| E03 | 入力を 320×320 に変更 | 0.569230 | — | E00 比 −0.011877 |
| S00 | P4 勝者 E00 を再学習 | 0.581107 | — | E00 と OOF が一致 |
| S01 | S00 に孤立マスク抑制を追加 | 0.583143 | Public 0.74373 / Private 0.73545 | 最終採用 |

## P6 の事前計画

`selection-p6.toml` で S00、S01 の優先順と許容差 0.001 を固定する。S00 は P4 で選定した学習構成を新 ID で再実行する。S01 は S00 の保存 OOF に、同じ撮像日・同じ臓器で前後どちらの連番スライスにも陽性マスクがない場合だけ当該予測を空にする処理を加える。欠番や撮像日の端で隣がなければ空扱いとする。孤立偽陽性を除くことで HD スコアの改善を予想し、見逃しとの増減を確認する。3 位解法の連続陽性を使う着眼点を、事前閾値 0.5 の単独変更として検証する。
