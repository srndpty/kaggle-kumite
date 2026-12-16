# 大容量データコンペの進め方

決定日: 2026-12-15（ユーザー承認済みの方針。実装は未着手）

## 背景

- 生データが数百GBのコンペは、ローカルにも退避先ドライブにも置ききれなくなった。
- 学習をストリーミングで行うことはできない。ただし前処理は分割して進められるので、縮小した派生データだけを手元に置けば済む。

## 方針

1. **方式A: Kaggle Notebook で縮小し、派生データだけを手元に置く**（大容量コンペの既定）
   - Kaggle Notebook では `/kaggle/input` にコンペのデータがマウントされるため、ダウンロードは不要。
   - Notebook 上で画像を縮小・切り出しし（例: 512px PNG、3D 低解像度 npy）、非公開の Kaggle Dataset として保存する。
     1 Notebook あたりの出力上限（約20GB）を超える場合は、患者・画像 ID で分割して複数の Notebook で作る。
   - 手元には派生データ（目安 10〜30GB）だけを置き、学習は手元の GPU で回す。
   - Code Competition の推論は、もともと Kaggle Notebook で行う必要がある。前処理を推論 Notebook の中でも同じ関数で再実行する。
2. **方式B: ローカルでファイルごとに「取得→変換→削除」を回す**（方式Aが使えない場合のみ）
   - `kaggle competitions download -f` で1ファイルずつ取得するため、遅いうえに API 制限の危険がある。
3. **方式C: 患者単位のサブサンプル**（方式Aと併用可）
   - 陽性は全件残し、陰性を間引く。上位解法の再現としては弱いので、`quality-gates.toml` と報告書に逸脱として記録する。
4. **差し替え**: Late Submission が閉じたコンペは、同じ原理を検証できる別のコンペに差し替える。
   差し替えない場合は「隔離ホールドアウトのみで評価」と明記して進める。
5. **完了済みコンペの生データは削除する**
   - 原本はコンペのデータ版とハッシュで固定されており、再取得できる。
   - ラベル CSV など保存 OOF の再採点に要るものと、派生キャッシュだけを残す。

## 証跡の扱い

- 生データ: コンペのデータ版を `upstream_pinned` として記録する（ローカルには持たない）。
- 縮小データ: `DerivedAssetStore` の生成契約に紐付ける。契約に含めるもの:
  前処理コードのハッシュ、縮小パラメータ、Kaggle Dataset のスラッグと版。
  ダウンロード後はローカルで値ハッシュとスキーマを照合する。
- 学習・推論とも同じ前処理関数を使う（`src/kumite` に置き、Kaggle 側にも同じ版を配る）。

## 対象コンペ（2026-12-15 時点の未着手分）

サイズは公開ページ記載の概算で、未確認。

| # | コンペ | 生データ概算 | 方式 | メモ |
|---:|---|---|---|---|
| 038 | Landmark Retrieval 2020 | index/test 画像＋学習用 GLDv2 | A | 039 と学習データ（GLDv2）を共有。039 の縮小データを再利用する |
| 039 | Landmark Recognition 2020 | 約100GB | A | |
| 064 | RSNA Breast Cancer Detection | 約300GB | A（＋C） | Code Competition |
| 065 | RSNA 2022 Cervical Spine Fracture | 約350GB | A（＋C） | |
| 066 | RSNA 2023 Abdominal Trauma | 約450GB | A（＋C） | DICOM＋NIfTI セグメンテーション |
| 095 | Open Problems Multimodal | 数十GB以下の見込み | 通常 | 着手時にサイズを確認 |
| 097 | Stanford Ribonanza | 数十GB以下の見込み | 通常 | bpp ファイルは必要時のみ取得 |
| 028 | Jane Street Real-Time | — | 差し替え | Late Submission closed（2026-12-15 確認） |
| 032 | MITSUI Commodity | — | 差し替え | Late Submission closed（2026-12-15 確認） |
| 027 | Jane Street Market Prediction | — | 差し替え | Late Submission closed |
| 029 | Ubiquant Market Prediction | — | 差し替え | Late Submission closed |
| 030 | G-Research Crypto Forecasting | — | 差し替え | Late Submission closed |
| 063 | RSNA Intracranial Hemorrhage | — | 差し替え | Late Submission ボタン無効・データ一覧空 |

## 残作業（着手順）

- [ ] 完了済みコンペの容量を棚卸しし、生データを削除する（残すファイルの一覧を先に作る）
- [ ] 差し替え候補を選ぶ（027/028/029/030/032 は金融時系列、063 は CT 多ラベル・患者単位 CV。カタログ外の軽量コンペから）。決めたらカタログを更新する
- [ ] 方式A の共通基盤を `src/kumite` に作る
  - `src/kumite` を Kaggle Notebook で import できるようにする（wheel を Kaggle Dataset として配る等）
  - 縮小前処理の Notebook 雛形（分割実行・Dataset 化）
  - 派生データの取得と `DerivedAssetStore` 照合
  - 推論 Notebook の雛形（同じ前処理関数・モデルは Dataset として配る）
- [ ] 039 で方式A を試し、手順を確定する（038 はその縮小データを使う）
- [ ] 064 → 065 → 066 の順に方式A を適用する

## 未確認の点

- 各コンペの実サイズ（Kaggle CLI の一覧はページ分割されるため未集計）
- Kaggle Notebook の出力上限・GPU 週間枠の現行値
- 縮小データを非公開 Dataset にしてダウンロードする場合の容量・速度
