# 大容量データコンペの進め方

決定日: 2026-12-15（ユーザー承認済みの方針。2026-12-18 に方式A 共通基盤を実装し、`#064` で初適用完了）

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
4. **差し替え**: 今回確認した `#038` / `#039` 等では Late Submission が閉じており、規約同意・データダウンロード自体も HTTP 403 で実行できなかった（実測事実）。このようにデータ取得・採点が不可能なコンペは候補から削除し、同じ原理を検証できる別のコンペ（30GB 程度以内・Late Submission open 実確認済み）に差し替える。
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
| 038 | Landmark Retrieval 2020 | — | 差し替え済み | Late Submission closed（2026-12-18 確認）。Humpback Whale Identification に差し替え（2026-12-21） |
| 039 | Landmark Recognition 2020 | — | 差し替え済み | Late Submission closed（2026-12-18 確認）。Quick, Draw! Doodle Recognition Challenge に差し替え（2026-12-21） |
| 064 | RSNA Breast Cancer Detection | 約300GB | A（適用済み） | Code Competition。512px JPEG 16 シャード（約 1.83GB）に縮小し P0〜P8 完了（2026-12-18） |
| 065 | RSNA 2022 Cervical Spine Fracture | 約350GB | A（＋C） | |
| 066 | RSNA 2023 Abdominal Trauma | 約450GB | A（＋C） | DICOM＋NIfTI セグメンテーション |
| 095 | Open Problems Multimodal | 数十GB以下の見込み | 通常 | 着手時にサイズを確認 |
| 097 | Stanford Ribonanza | 数十GB以下の見込み | 通常 | bpp ファイルは必要時のみ取得 |
| 028 | Jane Street Real-Time | — | 差し替え済み | Late Submission closed（2026-12-15 確認）。Web Traffic Time Series Forecasting に差し替え（2026-12-21） |
| 032 | MITSUI Commodity | — | 差し替え済み | Late Submission closed（2026-12-15 確認）。Santander Value Prediction Challenge に差し替え（2026-12-21） |
| 027 | Jane Street Market Prediction | — | 差し替え済み | Late Submission closed。DRW - Crypto Market Prediction に差し替え（2026-12-21） |
| 029 | Ubiquant Market Prediction | — | 差し替え済み | Late Submission closed。Google Brain - Ventilator Pressure Prediction に差し替え（2026-12-21） |
| 030 | G-Research Crypto Forecasting | — | 差し替え済み | Late Submission closed。Grupo Bimbo Inventory Demand に差し替え（2026-12-21） |
| 063 | RSNA Intracranial Hemorrhage | — | 差し替え済み | Late Submission ボタン無効・データ一覧空。RANZCR CLiP - Catheter and Line Position Challenge に差し替え（2026-12-21） |

## 残作業（着手順）

- [x] 作業ドライブ（C）から退避先（`D:\KaggleKumiteStorage`）へ `data` / `outputs` を移す
      （2026-12-24 完了。`dev storage status` / `dev storage relocate` で 17 コンペ・246GB を移動し、
      全 194 件がリンクになった。C の空きは 148GB → 407GB）
- [ ] 完了済みコンペの容量を棚卸しし、生データを削除する（残すファイルの一覧を先に作る。
      退避は済んでいるので急がないが、退避先も 2.2TB / 3.7TB 使用）
- [x] 差し替え候補を選び、カタログを更新する（2026-12-21 完了。確認方法と結果はカタログの「Late Submission 確認メモ」）
- [x] 方式A の共通基盤を `src/kumite` に作る（2026-12-18 完了）
  - `src/kumite` を Kaggle Notebook で import できるようにする（`shion5/kumite-wheel` v2、SHA-256 固定照合）
  - 縮小前処理の Notebook 雛形（`kaggle_notebook.py` の `NotebookSpec`・分割実行・Dataset 化）
  - 派生データの取得と `DerivedAssetStore` 照合（`kaggle_assets.py` の決定論的 tar シャード・`schema_version=2` 部分/完成マニフェスト統合、`image_prep.py`）
  - 推論 Notebook の雛形（`#064` の `export.py` で fp16・1 パス DICOM デコード + 5-fold 同時推論を実装）
- [x] ~~039 で方式A を試し、手順を確定する~~（Late Submission closed のためスキップ・差し替え対象へ）
- [x] 064 に方式A を適用する（2026-12-18 完了）
- [x] 065 に方式A を適用する（完了）
- [ ] 066 に方式A を適用する

## 未確認の点

- 各コンペの実サイズ（Kaggle CLI の一覧はページ分割されるため未集計）
- Kaggle Notebook の出力上限・GPU 週間枠の現行値
- 縮小データを非公開 Dataset にしてダウンロードする場合の容量・速度
