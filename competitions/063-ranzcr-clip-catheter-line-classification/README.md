# #063 RANZCR CLiP - Catheter and Line Position Challenge

**未知の患者の胸部 X 線で、入力解像度と陽性クラス重みは位置異常・希少ラベルの識別にどう効くか。** 深さは Standard。カテゴリ E、難度 4、計算負荷 M。

## P0 参加・評価環境

[公式概要](https://www.kaggle.com/competitions/ranzcr-clip-catheter-line-classification)・[データ仕様](https://www.kaggle.com/competitions/ranzcr-clip-catheter-line-classification/data)・[参加規約](https://www.kaggle.com/competitions/ranzcr-clip-catheter-line-classification/rules)。主催は Royal Australian and New Zealand College of Radiologists。2021-03-16 締切、1,547 チーム。画像ごとにカテーテル等の有無・位置に関する11個の独立確率を予測する。主評価は各ラベルの ROC AUC の単純平均（最大化）。提出は隠しテストを含む Code Competition。

- `origin/main` の `170f6b7` から `feature/comp-063-ranzcr-clip-catheter-line-classification` を作成。`dev new 63` で data / outputs を D ドライブに配置。
- 2026-12-26 に規約承諾後、[probe.py](src/probe.py) で生成した非公開 CPU [Notebook v1](https://www.kaggle.com/code/shion5/kumite-ranzcr-063-probe) をオフラインで実行。全11列 0.5 の提出（ref 60497289）が COMPLETE、Public / Private とも 0.50000。形式と採点経路を確認した。
- RTX 4090（24,564 MiB）で ResNet-18 の既存重みを strict ロードし、全キー一致。SHA-256 は [protocol.py](src/protocol.py) のローカル観測値。11出力に置換後、ゼロ画像16枚・FP32・推論のみの CUDA 最大割当は 384 px で 358.7 MiB、640 px で 925.8 MiB。逆伝播と最適化を含む学習ピークは未計測。

## P1 事前仮説

| 仮説 | 比較 | 予想 |
|---|---|---|
| H1 | E01−E00、E03−E02 | 解像度を上げると細いラインの位置情報が残り、Abnormal 3列の平均 AUC が上がる |
| H2 | E02−E00、E03−E01 | 陽性重みで陽性率が低い3列の平均 AUC が上がる |
| H3 | (E03−E01)−(E02−E00) | 希少3列に対する重みの効果は高解像度で大きくなる |

希少3列は開発データの陽性画像数の昇順、同数なら公式列順で固定し、補助診断にのみ使う。位置注釈は自力実験に使用しない。

### 全量監査

[監査記録](audit-r2.json) のラベル順は公式 CSV と同じ。学習 30,083 枚・3,255 患者のうち、複数枚ある患者は 2,858 人、最大172枚。11,299 枚で複数ラベルが陽性。画像単位の無作為分割では同一患者の画像が学習・検証の双方に入り得る。公開テストは 3,582 枚で、隠しテストの患者構成や重複は確認できない。

| 希少ラベル | 陽性画像 | 陽性患者 | 検証 fold 0 / 1 / 2 の陽性画像 |
|---|---:|---:|---:|
| ETT - Abnormal | 79 | 67 | 26 / 26 / 27 |
| NGT - Abnormal | 279 | 160 | 93 / 93 / 93 |
| NGT - Borderline | 529 | 244 | 177 / 176 / 176 |

最多の CVC - Normal は 21,324 枚で陽性が過半数のため、E02 / E03 の陽性重みはこの列で 1 を下回る。H1 と H2 の対象は2列が共通し、独立な検証とは扱わない。

学習 JPEG の幅・高さの中央値は 2,500・2,048 px。公式 CSV と画像 ID は全件対応し、公開テスト内と学習・公開テスト間にバイト単位で一致する画像はなかった。再圧縮などによる近似重複は未検査。

## P2 検証設計

学習 JPEG の SHA-256 が一致する8組のうち2組が患者 ID をまたぎ、患者 ID だけで分けた初回監査では同一画像が fold をまたいだ。そこで同一患者または同一 JPEG でつながる行を不可分な 3,253 グループとした（`patient-jpeg-v1`）。重複8組のうち1組はラベルが異なる。正誤を判定できないため元の行とラベルをすべて保持し、同じ fold に閉じ込める。

同じ患者の全画像を同一 fold に固定する。画像 ID の一意性、JPEG の完全一致重複、画像と CSV の対応、ラベル列順、各 fold での正負の存在を検査する。患者 ID や注釈を入力しない。複数画像を持つ患者も画像単位で採点する。外側検証画像の正解は重み・epoch・閾値の選択に使わない。

- 患者と同一 JPEG の連結成分を単位に多ラベル層化3分割、seed 42。検証は順に 1,087 / 1,085 / 1,083 患者、10,027 / 10,028 / 10,028 枚。全画像の保存 OOF を再採点する。K069 に従い fold 内外の正負ペア別の差も診断する。
- E00 / E01 は 384 / 640 px で重みなし、E02 / E03 は同じ順に各学習 fold の画像数で算出した √(陰性数 / 陽性数) を BCE の陽性項に適用する。ゼロ件のクラスがあれば分割を再検討する。
- 縦横比を保ったパディング、拡張なし、ImageNet 事前学習 ResNet-18、AdamW、5 epoch、実効バッチ32（16枚×勾配累積2回）、AMP に固定。最良平均 AUC との差が 0.001 以内なら E00→E02→E01→E03 を優先。最良との差が 0.001 以内の他候補があれば、分割と同じグループ単位のペア bootstrap（1,000回、seed 42）でその差の95%区間を診断する。再標本の全画像から AUC を再計算し、勝者は変更しない。
- [Quality Gate v3](quality-gates.toml) を使用。初回監査後は各 run の学習直前に `experiment.data()` で両 CSV、学習画像全件と行順、患者分割、選定計画を照合する。公開テスト画像は export で再照合。前処理後の画像は run 中だけメモリに置く。学習と推論のコード・実効設定を SourceSpec に記録し、事前学習重みを SHA-256 と strict load で照合する。独立確率に行和制約は設けない。

### 提出と保存の事前規則

P2 レビュー後に全 JPEG を load・RGB 変換して再監査済み（33,665 枚）。初回記録は audit.json に保持。全候補で最終 epoch の fold0.pt、fold1.pt、fold2.pt を oof.npy・生 logit と同じ run に封印する。提出は勝者の3モデルを FP32 で実行し、個別に sigmoid を適用した確率の算術平均とする。再学習・TTA・代替モデルは使わず、欠損や不一致で中止する。勾配累積の端数は区間の実枚数で正規化する。bootstrap は正負不足の回を除き有効数を残す。

### 再検証

コンペのディレクトリで `uv run python src/audit.py` を実行すると既存の監査記録と照合する。`src/` で `uv run python -c "from protocol import verify_inputs, source_spec; p=verify_inputs(); source_spec(p).snapshot()"` を実行すると選定計画とソースの依存範囲も検査する。

## P3〜P6 の実験

[選定計画](selection-plan.json) と再監査を `f779451` で事前固定。E00 のみでの選定は4候補の計画と一致しないため、公式提出は P0 の疎通と P7 の勝者に限定する。各 fold のモデル初期化は seed 42 + fold 番号、画像順の乱数は42。学習は AMP、検証・提出は FP32。各 fold の検証先頭16枚でモデル再読込時の logit を照合する。

| run | px | 陽性重み | pooled AUC | 希少3列 | Abnormal 3列 |
|---|---:|---|---:|---:|---:|
| E00 | 384 | なし | 0.892999 | 0.884997 | 0.866061 |
| E01 | 640 | なし | 0.908865 | 0.899695 | 0.874650 |
| E02 | 384 | あり | 0.892401 | 0.880457 | 0.858463 |
| E03 | 640 | あり | 0.899982 | 0.884552 | 0.867542 |

[自力実験の再集計](analysis-p4.json) を確定後、以下の本人公開コードを調べた。

- [7位 analokmaus](https://github.com/analokmaus/kaggle-ranzcr-clip-public) はセグメンテーションと分類を連結し、外部画像でも学習。[SegAndCls12](https://github.com/analokmaus/kaggle-ranzcr-clip-public/blob/main/configs2.py#L143-L178) の [strong](https://github.com/analokmaus/kaggle-ranzcr-clip-public/blob/main/transforms.py#L29-L42) から左右反転だけを採用。画像ごとに確率0.5で学習時に反転し、E00 と比較する（E04、選定外）。左右性がラベルにない一方、解剖学的な配置の変化で悪化する可能性もある。
- [22位 lRomul](https://github.com/lRomul/ranzcr-clip) は 1024 px とソフト疑似ラベルの二段階学習。解像度は自力比較済みであり、教師モデル由来の追加要因を避けるため疑似ラベルは見送った。

### P8 レビュー後の検査

- 過去の CV・分析・提出の再検証には、レビュー時点の [f3cb98f](https://github.com/srndpty/kaggle-kumite/commit/f3cb98f8a635175815b561da09661234b61da577) のソースと当時の data / outputs を使う。現行コードは実験時のハッシュと異なる。過去の run・判定・manifest は変更していない。
- 以降の学習では固定済みの fold マスクから期待値を作り、`fit()` で受け取った行番号・ラベル・陽性重みの SHA-256 と件数を検査する。実測値は各 run の `steps.json` に保存し、新しい export でも照合する。E00〜E04 にはこの時点の記録がない。以前の検査で確認できたのは分割と学習回数まで。
- [公式照合記録](official-final-v1.json) は `uv run python src/official.py verify` でオフライン検証できる。Kaggle CLI の SDK を利用できる認証済み Python 環境では、UTF-8 モードで `python -X utf8 src/official.py live` を実行すると提出一覧と指定版のコード・公開出力を再取得し、手元の封印済み Notebook を含めて照合する。新規の公開比較記録は最大絶対差が 10⁻⁶ を超えれば作成を中止する。過去の差の扱いは[報告書](report.md)を参照。

### 再現手順

640 px の訓練画像配列だけで主記憶を約 34.43 GiB 使用する（30,083 × 640 × 640 × 3 バイト）。実行機の主記憶は 128 GB。

リポジトリで `dev download 63` 後、このコンペのディレクトリから実行。公式データ、CUDA、Torch Hub の checkpoints に [ResNet-18](https://download.pytorch.org/models/resnet18-f37072fd.pth) が必要。重みはローカル観測ハッシュで照合する。下記は未実行の環境での順序。既存 run を再学習するときは `--attempt r2` 等を指定する。再試行は別 ID・別計画となり、既存の選定記録を変更しない。

```powershell
uv run python src/audit.py
foreach ($id in 'E00','E01','E02','E03') { uv run python src/experiment.py --recipe $id }
uv run python src/analysis.py p4 write
uv run python src/reproduce.py
uv run python src/finalize.py select
uv run python src/finalize.py export
uv run python src/finalize.py stage
uv run python src/analysis.py p7 write
```

レビュー時点のコミットで既存結果を検証する場合は `uv run python src/analysis.py p7 verify`、`uv run python src/finalize.py verify` を使う。配布用の `outputs/deploy-final/models` と `notebook` は非公開。公開サンプルの実行結果を取得後、`uv run python src/submission_check.py outputs/deploy-final/remote/submission.csv --version 1` で照合する。外部環境の値差は別記録とし、ローカルの経路比較とは区別する。

## 最終結果

E04 は E00 に学習時の左右反転を加え、pooled AUC 0.886350（−0.006650）。[選定記録](selection.json) の勝者 E01 を export `final` として提出した。**Public 0.93762、Private 0.94553**。GPU 版の実行待ちに同一モデルの CPU 版も検証した（`src/finalize.py` の各操作に `--export-id cpu`）。CPU 版は未提出。

[振り返り](report.md)・[全5 run の診断](analysis-p7.json)・[公開サンプルの照合](public-final-v1.json)・[K014](../../knowledge/K014-ranking-vs-probabilities.md)・[K069](../../knowledge/K069-cross-fold-auc-pairs.md)

## 進捗

- [x] P0. 参加・評価環境の確認（Rules 承諾、データ取得、ダミー提出で採点されるか）
- [x] 学習前に `quality-gates.toml` の特性・不変条件・外部評価を実験設計に合わせて確定する
- [x] P1. 問題設定・EDA（予測仮説を3件以上。予想する結果も先に書く）
- [x] P2. 検証分割の設計（リーク経路の洗い出し、fold の確定）
- [x] P3. Baseline の固定（seed・fold・指標・前処理。可能なら初回の Late Submission）
- [x] P4. 自力の仮説検証（上位解法を読む前に 3〜6 実験）
- [x] P5. 上位解法の調査（アプローチの異なる上位解法を 2〜3 件。出典の種類を記録）
- [x] P6. 上位解法の着眼点の再現（1〜3 件をアブレーション）
- [x] P7. 最終評価・エラー分析（事前に決めたモデルの外部評価と CV との整合性）
- [x] P8. 知見の保存（`report.md`、`knowledge/` のカード）
