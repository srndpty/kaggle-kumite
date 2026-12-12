# #075 VinBigData Chest X-ray Abnormalities Detection

深さは Standard。作業ブランチは `codex/comp-075-vinbigdata-chest-xray-abnormalities-detection`、分岐元は Phase C を含む `main@6ff4098`。

- [x] P0 公式採点確認。2026-12-12 06:38:46 JST に sample の全 3,000 行を `14 1 0 0 1 1` で提出し、Kaggle CLI で COMPLETE、Public 0.052、Private 0.045。提出 SHA-256 は `7a205a728234d57d206367e42db235750204777f50cde67405ab1cd8bdb906fe`。採点経路の確認だけに使用した。
- [x] P1 注釈 EDA と画像原本の調査。
- [x] P2 分割、代理採点、資産と選定の契約を事前登録。
- [x] P3 E00 を v3 で公開。pooled OOF mAP 0.316736。
- [x] P4〜P8 完了。P4 の E03 を採用。隔離 holdout 0.327366、公式 Late Public 0.176 / Private 0.185。詳細は [報告書](report.md)。

## 正解と代理評価

主催者の論文によると、学習用画像は3名が独立に注釈した。テスト側では独立注釈を経験のある別の2名が裁定して最終合意を形成した。公式側における個々の bbox の統合・除外規則と Kaggle の採点コードは確認できていない。CV と隔離 holdout は、以下の局所規則を使う代理評価である。 [主催者の VinDr-CXR データ論文](https://storage.googleapis.com/kaggle-media/competitions/VinBigData/VinDr_CXR_data_paper.pdf#page=4)

**主評価を reader-linkage-proxy-v2 に固定する。** 同一画像・同一クラス内で読影者間の IoU が 0.5 以上となるグループを、最小ペア IoU の大きい順に完全連結で統合する。同じ読影者の2箱を同じ群に入れず、群の角座標を読影者等重みで平均する。単独所見は残す。IoU 同点は読影者 ID と座標順で決める。画像に所見が一つもなければクラス14とする。旧版の完全一致除去を固定感度分析として残す。学習側の bbox レシピを切り替えても、採点側は固定の統合規則を生注釈に適用する。変更根拠は読影者間重複の実測と公式テストの合意形成であり、CV・holdout・Late の成績は選択に使用しない。

**局所 mAP。** クラスごとに confidence 降順、同点は画像 ID・bbox の辞書順。全正解中の最大 IoU を選び、正解が使用済みなら FP とする。次善候補への付け替えは行わない。最大 IoU の同点は先頭、正解の bbox は座標順。IoU は連続座標で計算し +1 を加えず、0.4 と一致する予測を FP とする。AP は precision の右側包絡を作り、異なる recall 全点で積分する。15クラスの等重み平均とし、対象集合に正例のないクラスがあれば停止する。クラス14の bbox は半開区間 `0 0 1 1` の1画素。Oxford 配布キットの `VOCevaldet.m` を確認し、全候補中の最大 IoU を選ぶ重複判定と `VOCap` の使用を確認した。キットの実装は inclusive 座標（+1）と `>=` なので、半開1画素と 0.4 超を定めた今回の代理採点と境界が異なる。Kaggle の境界値実装、座標端点、同点順、クラス14の内部採点は未確認。0.4 超は当時の評価欄を引用した記録で確認した。 [Kaggle の公式データ仕様](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/data) [当時の評価欄の引用](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/discussion/218552) [VOC 2010 開発キット本体](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2010/VOCdevkit_08-May-2010.tar)

## 分割と資産の照合

`registration.json` に split v1、公式注釈・提出テンプレートおよびテスト DICOM の期待ハッシュを独立に固定する。Kaggle から取得したバイトは `local_observed`。既存 split v1 の JSON は変更しない。新しい注釈監査と画像集計は別の証跡に置く。

`assets.load_active` が `checked_bytes` で取得した同じバイトを解析し、分割のバージョン・注釈の結合を照合する。`prepare.py verify` が被覆、群、割当を確認する。P3 のデータローダー・OOF・隔離採点はこの一つの active split と、そこから分けた ID・注釈を受け取る。`fold_targets` は学習行と外側採点行を先に分ける。DICOM は ZIP から取得した同じバイトを画像単位で原本ハッシュと照合してからデコードする。公式テストの ZIP エントリも固定したテスト原本一覧からハッシュを解決し、提出時に実消費バイトを照合する。毎回画像全件を再デコードする必要はない。P3 では CV/推論の消費入口でこれらを配線し、v3 の資産アンカーと必須不変条件へ記録する。

患者 ID を利用できる場合は画素一致との推移的連結を使う。単一の非空 ID しか観測されない場合は識別力がないためグループキーから除く。実データでは全学習画像で患者 ID が空だった。分割・paired bootstrap のグループは確認した画像重複に基づく代理単位であり、患者単位の独立性は未検証。

### 再現

1. 公式トレーニング注釈バイト、sample CSV、全 DICOM ZIP と封印済み `outputs/split-v1.json` を用意する。
2. `src/prepare.py verify ANNOTATIONS --split SPLIT` で active split を照合する。
3. `src/audit_images.py ANNOTATIONS SPLIT ARCHIVE SAMPLE SCAN_DIR --workers 12` を実行する。
4. `src/review_eda.py ANNOTATIONS SPLIT SCAN_DIR EDA_JSON` で集計する。`SCAN_DIR` は Git 管理外に置く。

## 本番前の実験登録

共通設定は `src/plan.py`。Faster R-CNN ResNet-50 FPN の COCO V1 detector から、分類・bbox 回帰 head を14所見と背景用に初期化する。事前学習重みは P3 のロード前に取得元と digest を照合する。長辺を640に合わせる等方 resize＋正方形 zero pad。グレースケールを3チャネルで供給し、COCO 初期重みの既定のチャネル正規化を使う。モデル内部の追加リサイズは無効化する。augmentation は学習時の水平反転 p=0.5 のみ。SGD、学習率0.005、momentum 0.9、weight decay 0.0005、500 step warmup 後 cosine、固定12,000 optimizer steps、batch 4、サンプル提示48,000件/fold、seed 75。外側ラベルを early stopping に使用しない。

| ID | 比較対象 | 変更要因・事前仮説 |
|---|---|---|
| E00 | ダミー提出はパイプライン確認のみ | 固定640、表現可能範囲による DICOM 強度正規化、学習 bbox は完全一致除去。 |
| E01 | E00 | 学習 bbox を読影者間で統合し、重複を教師として学ぶ影響を減らす。評価用 bbox は主評価のまま。 |
| E02 | E00 | 強度のみ Rescale 後の画像内 1/99 パーセンタイルに変更し、露出差に頑健かを確認する。 |
| E03 | E00 | NMS IoU のみ 0.50 から 0.35 に下げ、重複 FP が減るか、近接病変の recall が下がるかを確認する。E00 の fold checkpoint と pre-NMS 候補を共有し再学習なし。 |
| E04 | P4 採用構成 | 解像度だけ 640 から800へ変更し、小さい所見での再現率を確認する。batch・更新数・学習率・提示数は固定。実行時間と画素処理量の差を併記する。 |
| E05 | P4 採用構成 | 推論のみ水平反転 TTA を追加。元画像と反転画像を同一 checkpoint で推論し、原寸へ戻した pre-NMS 候補を連結して一回だけ NMS。再学習なし。 |

Baseline は BitsStored と PixelRepresentation の表現可能範囲に RescaleSlope/Intercept を適用して線形正規化。タグがなければ slope=1、intercept=0。E02 は rescale 後の有限画素に対して百分位を計算し、宣言した飽和を適用する。MONOCHROME1 はスケーリング後に極性を反転する。WindowCenter/Width は記述統計に使う。非有限値、対応外の Modality LUT、空レンジ、未登録の値域異常はエラーとして扱う。観測済み3件は原本 SHA-256 と宣言・観測値（14 bit unsigned、最小3・最大16,903）の一致を条件に、Baseline の上限を32,767へ拡張する。画素はクリップせず、E02 でも同じ例外照合を行った上で、レシピで指定した百分位飽和だけを適用する。

`postprocess.py` は pre-NMS 候補から class-wise NMS を行う。confidence 0.05 以上、クラスごとの上位1,000候補、全クラス最大100件を固定し、NMS 閾値だけを E03 で変更する。既処理の検出には再 NMS しない。最終所見がゼロの場合だけクラス14を出し、confidence は `1 - max(原寸へ逆変換・クリップした後に幅と高さが正の候補の score)` とする。有効候補がなければ max は 0。保存する候補は有効かつ 0.05 以上の全件で、該当がなければ最大 score の有効候補1件を向きごとに残す。クラス別上位件数制限と NMS は保存後。TTA は原画像・反転画像の保存候補を連結する。ROI のスコアと座標の有限性はクリップ前に検査する。

`stage_plan` は、事前登録順の P4（E00、E01、E02、E03）と P6（E04、E05）から個別の `SelectionPlan` を構成する。正式な run ID は本番着手前にレシピごとに一意に割り当てる。共通 OOF の pooled mAP は最大化し、最高値から0.001以内なら登録順を採用する。P6 の勝者が P4 より0.001超改善した場合だけ P6 の正式 receipt を採用する。全敗・実質同点では P4 の receipt を使う。採点対象、分割、実消費データ、親 checkpoint または receipt を照合できなければ比較を停止する。P6 の調査は P5 開始後に行い、実測成績によって候補や採用規則を差し替えない。

fold checkpoint、原寸 bbox 付き OOF、推論のみの比較に必要な pre-NMS 候補、実効学習予算、採点入力と診断を保存する。外側ラベル改変が訓練入力・学習判断・推論結果を変えないことを確認する。P7 では期待入力付き分析監査と期待 receipt 付き export 監査の成功後に隔離採点する。

## 再レビュー時の実測と判断

- 学習画像15,000件、注釈67,914行、各画像3名。3,683画像で読影者間の所見クラス集合が異なった。同一画像・同一クラスの異読影者 bbox は35,521ペアで、22,183ペアが正の IoU、16,163ペアが IoU 0.5 以上。完全一致除去では36,096所見 bbox、完全連結統合では24,230所見 bbox。クラス別ペア数・IoU 分布・bbox 数は `review-eda.json` に収録した。
- 64×64の正規化縮小画像から水平・垂直 dHash（128 bit、Hamming 距離4以下）で260ペアを抽出し、画素差の平均2.55以下かつ99パーセンタイル12以下を両方満たしたのは1ペア。既に同じ完全一致画素グループの1ペアだけだった。次点の平均差は約9.15/255。追加で統合する根拠が得られず、split v1 を維持した。この探索で幾何変換を伴う重複や同一患者の別撮影を排除できる範囲には限界がある。
- 隔離2,250画像、開発各4,250画像を維持した。No finding は fold 0/1/2 と holdout で順に70.40%、70.05%、71.51%、71.02%。複数所見画像は同じ順で1,174、1,168、1,115、608。希少なクラス12は20、33、30、13画像で、率のばらつきと AP の感度が大きい。段階選定は pooled OOF を使い、fold・クラス別値とグループ単位の区間を補助にする。15クラスの被覆があり、大幅な再分割の根拠は得られなかった。
- 画像幅823〜3,320、高さ927〜3,408。MONOCHROME1 は2,643件、MONOCHROME2 は12,357件、全件 unsigned。BitsStored は10/12/14/16。RescaleSlope/Intercept は有限の1/0またはタグ欠損。Window Center/Width は各423件が欠損し、分位点と複数値件数を記録した。原寸 bbox の範囲外は0件。宣言画素値域を超えた3画像は登録した処理で両レシピが有限な正規化結果を返した。画素最大値は65,535、最小値は0。テスト3,000件は原本ハッシュを記録し、2件で照合済みバイトの実復号を確認した。
- split の SHA-256 は `d54f4b8d242f0eb3966a1026767fe034eb719cf12fc58b7ca7ff2854717ca272`。旧採点方式は固定感度分析にのみ使用する。データ、個別画像 metadata、サムネイル、近似重複候補の識別子は Git 管理外。

`prepare` は再解析用の候補を新規パスに生成する。active split v1 は初回レビュー時の JSON バイトを保持し、今回更新した採点・EDA を別証跡に保存している。再生成した候補を active split として使う場合には差と期待ハッシュのレビューが必要。

## P3〜P8 の着手前確認

合成 fixture の v3 `reserve_cv`、`publish_gated_cv`、`select_runs`、`verify_selection` を通し、P4 公開済み run を異なる P6 計画へ含めると計画ハッシュ不一致になることを再現した。P6 は E04・E05 の独立計画とし、元の P4 winner を比較基準として recipe と親ハッシュへ結合する。両 receipt の検証、採点集合と比較可能性の確認後にだけ従来の 0.001 超の採用判定を行う。勝利、全敗、同点、比較不能、receipt 改変をテストした。

学習行だけを使う pinned-memory smoke では、640/800 px とも batch 4・4 step を実行した。各設定で空 bbox と所見画像を各8件扱い、損失の有限性、原寸 bbox の往復（反転あり・なし）、外側ラベル改変に対する学習ターゲットの独立性、ROI の最終 NMS 前候補を確認した。計測値と Transfer Syntax の件数は `preflight.json`。非圧縮は pydicom native、JPEG 2000 lossless は Pillow を明示指定し、それ以外の Syntax は拒否する。実行契約へ依存バージョン、GPU、資産消費順、例外と Syntax を含める。

初回 E00 は Windows の pinned-memory スレッドが stride 0 の3チャネル展開を拒否し、step 0 で停止した。画像の値を保つ連続メモリへの修正後、同じ pinned-memory 経路で smoke を再実行した。この障害は実装中に自然発生した実行時エラーで、Quality Gate の意味監査による検出や注入試験とは別に数える。失敗した予約から公開 run は生成されなかった。

P7 の paired bootstrap は確認した重複画像群を同じ重みで両モデルに適用する。15クラスに正例がある200再標本を採用する。欠けるクラスがある試行は標本全体を除外し、除外件数を報告する。上限4,000回で200標本が揃わなければ停止する。旧正解での集計は感度分析に限る。

本番 CLI は `src/cv.py`、`src/analysis075.py`、`src/export075.py`。共通の引数は `--annotations`、`--split`、`--archive`、`--weights`。CV は `cv.py run --stage P4 --recipe E00` から E03 まで行い、`cv.py select --stage P4` で元の receipt を固定する。P5 後に P6 の E04・E05 を実行して独立に select する。未公開の個別 run が失敗した場合は、予約が実行中でないことを確認し、残骸があれば `dev orphans 075` で確認・整理して同じ ID で再開する。公開済み run の別試行には `--attempt` を使う。この CLI では段階内の全候補と P6 が参照する P4 receipt に同じ suffix が必要。公開済みの異なる suffix を1つの選定計画へ混在させない。

P7 の分析は `analysis075.py write --manifest PATH` と `verify --manifest PATH` を分離する。最終 export は `export075.py write --sample SAMPLE --test-inventory INVENTORY`、公開済み隔離スコアの再検証は同じ設定の `audit`。後者は正式 receipt と export の意味監査に通過したときだけ事後 scorer を呼ぶ。
