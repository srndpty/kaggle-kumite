# #099 Vesuvius Challenge - Ink Detection

- 深さ **Standard**
- 作業ブランチ `codex/comp-099-vesuvius-challenge-ink-detection`、分岐元 `main`（`6ff4098`）
- 比較テーマは、入力する深さと深さ方向の畳み込みが未知断片のインク検出に与える影響

## 進捗

- [x] P0 参加・評価環境の確認（公式採点と公開サンプル再生）
- [x] P1 問題設定・EDA
- [x] P2 検証分割の設計
- [x] P2 差分レビュー承認
- [x] P3 Baseline の固定
- [x] P4 自力の仮説検証
- [x] P5 上位解法の調査
- [x] P6 上位解法の着眼点の再現
- [x] P7 最終評価・エラー分析
- [x] P8 知見の保存

## P0 — データと採点

65枚の16-bit X線 TIFF を積層した断片から、表面のインク領域を画素単位で予測する。公式採点は F0.5 で、適合率を重く評価する。Code Competition の出力は `Id,Predicted` の `submission.csv`。RLE は行優先・1始まり。 [公式評価](https://www.kaggle.com/competitions/vesuvius-challenge-ink-detection/overview) · [公式データ](https://www.kaggle.com/competitions/vesuvius-challenge-ink-detection/data)

Kaggle API の一覧で、学習断片1・2・3の69ファイルずつ、公開サンプル断片 a・b の66ファイルずつと提出雛形を確認した。公式データ340ファイル、37,024,697,203バイトを取得し、ファイル名・展開サイズを公式一覧と照合した。PyTorch から RTX 4090 の CUDA を認識することを確認した。公開テストのスライスは学習断片のコピーなので、提出形式と推論経路の再生に使う。

P0 の非公開 Notebook は、有効領域内の全画素を陽性とする。初回実行では旧マウントパスで `FileNotFoundError` が発生し、v2 で `/kaggle/input/competitions/vesuvius-challenge-ink-detection` に修正し、2026-12-13 14:54 JST の提出で採点された。定数予測の Public F0.5 は 0.113626、Private F0.5 は 0.128913。公開マスクを使ったローカル CSV と Notebook の公開データ実行時の CSV は SHA-256 が一致した（`7d6b3fbfad7d54c4cb0e6640fe06e476515c1c5d525ab8dac508268ca8624997`）。 [P0 Notebook](https://www.kaggle.com/code/shion5/kumite-vesuvius-099-p0)

## P1 — 仮説と EDA

| 仮説 | 事前に予想する結果 |
|---|---|
| 中央1枚から9枚に増やす | 単一層で弱い信号を補い、再現率が上がる |
| 9枚から17枚に広げる | 表面から遠い層の影響で適合率が下がる |
| 同じ9枚で入力部を浅い3D畳み込みにする | 深さ方向の隣接関係を使うことで F0.5 が上がる |

EDA は断片1・2の有効画素数、インク率、全65層の平均と標準偏差、有効画素を含むタイルのうち正例を含む割合を計測する。作業ディレクトリをコンペ直下にして `uv run python src/eda.py data outputs/eda.json` で再計算できる。公開サンプル用の定数予測は `uv run python src/probe.py replay data outputs/p0-submission.csv` で生成できる。提出用 Notebook は `uv run python src/probe.py notebook outputs/p0-notebook <owner>/<slug>` で生成できる。

| 断片 | 形状（高さ×幅） | 有効画素 | インク率 | 正例タイル / 有効タイル | 中央層の平均 ± 標準偏差 | 全層の平均の範囲 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 8,181×6,330 | 29,142,840 | 18.32% | 1,102 / 2,016（54.66%） | 24,419 ± 8,858 | 19,548–29,210 |
| 2 | 14,830×9,506 | 97,993,501 | 17.21% | 3,805 / 6,391（59.54%） | 26,566 ± 8,062 | 23,502–27,701 |

断片2は断片1より有効画素が約3.36倍多い。画素を一括集計すると大きい断片の影響が強くなるため、CV の選定には断片別スコアの単純平均を使う。両断片で層によって平均輝度が変動した。輝度の観測から検出性能への効果は判定せず、P4 で比較する。

全65層の数値は `outputs/eda.json` に保存した（SHA-256 `703f4583626712456a845a033ff087a0302fc58308d5d1c31393a7b70696241d`）。この EDA では断片3を読み込んでいない。

## P2 — 検証設計

- `fragment-v1` の fold 0 は1→2、fold 1 は2→1。タイル抽出前に断片を選択する。断片3のラベルは選定後の隔離採点まで開かない。
- 断片1・2の全 TIFF、`mask.png`、`inklabels.png` は、原本を開く前に配置・別名・同一ファイル参照を点検する。`source-sha256.json` に固定した断片ID・深さ・ファイル名別の SHA-256 で交換・置換を拒否し、断片内外の同一内容、欠落・余分な TIFF も拒否する。SHA-256 は公式一覧で名前と展開サイズを照合したダウンロード済み原本のローカル観測値。EDA と P3 以降の学習は同じ `cv_sources` の読み込み経路を使う。
- 断片3の TIFF と有効領域マスクの観測ハッシュは同じ manifest に固定した。断片3の教師画像は選定後の隔離評価まで開かず、SHA-256 の採取・照合もその時点に行う。隔離評価では公式配布物から教師画像の期待ハッシュを取得し、採点前に照合する。CV と EDA は断片1・2に限定する。
- タイル256、推論ストライド128。右端と下端は断片の形状に切り詰める。結合時は座標・形状と生の確率を検査し、重複位置を平均する。有効画素の未被覆と、有効領域を含む期待タイルの欠落はエラー。採点と RLE は空の有効領域を拒否する。閾値0.5、有効領域内の画素のみで断片ごとの F0.5 を計算する。比較は2断片の単純平均（`score_basis = "mean_fold"`）。P3 以降は fold 別の適合率・再現率・予測陽性率と、全検証画素の TP・FP・FN を合算した pooled F0.5 も記録する。
- 実行契約に分割・原本・実効設定を結び、`SourceSpec.files` にハッシュ manifest、Quality Gate 設定と使用ソースを含め、CV 公開と選定で保存 OOF を再採点する。最終 export は選定照合後に隔離評価し、保存・再ロード時の予測の一致を照合する。

## P3〜P8 — 実験契約

E00 は中央1枚の2D U-Net。seed 42、有効画素に限定した BCE、上記の分割と推論条件を固定する。E01 は中央9枚、E02 は E01 の17枚化、E03 は E01 の入力部の3D畳み込み化。選定は全候補の丸め前 `mean_fold` の最高値を求め、そこからの差が0.002以下の候補を集め、事前固定した単純さの優先順位で先頭を採用する。P3〜P4 は E00 → E01 → E02 → E03 の順。隔離断片と Kaggle Late のスコアは選定に使わない。P6 の追加候補を含む優先順位も、当該実験の実行前に固定する。P5 で上位解法2〜3件を調査し、P6 で選んだ着眼点1件を対照と比較する。P7 で選定済み構成の断片3を採点し、P8 で定量集計の証跡と知見を保存する。

P2 の再レビュー承認後に実行を開始した。P4 の候補順と設定は `p4-plan.json` に保存し、学習予約ごとにそのハッシュを封印する。全レシピで AdamW、学習率0.001、384更新、バッチ8、BF16 学習、同じタイルサンプリングと固定閾値0.5を使用する。必要なスライスは断片単位で照合・展開し、以降のタイル抽出は RAM 上で実行する。学習と CV の結果は `experiments.jsonl` に追記する。


## P5 — 上位解法の調査

- 1位チームの本人 writeup。3D CNN・3D U-Net・UNETR で深さの特徴を作り、深さ方向の最大値で2Dに集約して SegFormer に渡す。最終解は9モデルのアンサンブル。 [1位の writeup](https://www.kaggle.com/competitions/vesuvius-challenge-ink-detection/writeups/ryches-1st-place-solution)
- 3位チームの本人 writeup。ir-CSN の3Dエンコーダーを使い、深さ方向の平均プーリングから2Dの U-Net デコーダーへつなぐ。最終解で15モデルを統合した。 [3位の writeup](https://www.kaggle.com/competitions/vesuvius-challenge-ink-detection/writeups/wuyu-3rd-place-solution)
- 6位の本人 writeup。EfficientNet と SegFormer のアンサンブルで、推論に元画像と左右反転画像を使用した。P6 では E01 の推論確率を元画像と反転を戻した画像の等重み平均に置き換える。学習設定、閾値、分割を共有でき、推論変更一つの効果を測れるため採用した。 [6位の writeup](https://www.kaggle.com/competitions/vesuvius-challenge-ink-detection/writeups/chumajin-6th-place-solution)

P4 の保存 OOF を再採点して E01 を選んだ。P6 の候補は E01-p6、E04-p6 の順で固定し、`p6-plan.json` に候補・差分・P4 の選定証跡ハッシュを記録した。

## 結果と再実行

最終選定、断片別の評価、計算量、再実行コマンドは [レポート](report.md) に記録した。集計値は [分析マニフェスト](analysis-manifest.json) から再構築できる。

P3〜P8 のレビュー後に追加した事後監査、学習前検証、CV 診断は [レポート](report.md#p3p8-レビュー後の独立監査) に記録した。

P6 の通常の学習入口は、予約前に P4 の選定証跡と保存 OOF を照合する。P4 勝者を親 CV として固定し、E04 では P6 対照 run も親に追加する。両者の期待する実行契約を予約に渡し、契約が合わない場合は学習に進めない。

最終モデルの Kaggle Late は未採点で、現行契約の `external_evaluation` は `unavailable`。実験当時は送信承認で停止し、承認後のレビューでも再送信を行わない指定だったため、断片3の隔離評価と公開サンプル再生を代替とした。P0 の定数マスクは公式採点済み。
