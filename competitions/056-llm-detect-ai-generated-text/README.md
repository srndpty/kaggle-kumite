# #056 LLM - Detect AI Generated Text

深さは Standard。課題をまたいだとき、文字 n-gram と表面統計と凍結した言語モデルの平均 NLL のどれが残るかを見る。作業ブランチは `codex/comp-056-llm-detect-ai-generated-text`。分岐元は `origin/main` の `6717c19`（計画作成時の `d52b8a3` の子孫。その後に #057 などが main へ入ったため、その SHA 自体からは切っていない）。

## データと採点

小論文が人間か生成文かを確率で予測する。指標は ROC AUC。提出は `id,generated`。[公式概要](https://www.kaggle.com/competitions/llm-detect-ai-generated-text)

このコンペは Code Competition である。配布の `test_essays.csv` は3行のダミーで、採点時に約9,000行のテストへ差し替わる。ファイルの直接提出では採点されない。Notebook はインターネット無効の CPU で、`/kaggle/working/submission.csv` を書く。

公式3ファイルは、Kaggle API の掲載サイズ（`train_essays.csv` 4,399,547 バイト、`train_prompts.csv` 26,761 バイト、`test_essays.csv` 90 バイト）と一致する公開コピーを使った。ハッシュは [data-manifest.json](data-manifest.json)。E00–E03 と S00 を実行したクラウド環境には Kaggle の認証が無かった。その後、認証のあるローカル環境で `dev download 056` から取り直した3ファイルは、manifest の SHA-256 と一致した。

公式学習データは 1,378 行、生成ラベルは 3 行（課題 0 が 1 行、課題 1 が 2 行）。課題は2つで、Car-free cities と Does the electoral college work? である。本文長の平均は 3,169 文字。課題あたり1〜2件の陽性では、1件の当たり外れで AUC が跳ぶ。人間のエッセイだけを足しても陽性は3件のままなので、公開済みの生成文を含む [DAIGT v2 の Hugging Face 版](https://huggingface.co/datasets/Yunij/kaggle-comp-daigt) `8460dd337298f84efc22339f6da7f3c0137e5fbb` を使う。実行時に LLM へ新しい文章は作らせない。

公式の説明では、学習に無い残りの課題が隠れテストになる。コーパス15課題のうち、公式学習にある2課題だけを残した。9,151 行、うち生成 3,771 行。本文の完全一致は無く、ラベルの食い違いも無い。公式 1,378 行の本文はすべて含まれる。他の13課題は学習にも検証にも入れない。

## 検証分割

`prompt-v1` は課題番号の GroupKFold。課題が2つなので2分割で、各検証 fold はその課題の全行である。`random-v1` は seed 56 の層化2分割で、課題をまたいで行を混ぜる。診断用であり、選定候補に入れない。

リークとして見るものは、同じ課題の語がランダム分割で検証側に入ること、公式本文とコーパスの重複、課題文そのものを特徴にすること、隠れテストの課題を学習に入れること、Public LB で候補を選ぶこと。文字 n-gram と表面統計は学習 fold の本文だけで作る。NLL はラベルを見ない distilgpt2（revision `2290a62682d06624634c1f46a6ad5be0f47f38aa`）の先頭 256 トークンで、重みは更新しない。

## 事前仮説

モデルはロジスティック回帰（`C=1`、liblinear、seed 56）に固定する。選定候補は E00、E01、E02。AUC の実質同点は 0.005 で、同点なら候補の先頭を採る。計画は学習前の [selection-plan.json](selection-plan.json)。E03 は [selection-plan-random.json](selection-plan-random.json)。

| run | E00 からの変更 | 事前の予想 | 課題分割の OOF AUC |
|---|---|---|---|
| E00 | 文字 3–5 gram | 課題を分けた基準 | 0.91786 |
| E01 | 文字数、文長のばらつき、タイプトークン比、句読点率 | 語そのものより課題をまたいで残り、E00 より AUC が上がる | 0.63571 |
| E02 | 凍結 distilgpt2 のトークン平均 NLL を1列にする | 単語の同一性より課題をまたいで残り、E00 より AUC が上がる | 0.96844 |
| E03 | E00 と同じ特徴で分割だけを層化2分割にする | AUC は E00 より高く、後の Late との差も E00 より大きい | 0.99988（random-v1。選定外） |
| S00 | 学習前に記号を除き空白を正規化する | 文字攻撃が無いこのデータでは E00 より残らない | 0.89048 |

E00 の fold AUC は 0.96116 と 0.95219 で、全体の 0.91786 より高い。課題 0 の陰性平均確率は 0.0752、課題 1 は 0.1768 で、確率の位置が課題間でずれ、混ぜると順位が落ちる。E02 の fold は 0.98242 と 0.97312。表面統計はどちらの課題でも 0.68 を下回った。ランダム分割の文字 n-gram は 0.99988 で、課題分割より 0.08202 高い。この段落を書いた時点では Late Submission は未計測だった。Late は後述の「診断提出」の節にある。

選定は E00、E01、E02 だけ。許容差 0.005 で先頭を採る規則により、勝者は E02。記録は `outputs/selection.json`。E02 の `runtime_sec` はロジスティック回帰の 0.009 秒で、その前に行ったトークン NLL の計算は含まない。NLL は `data/nll-cache/` に本文ハッシュと revision を付けて保存した。

## P6 の事前仮説

上位解法は E00–E03 の学習後に読んだ。再現するのは、1位 writeup が書いた「記号除去、空白の正規化、小文字化」だけである。モデル、文字 3–5 gram、課題分割は E00 のまま。予想は、この2課題には文字攻撃が無く、句読点の並びも n-gram に入るので、S00 の AUC は E00 より下がる。計画は [selection-plan-p6.json](selection-plan-p6.json)。E00–E02 の計画には入れない。実測は 0.89048 で、E00 より 0.02738 低い。E02 は置き換えない。

## ローカルでの再実行と提出（r2・r3、F01）

クラウドの run 成果物（`outputs/`）は手元に無く、Quality Gate の選定・export を通せない。また選定 Notebook は `distilgpt2` を名前で読むので、インターネット無効の採点環境で落ちる。そこで次のように直してから、E00–E02 を別の run_id でやり直した。

- distilgpt2 は `huggingface.co/distilbert/distilgpt2` の同じ revision から取り、推論に使う7ファイルの SHA-256 を `features.py` に固定した。NLL はそのディレクトリから読み、読む前にハッシュを照合する
- 公開コーパスの parquet（`external/train-00000-of-00001.parquet`）はハッシュが manifest と一致した。公式2課題の CSV は改行を LF にして書き出すと manifest と同じバイト列になった
- 提出 Notebook の入力は、重みとこの CSV を入れた非公開 Dataset `shion5/kumite-056-assets`（`src/assets.py` が組む）だけにした。`thedrcat/daigt-v2-train-dataset` は使わない。Notebook は全量学習の前に、学習表のハッシュが CV の data_hash と一致することを確かめる

r2（[selection-plan-r2.json](selection-plan-r2.json)）の OOF AUC は E00-r2 0.91771、E01-r2 0.63571、E02-r2 0.96844 で、勝者は E02-r2。ただし `table_sha256` が `to_csv` の既定改行（`os.linesep`）を使っていたため、Windows の data_hash（`0da8b4…`）が Linux（`04b335…`）と違った。export F00 の Notebook は Kaggle 上でこの照合に止まり、提出していない。改行を LF に固定し、計画 [selection-plan-r3.json](selection-plan-r3.json) を commit してから r3 をやり直した。

| run | OOF AUC | クラウド実行の値 |
|---|---|---|
| E00-r3 | 0.91771 | E00 0.91786 |
| E01-r3 | 0.63571 | E01 0.63571 |
| E02-r3 | 0.96844 | E02 0.96844 |

r3 の data_hash はクラウド実行と同じ `04b335…`。E00 だけ 0.00015 違う原因は調べていない（TF-IDF の実装や浮動小数の環境差が候補）。選定は E02-r3 で、元の計画と同じ結論になった。

export F01 を Kaggle の CPU Notebook（`shion5/kumite-daigt-f01` v1）で実行した。学習側 9,151 行の NLL に約 70 分かかった。ダミーテスト3行の予測は、ローカルの export と相対差 1e-5 程度で一致した。

| 提出 | Public AUC | Private AUC |
|---|---|---|
| P0 定数 0.5（`shion5/kumite-daigt-p0` v2） | 0.50000 | 0.50000 |
| F01 = E02-r3（凍結 NLL 1列のロジスティック回帰） | 0.67359 | 0.49414 |

課題分割の OOF 0.96844 に対し、Private は 0.49414 で定数と同程度だった。公式学習の2課題の中で課題をまたいでも残った NLL は、隠れテストでは順位を付けられなかった。原因は切り分けていない。

## 診断提出（E00-d1、事前に記録）

F01 の崩れが NLL に固有か、学習データの作り方（公式2課題に絞った DAIGT v2）に共通かを見るため、E00 と同じ文字 3–5 gram の全量学習を Late で採点する。選定は E02-r3 のまま変えず、この結果をモデル選定には使わない。計画は [selection-plan-diagnostic.json](selection-plan-diagnostic.json)。Quality Gate の計画ハッシュを合わせるため、E00 と同じ構成を `E00-d1` として学習し直す。

E03 は分割だけが E00 と違い、全量学習のモデルは同じなので、別には提出しない。この1本の Late を E03 にも使う。そのため E03 の「Late との差は E00 より大きい」は、CV の差 0.08202 の分だけ必ず成り立つ。予想としての意味は無く、ランダム分割の CV がどれだけ楽観的かの大きさとして記録する。

- 予想: E00-d1 の Private は F01 の 0.49414 より高く、0.6 以上。トークン NLL は文字の改変や生成元の違いで全体の水準ごと動くが、文字 n-gram は一部が壊れても残りで順位が付く、と考える
- 読み方: Private が 0.6 以上なら、崩れは NLL に固有の要因が大きい。0.6 未満なら、学習データの作り方に共通の要因が大きい

結果（計画の commit `8c5eee8` の後に学習・提出）。E00-d1 の OOF AUC は 0.91771 で、E00-r3 と同じ。export F02 を Kaggle の CPU Notebook（`shion5/kumite-daigt-f02` v1）で実行し、ダミーテスト3行の予測はローカルの export と 1e-12 程度で一致した。

| 提出 | 課題分割の OOF AUC | Public AUC | Private AUC | OOF − Private |
|---|---|---|---|---|
| F01 = E02-r3（凍結 NLL） | 0.96844 | 0.67359 | 0.49414 | 0.47430 |
| F02 = E00-d1（文字 3–5 gram） | 0.91771 | 0.75656 | 0.63741 | 0.28030 |
| （E03 はランダム分割の CV 0.99988。全量学習は F02 と同じ） | — | 0.75656 | 0.63741 | 0.36247 |

予想は当たった。文字 n-gram の Private は 0.63741 で、NLL より 0.14327 高い。Private の落ち幅は NLL のほうが大きかった。ただし文字 n-gram も CV から 0.28 落ちた。上の「読み方」は事前に書いたまま残すが、これは2つの特徴の外部性能の比較で、原因を識別するものではない（同じ分布シフトでも特徴ごとに受ける影響は違う）。原因は特定していない。課題分割の CV で付いた順位（NLL > 文字 n-gram、差 0.05073）は、Private で逆転した。選定は事前の規則どおり E02-r3 のまま変えない。

## レビュー対応と監査

レビューの指摘を受けて、次を足した。既存の run・選定・Late スコアは変えていない。

- NLL キャッシュは生成契約（固定7ファイルのハッシュ、revision、最大長、バッチ、生成コードのソースのハッシュ、Python・NumPy・torch・transformers の版）と値の SHA-256 を持ち、契約が一致して値だけ違えば例外にする。負値と非有限値も拒否する。書き込みは一時ファイルからの置き換え。キャッシュの有無にかかわらず、先に重みを照合する。旧形式のキャッシュは使わない
- distilgpt2 は固定7ファイルだけを一時ディレクトリに写して照合し、safetensors を指定して読む。重みの過不足と、出力層と入力埋め込みの共有を確かめる
- NLL の run は、使ったキャッシュの記録（値のハッシュ、計算時間、キャッシュヒット）を成果物 `nll-cache.json` に残す。NLL の計算は予約の中に移した
- 学習表を組むときに、公式1,378行のラベルと課題番号をコーパスと照合し、同じ本文が複数の課題に割り当てられていれば例外にする。CV の入口で学習3ファイルを `data-manifest.json` と照合し、manifest を SourceSpec に入れた
- export は学習済みの状態を `model.joblib` に保存し、提出 CSV の id と順序をテストと照合したうえで、保存した状態から予測し直して一致を確かめる

このためソースが変わり、r3・d1 の CV 証跡と現在のコードは一致しない。F01・F02 を同じ証跡から export し直すことはできない。やり直すなら新しい run_id で学習する。

監査は [src/audit.py](src/audit.py) で行い、結果は [audit.json](audit.json) にある。

- 公式1,378行は、本文・ラベル・課題番号ともコーパスと一致した。コーパス内に、課題やラベルが食い違う重複本文は無い。学習表のハッシュは `04b335…` のまま
- 学習側 NLL を3通りで比べた。E02-r3 が使ったキャッシュ、F01 の Kaggle Notebook が固定重みから新規に計算した値、現在のコードでローカルの固定重みから作り直した値（2,439 秒）である。作り直した値は E02-r3 のキャッシュとバイト列まで一致した。Kaggle の値との最大絶対差は 2.3e-6 で、同じ CV の OOF AUC は3つとも 0.96844
- F01・F02 の Kaggle 出力の提出 CSV は、確定済み export の CSV と id・順序が一致し、予測の最大絶対差は 6.2e-13 と 1.0e-12

S00 は学習時に E00 の成果物と実行契約を依存として照合していない。元の E00 の成果物は手元に無いので、照合をさかのぼって行ったことにはしない（[report.md](report.md)）。

## 進捗

- [x] P0. 定数 0.5 の Notebook で採点できた（Public / Private とも 0.50000）。最初の版は `/kaggle/input/llm-detect-ai-generated-text/` を直接開いて落ちたので、`/kaggle/input` 以下から `test_essays.csv` を探す形に直した
- [x] P1–P2. EDA と固定分割
- [x] P3–P4. Baseline と単独変更
- [x] P5–P6. 上位解法の調査と、E00 に対する単独の再現。詳細は [report.md](report.md)
- [x] P7. F01（E02-r3）の Late は Public 0.67359、Private 0.49414。選定外の診断 F02（E00-d1、文字 n-gram）は Public 0.75656、Private 0.63741
- [x] P8. 知見の記録。 [K011](../../knowledge/K011-group-split-vs-random-split.md) と [K073](../../knowledge/K073-frozen-nll-across-prompts.md)

## 容量

公式 CSV は約 4.2 MB。公開コーパスの parquet は 134,227,572 バイト、公式2課題へ絞った CSV は 23,853,260 バイト。distilgpt2 の重みは数百 MB。原本・作業コピー・NLL キャッシュ・run 成果物を合わせてピーク 15 GB を予定し、100 GB にも 500 GB の上限にも届かない。作業ファイルはコンペの `data/`（git 管理外）に置く。完了後に残すのは分割の定義、OOF、採用した線形モデル、選定記録、提出 ID。コーパスの展開とモデルキャッシュは、上のハッシュを残したうえで消せる。

## 再実行

リポジトリのルートで実行する。`data/` に公式3ファイルと `external/daigt-v2-official-prompts.csv` がある状態から始める。各計画は対応する学習の前に commit してある。

```powershell
uv run python competitions/056-llm-detect-ai-generated-text/src/train.py E00
uv run python competitions/056-llm-detect-ai-generated-text/src/train.py E01
uv run python competitions/056-llm-detect-ai-generated-text/src/train.py E02
uv run python competitions/056-llm-detect-ai-generated-text/src/train.py E03
uv run python competitions/056-llm-detect-ai-generated-text/src/export.py select competitions/056-llm-detect-ai-generated-text/outputs/selection.json --plan competitions/056-llm-detect-ai-generated-text/selection-plan.json
uv run python competitions/056-llm-detect-ai-generated-text/src/train_p6.py
```

提出までの再実行。`data/distilgpt2/` に固定 revision の7ファイルがある状態から始める。

```powershell
$c = "competitions/056-llm-detect-ai-generated-text"
uv run python $c/src/train.py E00-r3
uv run python $c/src/train.py E01-r3
uv run python $c/src/train.py E02-r3
uv run python $c/src/export.py select $c/outputs/selection-r3.json --plan $c/selection-plan-r3.json
uv run python $c/src/export.py export $c/outputs/selection-r3.json --plan $c/selection-plan-r3.json --owner shion5 --export-id F01
cd $c/src; uv run python assets.py --owner shion5 --output ../outputs/kaggle-assets; cd ../../..
uv run kaggle datasets create -p (Resolve-Path $c/outputs/kaggle-assets).Path
```

Notebook は `outputs/exports/outputs/runs/F01` の `submit.ipynb` と `kernel-metadata.json` を別ディレクトリに写して `kaggle kernels push` し、`kaggle competitions submit -k shion5/kumite-daigt-f01 -v 1 -f submission.csv` で提出した。
