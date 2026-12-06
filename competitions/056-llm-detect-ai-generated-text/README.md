# #056 LLM - Detect AI Generated Text

深さは Standard。課題をまたいだとき、文字 n-gram と表面統計と凍結した言語モデルの平均 NLL のどれが残るかを見る。作業ブランチは `codex/comp-056-llm-detect-ai-generated-text`。分岐元は `origin/main` の `6717c19`（計画作成時の `d52b8a3` の子孫。その後に #057 などが main へ入ったため、その SHA 自体からは切っていない）。

## データと採点

小論文が人間か生成文かを確率で予測する。指標は ROC AUC。提出は `id,generated`。[公式概要](https://www.kaggle.com/competitions/llm-detect-ai-generated-text)

このコンペは Code Competition である。配布の `test_essays.csv` は3行のダミーで、採点時に約9,000行のテストへ差し替わる。ファイルの直接提出では採点されない。Notebook はインターネット無効の CPU で、`/kaggle/working/submission.csv` を書く。

公式3ファイルは、Kaggle API の掲載サイズ（`train_essays.csv` 4,399,547 バイト、`train_prompts.csv` 26,761 バイト、`test_essays.csv` 90 バイト）と一致する公開コピーを使った。ハッシュは [data-manifest.json](data-manifest.json)。この環境には Kaggle の認証が無く、API からは再取得していない。

公式学習データは 1,378 行、生成ラベルは 3 行（課題 0 が 1 行、課題 1 が 2 行）。課題は2つで、Car-free cities と Does the electoral college work? である。本文長の平均は 3,169 文字。課題あたり1〜2件の陽性では、1件の当たり外れで AUC が跳ぶ。人間のエッセイだけを足しても陽性は3件のままなので、公開済みの生成文を含む [DAIGT v2 の Hugging Face 版](https://huggingface.co/datasets/Yunij/kaggle-comp-daigt) `8460dd337298f84efc22339f6da7f3c0137e5fbb` を使う。実行時に LLM へ新しい文章は作らせない。

公式の説明では、学習に無い残りの課題が隠れテストになる。コーパス15課題のうち、公式学習にある2課題だけを残した。9,151 行、うち生成 3,771 行。本文の完全一致は無く、ラベルの食い違いも無い。公式 1,378 行の本文はすべて含まれる。他の13課題は学習にも検証にも入れない。

## 検証分割

`prompt-v1` は課題番号の GroupKFold。課題が2つなので2分割で、各検証 fold はその課題の全行である。`random-v1` は seed 56 の層化2分割で、課題をまたいで行を混ぜる。診断用であり、選定候補に入れない。

リークとして見るものは、同じ課題の語がランダム分割で検証側に入ること、公式本文とコーパスの重複、課題文そのものを特徴にすること、隠れテストの課題を学習に入れること、Public LB で候補を選ぶこと。文字 n-gram と表面統計は学習 fold の本文だけで作る。NLL はラベルを見ない distilgpt2（revision `2290a62682d06624634c1f46a6ad5be0f47f38aa`）の先頭 256 トークンで、重みは更新しない。

## 事前仮説

モデルはロジスティック回帰（`C=1`、liblinear、seed 56）に固定する。選定候補は E00、E01、E02。AUC の実質同点は 0.005 で、同点なら候補の先頭を採る。計画は学習前の [selection-plan.json](selection-plan.json)。E03 は [selection-plan-random.json](selection-plan-random.json)。

| run | E00 からの変更 | 事前の予想 |
|---|---|---|
| E00 | 文字 3–5 gram | 課題を分けた基準 |
| E01 | 文字数、文長のばらつき、タイプトークン比、句読点率 | 語そのものより課題をまたいで残り、E00 より AUC が上がる |
| E02 | 凍結 distilgpt2 のトークン平均 NLL を1列にする | 単語の同一性より課題をまたいで残り、E00 より AUC が上がる |
| E03 | E00 と同じ特徴で分割だけを層化2分割にする | AUC は E00 より高く、後の Late との差も E00 より大きい |

## 進捗

- [ ] P0. 公式 Late Submission の採点疎通
- [ ] P1–P2. EDA と固定分割
- [ ] P3–P4. Baseline と単独変更
- [ ] P5–P6. 上位解法の調査と、E00 に対する単独の再現
- [ ] P7–P8. 最終提出と知見の記録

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
```
