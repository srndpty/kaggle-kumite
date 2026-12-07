# #056 LLM - Detect AI Generated Text 振り返り

深さは Standard。指標は ROC AUC。学習表は公式2課題に絞った DAIGT v2 で、9,151 行、生成 3,771 行。分割 `prompt-v1` は課題の GroupKFold（2分割）。モデルはロジスティック回帰（`C=1`、liblinear、seed 56）に固定した。

## 結果

選定候補は E00、E01、E02。許容差 0.005 で、同点なら候補の先頭を採る。OOF AUC は E02 が 0.96844、E00 が 0.91786、E01 が 0.63571。勝者は E02。記録は `outputs/selection.json`。export は `outputs/exports/outputs/runs/final-056`。ダミーテスト3行の `submission.csv` は列 `id,generated` と `[0, 1]` を確認した。

| run | 変更 | OOF AUC |
|---|---|---|
| E00 | 文字 3–5 gram、課題分割 | 0.91786 |
| E01 | 表面統計4列 | 0.63571 |
| E02 | 凍結 distilgpt2 の平均 NLL | 0.96844 |
| E03 | E00 と同じ特徴、層化ランダム2分割 | 0.99988 |
| S00 | E00 の前に記号除去 | 0.89048 |

E03 は別計画の診断で、選定にも提出にも入れていない。S00 は E00 より 0.02738 低く、E02 を置き換えない。

クラウド実行の環境には Kaggle の認証が無く、Late Submission はその後ローカルで出した。手元にクラウドの run 成果物が無いので、distilgpt2 を固定ファイルから読む形に直して E00–E02 を r3 としてやり直した（途中の r2 は学習表ハッシュの改行が OS 依存だったため提出していない。経緯は [README](README.md)）。OOF AUC は E00-r3 0.91771、E01-r3 0.63571、E02-r3 0.96844 で、選定は E02-r3。

| 提出 | Public AUC | Private AUC |
|---|---|---|
| 定数 0.5 | 0.50000 | 0.50000 |
| F01 = E02-r3 | 0.67359 | 0.49414 |

課題分割の OOF 0.96844 は、隠れテストでは Public 0.67359、Private 0.49414 まで落ちた。Private は定数と同程度で、外部評価では NLL 1列は順位を付けられなかった。E00 と E03 は提出していないので、E03 の「Late との差は E00 より大きい」は未確認のまま。

## 自力の仮説で効いたこと・効かなかったこと

E01 の「表面統計は課題をまたいで文字 n-gram より残る」は外れた。fold AUC は 0.68002 と 0.62940。文字数や句読点率だけでは、課題が変わると順位がほとんど付かない。

E02 の「凍結した平均 NLL は課題をまたいで残る」は、公式2課題の CV の中では当たったが、隠れテストでは外れた（Private 0.49414）。CV の中では E00 との差は 0.05058 で、許容差より大きい。fold は 0.98242 と 0.97312。課題 0 の陰性平均確率は 0.0307、課題 1 は 0.1964 で、確率の位置はまだずれる。陽性は 0.8343 と 0.9168 まで離れているので、混ぜたときの落ち方は文字 n-gram より小さい。E00 は fold が 0.96116 と 0.95219 なのに全体は 0.91786 まで落ちる。課題 0 の陰性平均は 0.0752、課題 1 は 0.1768 で、課題内の順位は良くても課題をまたぐと比較できない。

E03 の前半は当たった。同じ文字特徴でもランダム分割は 0.99988 で、課題分割より 0.08202 高い。同じ本文が両側に割れると、文字 n-gram はほぼ解ける。

`runtime_sec` に入っている E02 の 0.009 秒はロジスティック回帰だけで、その前のトークン NLL は含まない。NLL は全行を1回計算し、本文ハッシュと revision `2290a62682d06624634c1f46a6ad5be0f47f38aa` を `data/nll-cache/` に残した。先頭 256 トークン、重みは更新していない。

## 上位解法から学び、再現したこと

E00–E03 のあとで、本人の writeup を3件読んだ。

- 1位（Nicholas Broad, Udbhav Bamba, Raja Biswas、2024-02-04）[Comprehensive 1st Place Write-Up](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/writeups/comprehensive-1st-place-write-up)。多様な生成文と Persuade 全15課題が主で、モデルは Mistral の LoRA、DeBERTa、Ghostbuster 系。副次的に、記号除去・空白正規化・小文字化の写しを別モデルにした。
- 2位（Guanshuo Xu）[2nd place solution with code and data](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/writeups/guanshuo-xu-2nd-place-solution-with-code-and-data)。SlimPajama から約50万組を作って DeBERTa を事前学習し、その後に学生文へ寄せた生成で適応した。TF-IDF を混ぜると Public は上がり Private は下がった、と書いている。最初の fine-tune は CV がほぼ完璧でも Public が不安定だった、という記述は E03 と課題分割の差に対応する。
- 3位（Yevhenii Maslov ほか、2024-02-05）[3rd place solution](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/writeups/nlp-team-3rd-place-solution)。公開 TF-IDF パイプラインと DeBERTa 12本。誤りが15個を超える文だけ綴りを直し、テストの確信度が高い行を疑似ラベルに使い、課題ごとの近傍距離で予測を 0.9–1.1 倍した。

再現した単独変更は、1位が書いた記号除去・空白正規化・小文字化だけ。S00 は E00 と同じ文字 3–5 gram、同じ課題分割、同じ回帰で、入力の正規化だけが違う。予想どおり AUC は下がった。この2課題には文字攻撃が無く、句読点の並びも n-gram の信号になっている。

## 上位解法との差分（試さなかった着眼点）

1位と2位の本体は、隠れテストと同じ課題を含む大量の生成文である。公式の説明では学習に無い課題が隠れテストになるので、コーパスの残り13課題は学習にも検証にも入れていない。実行時の生成もしていない。3位のテスト疑似ラベルと、課題ごとの近傍スケールは、採点用のテスト分布を使うので再現していない。DeBERTa や Mistral の学習もしていない。

## 既知の問題・未検証の事項

公式学習は 1,378 行で陽性は3行しか無く、課題ごとの AUC が定義できない。人間の文だけを足しても陽性は増えないので、公開済みの生成文を含む DAIGT v2 を、公式2課題の名前で切った。E01・E02・E03 の `code_version` には、成長していく `experiments.jsonl` の差分ハッシュが付く。ソースファイルは E00 を学習した `001f7be` のままである。S00 は `f167515`。r3 は `1920fe2`。

表面統計と NLL をランダム分割では学習していない。ランダム分割で採否がひっくり返るかは未計測。NLL は先頭 256 トークンの平均だけで、Ghostbuster のような分位点や複数モデルの比は見ていない。

CV と Private の差 0.474 の原因は切り分けていない。候補は、隠れテストの課題が学習の2課題と違うこと、隠れテストの生成文の出し方（モデルや文字の改変）が DAIGT v2 と違うこと、確率の位置が課題ごとにずれること（CV でも陰性平均は課題 0 で 0.0307、課題 1 で 0.1964）。どれも未検証。2位 writeup の「CV がほぼ完璧でも Public が不安定」という記述と同じ向きの観測ではある。

## 次のコンペに持ち越すこと

- 課題をまたぐ評価では、ランダム分割の文字 n-gram をモデル選定に使わない。証跡は [K011](../../knowledge/K011-group-split-vs-random-split.md)。
- 公式2課題の CV では、凍結した平均 NLL は文字 n-gram と表面統計より残った。しかし隠れテストの Private は 0.49414 で、課題分割の CV でも外部の課題・生成元への汎化は保証されなかった。カードは [K073](../../knowledge/K073-frozen-nll-across-prompts.md)。
- 表のハッシュは改行を固定して取る。`to_csv` の既定改行は OS で変わり、Windows で作った data_hash は Linux の採点環境で一致しない。
- Code Competition でモデルを名前で読むコードは、提出前にオフラインの固定ファイルへ置き換えて、実行環境でハッシュを照合する。
