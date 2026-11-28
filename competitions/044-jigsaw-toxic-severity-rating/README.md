# #044 Jigsaw Rate Severity of Toxic Comments

深さは **Standard**。コメントごとの有害度スコアで、注釈者が比較した２文の順序を再現する。公式の Average Agreement with Annotators は、順位が一致した注釈行の割合。同点は０点。 [公式評価](https://www.kaggle.com/competitions/jigsaw-toxic-severity-rating/overview/evaluation)

専用ブランチは `codex/comp-044-jigsaw-toxic-severity-rating`。PR #56 を含む `origin/main`（`9b136bb`）から作成した。

## P0–P2　採点と固定分割

- 公式配布一覧の必要３ファイルは計 28,845,412 バイト。空き約245 GBで取得した。公式ルールに従い、配布済みの比較注釈だけを教師に使う。新規の手作業ラベル、追加公開された `leaderboard.csv`、外部データは入力に含めない。CPU・インターネット無効の Notebook で `submission.csv` を生成する。 [公式ルール](https://www.kaggle.com/competitions/jigsaw-toxic-severity-rating/rules) · [データ仕様](https://www.kaggle.com/competitions/jigsaw-toxic-severity-rating/data)
- 固定 seed 42 のダミー Notebook v1 は Late Public 0.41493、Private 0.48417。
- 比較30,108行、正規化後14,219コメント、比較行の端点として複数回現れたコメント14,110件。複数注釈のある無向ペア10,000組、うち順序が対立するペア5,302組。同一文ペア０行。753注釈者の担当件数は最小１、中央値24、最大248。
- NFKC、casefold、空白正規化でコメントキーを作った。4,111連結成分（最大139行）をペア数優先で貪欲に３分割し、seed 42（`comment-component-v1`）で各10,036行を検証する。未知の注釈者への一般化は未検証。
- 公開プレビュー7,537行の全行（正規化後7,529種類）が比較ファイルとコメントを共有する。CV は未見コメントの評価で、公式評価とはコメント共有の条件が異なり得る。隠し評価のコメント共有率は未検証。

## P3–P4　事前登録

E00 は学習内ユニーク本文の単語１〜２ gram TF-IDF（min_df=2、最大100,000特徴）と L2 ロジスティック回帰（C=1、liblinear、最大1,000反復、seed 42）。less 側０、more 側１で学習し、決定スコアを提出する。

| Run | 変更 | 仮説 |
|---|---|---|
| E01 | ペア差分と符号反転を使い、切片なしで学習 | 順序の直接学習が一致率を上げる |
| E02 | 文字３〜５ gram TF-IDF を追加 | 表記や綴りの変化を捉える |
| E03 | 学習データ内の注釈者件数の逆数で両端を重みづけ | 注釈者ごとの担当件数の偏りを弱める |

最良スコアの0.002以内で E00、E01、E02、E03、P6候補の順に採用する。

P4 の OOF は E00 0.649329、E01 0.652385、E02 0.646008、E03 0.639431。比較順の直接学習が３ fold すべてで改善した。文字特徴の追加と注釈者の逆頻度重みは全体スコアを下げた。

## P5–P6　上位解法と候補計画

- ２位 Rayden Xu は過去コンペのラベルから連続ターゲットを作り、RoBERTa の回帰を学習した。 [本人の解説](https://www.kaggle.com/competitions/jigsaw-toxic-severity-rating/writeups/raydenx-toxic-solution-and-review-2nd-place)
- 11位の解法は、配布比較からコメントごとの有害側選択率を算出し、TF-IDF 回帰や Detoxify などと組み合わせた。 [本人の解説](https://www.kaggle.com/competitions/jigsaw-toxic-severity-rating/writeups/bloom-into-you-simplest-gold-medal-11th-solution-r)
- 26位 Bertrand P は pointwise、pairwise、listwise の損失で学習したモデルを組み合わせた。 [本人の解説](https://www.kaggle.com/competitions/jigsaw-toxic-severity-rating/writeups/bertrand-p-learning-to-rank-26)

E04 は11位の着眼点を E00 で検証する。各コメントの学習内出現回数の逆数を端点の重みとし、平均１に正規化する。これはコメントごとの有害側選択率をソフトラベルとする等重みのロジスティック損失に相当する。この変更で、同じコメントの繰り返し出現による影響が弱まると予想する。候補と採用順は `selection-plan-final.json` に固定した。

## 最終評価

採用モデルは E01-final。OOF 順位一致率 0.652385、Late Public 0.66724、Private 0.72316。比較順の直接学習は E00 より内部 CV と Private で改善し、Public では低下した。 [実験レポート](report.md)

## 再現手順

公式 CSV ３点をコンペの `data/` 直下に配置し、リポジトリルートで実行する。個別ダウンロードで ZIP 実体が CSV 名で保存された場合は展開する。`-repro` の候補は同梱の実験ログで未使用。実行済みの作業コピーで再実行するときは、`trial_for()` に新しい接尾辞を登録し、候補計画・比較対象・選定記録名・export ID を更新する。

```powershell
$d = 'competitions/044-jigsaw-toxic-severity-rating'
$owner = 'Kaggle のユーザー名'
$plan = "$d/selection-plan-repro.json"
$receipt = "$d/outputs/selection-repro.json"
uv run python "$d/src/train.py" cv --plan $plan
if ($LASTEXITCODE) { throw '学習に失敗' }
uv run python "$d/src/compare.py" E00-repro E01-repro E02-repro E03-repro E04-repro
if ($LASTEXITCODE) { throw '比較に失敗' }
uv run python "$d/src/train.py" select --plan $plan --receipt $receipt
if ($LASTEXITCODE) { throw '選定に失敗' }
uv run python "$d/src/train.py" export --plan $plan --receipt $receipt --owner $owner --export-id repro
if ($LASTEXITCODE) { throw 'Notebook export に失敗' }
```

export の出力先は `outputs/exports/outputs/runs/repro`。このディレクトリを `kaggle kernels push -p` で登録し、実行完了後にその版を `kaggle competitions submit jigsaw-toxic-severity-rating -k <owner>/kumite-jigsaw-severity-repro -v <version> -f submission.csv -m <message>` で採点する。
