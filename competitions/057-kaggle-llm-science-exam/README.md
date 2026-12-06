# #057 Kaggle LLM Science Exam

深さは Standard。科学の5択問題で、凍結した FLAN-T5-base に渡す検索本文が正解順位をどう変えるかを調べる。[公式評価仕様](https://www.kaggle.com/competitions/kaggle-llm-science-exam/overview/evaluation)

## 評価と事前登録

MAP@3 は正解が1〜3位なら順位の逆数、4〜5位なら0。提出は `id,prediction` に重複しない3文字。定数 Notebook の Late 採点は Public 0.375156、Private 0.356882。

公式公開テストは学習200問の解答列を外した鏡像。全行で ID・問題文・選択肢の一致を確認し、ローカル分割は200問を対象にする。公開テストは提出の疎通に使い、Kaggle 採点は別の隠しテストで行われる。鏡像以外の公開入力では重複グループを除外する。[公式データ仕様](https://www.kaggle.com/competitions/kaggle-llm-science-exam/data?select=test.csv)

`science-group-v1` は seed 42、問題文の完全一致と文字5-gram Jaccard 0.85 以上の連結成分で分割し、隔離40問と開発4 fold 各40問を固定する。凍結重み、最大512トークンのプロンプト、BM25 と OpenStax の索引を各比較で共有する。

| レシピ | 変更と事前仮説 |
|---|---|
| E00 | 本文なしで基準順位を得る |
| E01 | 問題文で検索した1チャンクを追加。関連本文がある問題で順位が上がる |
| E02 | 選択肢を検索クエリに追加。固有の用語から関連本文が見つかる |
| E03 | 取得数を3へ増やす。根拠がそろう一方、無関係な本文も増える |

開発全問の OOF MAP@3 で選定する。0.005 以内は表の上から優先する。P6 は P4 勝者と、同じ検索結果を選択肢の5循環配置で採点して平均する候補を比較し、同点幅内では対照を採用する。

## 再現

以下は PowerShell でリポジトリルートから実行する。準備済みの場合は入力マニフェストを保持し、再実行には新しい `--attempt` を使う。

```powershell
$c = 'competitions/057-kaggle-llm-science-exam'
$raw = 'D:/KaggleKumiteStorage/057-kaggle-llm-science-exam'
$env:PYTHONPATH = "$PWD/src"
uv run python "$c/src/prepare.py" --raw $raw
$attempt = 'r6'
foreach ($recipe in 'E00','E01','E02','E03') {
    uv run python "$c/src/experiment.py" cv --raw $raw --attempt $attempt --recipe $recipe
}
uv run python "$c/src/experiment.py" select --raw $raw --attempt $attempt
foreach ($recipe in 'S00','S01') {
    uv run python "$c/src/experiment.py" cv --stage p6 --raw $raw --attempt $attempt --recipe $recipe
}
uv run python "$c/src/experiment.py" select --stage p6 --raw $raw --attempt $attempt
uv run python "$c/src/experiment.py" export --stage p6 --raw $raw --attempt $attempt
```

固定原本の取得と運用は [report.md](report.md)、実測ログは [experiments.jsonl](experiments.jsonl) を参照。

### 原本の配置

`$raw` に公式 ZIP `kaggle-llm-science-exam.zip` を置く。Kaggle CLI の認証と Rules 承諾が必要。取得前に公式一覧の3 CSV のサイズ、取得後に ZIP 目録を照合する。

```powershell
uv run kaggle competitions files kaggle-llm-science-exam -v
uv run kaggle competitions download kaggle-llm-science-exam -p $raw
uv run python "$c/src/acquire.py" "$raw/corpus"
```

`$raw/model` には [固定版 FLAN-T5-base](https://huggingface.co/google/flan-t5-base/tree/1b3fc5a41feda76106352ffa24e8daced1d7c944) の `config.json`、`tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`、`model.safetensors` を置く。原本、コーパス、重みは D に保持し、分割・索引・OOF・export はコンペの無追跡 `outputs/` に置く。

`package.py` は export を再照合し、オフライン Notebook と非公開データセット用のファイルを作る。最後に Notebook の公開入力で生成された `submission.csv` を手元の export と照合し、採点にはカーネルバージョンを指定する。

```powershell
uv run python "$c/src/package.py" --attempt $attempt --owner '<Kaggleユーザー名>' --output "$c/outputs/kaggle-$attempt"
Push-Location "$c/outputs/kaggle-$attempt/dataset"
try { uv run kaggle datasets create -p . } finally { Pop-Location }
uv run kaggle kernels push -p "$c/outputs/kaggle-$attempt/kernel"
```

Kaggle はアップロードした ZIP を多数のファイルとしてマウントする。生成された起動コードは各マウント資産を F00 の指紋で確認してから、封印済みの推論入口を呼び出す。既存データセットを使って Notebook だけを再作成する場合は `package.py --kernel-only`、CPU 実行には `--cpu` を使う。

## 実験結果

P4 は検索なしの E00-r5、P6 は選択肢を循環させない S00-r5 を採用した。採用構成の OOF MAP@3 は **0.56667**、隔離40問は **0.51667**。Kaggle の Late 採点は Public **0.505617**、Private **0.478013**。設定別の結果、再採点、エラー分析は [report.md](report.md) に記録した。
