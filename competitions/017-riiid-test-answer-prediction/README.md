# #017 Riiid Answer Correctness Prediction

深さは **Standard**。問題への次の回答が正解する確率を予測し、ラベルが配信される前後で利用できる履歴を比較する。[公式データ・逐次 API](https://www.kaggle.com/competitions/riiid-test-answer-prediction/data)

## 評価設計と事前登録

固定分割 user-replay-v1 は seed 42 の 64 bit ハッシュでユーザーの20%を隔離し、開発を3 fold に分ける。各ユーザーは最初のコンテナから採点する。同じユーザーの連続する task_container_id を一括予測し、次のコンテナの前にのみ正誤を反映する。講義は観測履歴には入れ、学習ラベルと提出行から外す。ユーザーをまたぐ時刻の比較は行わない。

ローカル再生でユーザー間の状態は独立しているため、最大1,000ユーザー・1ユーザーにつき1コンテナのバッチを再生した場合と同じ特徴を、ユーザーごとに計算する。バッチ経路との一致を回帰テストで確認する。

CPU LightGBM は seed 42、300ラウンド、学習率0.05、31葉。履歴を全イベントで作ってから、適格な学習質問を元行IDの固定ハッシュ順で最大500万件抽出する。問題 ID と part はカテゴリ特徴。後続コンテナを使った補完は行わない。

| Run | 変更 | 仮説 |
|---|---|---|
| E00 | 問題 ID・part・タグ数・前コンテナ所要時間と解説有無 | 問題属性と直前の観測で識別できる |
| E01 | 過去質問数・講義数・間隔を追加 | 行動履歴が識別に寄与する |
| E02 | 配信済みのユーザー別累積正答率と件数を追加 | 正誤観測が蓄積すると改善する |
| E03 | ユーザー×part の正答率と件数を追加 | 同じ part の履歴がある質問で改善する |

P4 は全質問の OOF ROC AUC、許容差 0.0005、優先順 E00 → E01 → E02 → E03。P5 は P4 確定後に行う。P6 は P4 採用構成と、直近20質問の配信済み正答率・件数を追加した候補を比較し、同点幅内では対照を優先する。

## 再現

~~~powershell
$comp = 'competitions/017-riiid-test-answer-prediction'
$archive = 'D:/KaggleKumiteStorage/017-riiid-test-answer-prediction/riiid-test-answer-prediction.zip'
uv run python "$comp/src/prepare.py" $archive
foreach ($run in 'E00','E01','E02','E03') {
    uv run python "$comp/src/experiment.py" cv --run $run --archive $archive
    if ($LASTEXITCODE) { throw "$run failed" }
}
uv run python "$comp/src/experiment.py" select --archive $archive
~~~

P4 採用 ID を p6-parent.txt に固定し、CV と select に --stage p6 を付けて S00、S01、select の順に実行する。export --stage p6 --run F00 で隔離評価、全学習ユーザーを対象とした再適合、保存モデルの公式サンプル再生を行う。

公式逐次 API 用の入口は `notebooks/predict.py`。F00 の出力ディレクトリを引数に指定し、`src/replay.py` の状態更新で公式バッチを処理する。現行 Kaggle Notebook では添付 API のネイティブ拡張を読み込めず、保存モデルの実地確認には公式サンプル再生を使う。

固定分割と実験時の準備 manifest は `outputs/fixed-split` に保管した。現行コードで再生成する場合は、特徴量 Parquet の指紋を実験時の `preparation-manifest.json` と照合できる。[実験結果](report.md)

レビュー後の準備形式は実行環境と最後のコンテナ ID を含む。履歴上の F00 は実験時の証跡とともに保管し、現行の Notebook 入口で同じモデルを再生するファイルと照合証跡を `outputs/review-serving` に置いた。
