# #086 BirdCLEF 2021 — Birdcall Identification

深さは Standard。短い鳥声録音で学習し、環境録音の各５秒に含まれる鳥種を予測する。作業ブランチは `codex/comp-086-birdclef-2021`、分岐元は `origin/main` の `4846dc9`。

## データと評価

- [公式データ](https://www.kaggle.com/competitions/birdclef-2021/data) のメタデータに短い録音62,874件、主ラベル397種がある。環境録音は COR・SSW に各10録音、各1,200窓。COR は `nocall` 839窓、複数種50窓。SSW はそれぞれ690窓、194窓。
- 短い録音の種別件数は8〜500件で、10件未満は３種。公開環境録音の注釈は COR が20種、SSW が28種で、共通する種はなかった。したがって場所別 CV は、鳴き声の出現率と種構成の両方が変わる条件での共通閾値を評価する。
- 種ごとのメタデータ先頭１録音、計397件を読み、すべて32 kHzであることを確認した。録音長の第１四分位・中央値・第３四分位は16.18秒、29.69秒、53.22秒。
- [公式評価](https://ceur-ws.org/Vol-2936/paper-123.pdf#page=3) は５秒窓ごとに鳥種集合の F1 を計算し、全窓で平均する。無検出を `nocall` として採点する。常時 `nocall` のローカル参照値は 1,529 ÷ 2,400 = 0.637083。
- 分割 `cor-ssw-v1` は COR と SSW の２ fold。短い録音だけで CNN を学習し、各 fold の閾値はもう一方の地点の教師で決める。短い録音と環境録音の音声ファイル SHA-256 を照合する。XC 番号と Kaggle 録音 ID は異なる名前空間で、同じ数字が１件ある。
- 公式 ZIP の応答ヘッダーは 42,066,441,820 バイト、ZIP のメンバー合計は 42,180,880,614 バイト。ZIP を D に、展開済み OGG と outputs を C に置く。WAV 全展開は行わず、作業ピークは120 GBを予算とする。
- 2026-12-03 JST に全窓 `nocall` のダミーを Late Submission し、Public 0.5467、Private 0.4799 を実測した。初回の Notebook は入力マウントのパスが固定で失敗した。修正したバージョン２で採点を確認した。[ダミー Notebook](https://www.kaggle.com/code/shion5/kumite-086-dummy)

## 事前仮説

| Run | E00 からの変更 | 期待する結果 |
|---|---|---|
| E00 | 主ラベル、小型 CNN | 32 kHz モノラルの５秒 log-mel、seed 42、BCE、AdamW を比較の基準にする |
| E01 | 副ラベル追加 | 複数種の窓で再現率が上がる |
| E02 | 学習時の合成ピンクノイズ | 背景音のある窓の頑健性が上がる |
| E03 | 同一録音の隣接窓と平均 | 連続する鳴き声の取りこぼしが減る |

閾値は 0.05 刻みで 0.05〜0.95。同点なら高い閾値を選ぶ。候補の優先順と F1 許容差 0.002 は `selection-plan.json` に固定する。学習はバッチ32、３エポック、学習率0.001。Kaggle への提出は CPU Notebook で `row_id,birds` を出力する。

## 再実行

下記は初回計測時のコマンド。再計測には独立した作業コピーを用意し、既存の実験ログ・選定記録・outputs は元の作業コピーに保存する。公式 ZIP を展開したディレクトリを `data/` に置き、候補計画をコミットしてからコンペディレクトリで実行する。P6 には再計測で生成した P4 選定記録を使う。事前仮説に従い、P4 の勝者が E00 の場合に進む。元の確定済み export の再作成には当時のソースを使う。

```powershell
$ErrorActionPreference = 'Stop'
function Invoke-086 {
    uv run python @args
    if ($LASTEXITCODE -ne 0) { throw "BirdCLEF command failed: $args" }
}
foreach ($path in 'experiments.jsonl', 'selection-p4.json', 'selection-final.json', 'outputs') {
    if (Test-Path -LiteralPath $path) { throw "Use a fresh reproduction directory: $path" }
}
New-Item -ItemType Directory -Path outputs/p0 | Out-Null
Invoke-086 src/export.py dummy outputs/p0/submit.ipynb
foreach ($run in 'E00', 'E01', 'E02', 'E03') {
    Invoke-086 src/train.py cv --run $run
}
Invoke-086 src/train.py select
Invoke-086 src/analyze.py E00 E01
Copy-Item outputs/selection-p4.json selection-p4.json
Invoke-086 src/finalize.py cv
Invoke-086 src/finalize.py select
Invoke-086 src/finalize.py export
Invoke-086 src/diagnose.py
```

Export は共通 Quality Gate で選定を再検証してから Notebook、重み、種コードを保存する。重みと種コードを同じ非公開 Kaggle Dataset に登録し、CPU・インターネット無効の Notebook に紐付ける。公開プレビューにはテスト音声がないため、公開サンプルと完全に一致した ID のときだけ `nocall` を返す。隠し採点では実音声から推論する。提出時の閾値は公開２地点の全窓から決める。

保存済み run で診断を再実行する場合はコンペディレクトリで `uv run python src/diagnose.py` を実行する。診断結果は `outputs/review-diagnostics.json` に保存する。

## 進捗

- [x] P0 ダミーの Late Submission で採点疎通
- [x] P0 公式音声の全量展開
- [x] P1 メタデータと公開注釈の EDA、仮説の固定
- [x] P2 全音声の重複監査と分割証跡の保存
- [x] P3–P4 実データで Baseline と３仮説を評価
- [x] P5 上位解法の調査
- [x] P6 地点補正の単独再現
- [x] P7 最終評価とエラー分析
- [x] P8 報告と知見の保存

最終採用は E00-final。行平均 F1 は公開環境録音の CV 0.637083、Kaggle Late Submission は Public 0.5422、Private 0.4535。比較とエラー分析は [report.md](report.md) に記録した。
