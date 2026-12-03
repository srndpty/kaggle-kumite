# #088 BirdCLEF+ 2026

深さは Standard。短い録音の録音単位教師と環境録音の５秒窓教師を比較する。作業ブランチは `codex/comp-088-birdclef-2026`。分岐元は `origin/main` の `d7e0a76`。

## データと評価

- 公式 ZIP の配布ヘッダーは16,073,652,829バイト、ZIP 目録上の全展開サイズは16,139,445,512バイト。D の `D:\KaggleKumiteStorage\088-birdclef-2026` に保管する。展開物と成果物は C。容量予算は ZIP・展開・作業成果物に各25 GB、計75 GB。
- 公式メタデータに短い録音35,549件、206クラス。提出は234列で、28クラスに短い録音の主ラベルがない。環境録音66本の注釈1,478行は、同一ラベルの739窓が２行ずつ。完全一致をまとめ、競合を拒否する。
- 窓の macro ROC-AUC。正例か負例がないクラスは採点対象から外し、採点クラス数を出す。サイト・日付と同一音声で結んだ録音グループの３分割を固定する。
- 公式 [データ](https://www.kaggle.com/competitions/birdclef-2026/data) と [採点・提出要件](https://www.kaggle.com/competitions/birdclef-2026/overview/evaluation)。

## 事前計画

| Run | 変更 | 期待する結果 |
|---|---|---|
| E00 | 短い録音から４窓、主ラベルを各窓に適用 | 弱教師での基準 |
| E01 | ４窓の種別 max pooling に主ラベルを適用 | 鳴き声が一部にある録音で教師ノイズが減る |
| E02 | E00 の１更新の窓の25%を学習 fold の注釈窓に置き換える | 環境録音に合わせた識別と短い録音にないクラスが改善する |
| E03 | E02 の短い録音側を max pooling にする | 窓教師と録音教師を併用すると改善する |

小型 log-mel CNN、seed 42、１更新16窓、1,000更新、AdamW 学習率0.001で固定する。閾値を使わず、OOF の AUC と許容差0.002で選定する。

## 実行

既存の実験ログと成果物を保管したうえで、独立した再計測用ディレクトリで実行する。公式 ZIP の `train_audio`、注釈 CSV にある `train_soundscapes` と４つの公式 CSV を `data` に展開する。PowerShell の実行例。

```powershell
$ErrorActionPreference = 'Stop'
function Invoke-088 {
    uv run python @args
    if ($LASTEXITCODE -ne 0) { throw "BirdCLEF command failed: $args" }
}
Invoke-088 src/eda.py
foreach ($run in 'E00', 'E01', 'E02', 'E03') {
    Invoke-088 src/train.py cv --run $run
}
Invoke-088 src/train.py select
Invoke-088 src/finalize.py cv
Invoke-088 src/finalize.py select
Invoke-088 src/finalize.py export --owner shion5
```

確定済み E03 のレビュー診断は保存データと証跡のある作業コピーで実行する。`src/diagnose.py` は OOF ペア分解とグループ bootstrap を再現する。`src/audit_history.py` は当時の Git オブジェクトと証跡を照合する。`src/release.py` は既存重みから新規の `outputs/review-export` を生成し、`src/benchmark.py` はその Notebook の CPU 実行を計測する。

## 進捗

- [x] P0 ダミー Notebook を採点
- [x] P1–P2 公式データ EDA とグループ分割検証
- [x] P3–P4 事前仮説の比較と選定
- [x] P5 上位解法の調査
- [x] P6 周波数マスクの単独再現
- [x] P7 ローカルの CPU 推論とエラー分析
- [ ] P7 選定済みモデルの最終 Kaggle 採点
- [x] P8 選定・成果物の証跡と知見の保存

最終選定は E03-final、全739窓の OOF AUC は0.649173。最終提出用 Notebook と重みは Quality Gate で検証済み。実測と診断は [report.md](report.md) を参照。
