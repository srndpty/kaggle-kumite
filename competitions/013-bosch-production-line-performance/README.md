# #013 Bosch Production Line Performance

- 深さは Standard。製造ラインの部品ごとに、検査で不良になるかを二値で予測する。
- 指標は Matthews 相関係数（MCC）。提出は公式サンプルと同順の `Id,Response`。
- 公式アーカイブは約 0.71 GB、展開物は約 15.43 GB。圧縮物は D の `KaggleKumiteStorage`、展開物と特徴キャッシュは C に置く。

[Kaggle のデータと評価](https://www.kaggle.com/competitions/bosch-production-line-performance)

## 進捗

- [x] P0. 公式データを取得し、全件陰性の Late Submission が Public・Private ともに 0.00000 で採点された。
- [x] P1. 問題設定と EDA
- [x] P2. 分割・リーク監査
- [x] P3. Baseline
- [x] P4. 自力の仮説検証
- [x] P5. 上位参加者の一次資料の調査
- [x] P6. 上位解法の着眼点の検証
- [x] P7. 最終評価・エラー分析
- [x] P8. 知見の保存

## 学習前の仮説

| run | 追加する特徴 | 期待する結果 |
|---|---|---|
| E00 | 数値センサーを使う LightGBM | 時系列で比較する基準 |
| E01 | 部品・工程内の所要時間と工程開始間隔 | 滞留や不規則な進行を経験した不良品を拾い、偽陰性が減る |
| E02 | 工程の観測有無と通過工程数 | 経路が異なる部品を判別でき、同じセンサー値でも経路に応じて誤判定が減る |
| E03 | カテゴリ測定の有無と観測数 | 測定パターンから追加検査の手掛かりが得られ、偽陰性が減る |

## 検証契約

判定時点は部品の最終観測後とする。各期間の学習は最終観測が検証開始より前の部品に限る。時刻が全欠測の部品は時系列 CV から除き、最終学習・推論に含める。ラベルの確定時刻は観測できない。ID は照合専用とし、部品をまたぐ特徴は作らない。

外側 fold の閾値はその学習期間の内側 OOF だけで決める。検証済み全行の二値 OOF の MCC を主指標とし、同点では追加の入力表が少ない run、次いで実験番号順を優先する。

## 結果

採用は **E04**。L3_S32 の数値センサー観測数を1列加え、結合 OOF MCC が E00 の 0.121715 から 0.130845 に上がった。全量学習 F00 の Late Submission は **Public 0.21842、Private 0.22586**。 [実験・エラー分析](report.md) · [横断知見 K002](../../knowledge/K002-calibrate-on-submission-form.md)

## 再実行

新規作業コピーを用意し、公式 ZIP 内の7つの個別 ZIP から CSV をコンペの `data/` に展開する。保管先は D の `KaggleKumiteStorage`。以下はリポジトリルートで実行する。

```powershell
$bosch = 'competitions/013-bosch-production-line-performance/src/bosch.py'
function Invoke-Bosch {
    uv run python $bosch @args
    if ($LASTEXITCODE -ne 0) { throw "Bosch の実行に失敗しました ($LASTEXITCODE) $args" }
}
Invoke-Bosch prepare
Invoke-Bosch audit
foreach ($run in 'E00-v2', 'E01-v2', 'E02-v2', 'E03-v2', 'E04-v2') {
    Invoke-Bosch cv $run
}
Invoke-Bosch select
Invoke-Bosch export
```

`prepare` は `outputs/features-v2/` が既にある場合に停止する。元 CSV は変換前後で照合し、全 Parquet のハッシュと前処理のコード・ライブラリ版・チャンクサイズをまとめて、新しいキャッシュの識別子に使う。学習・選定・export は同じ識別子を使い、成果物公開前に再照合する。

学習時の特徴定義、列名・順序、LightGBM の版と設定・ラウンド数は CV の証跡に保存される。最終学習は選定 run の契約を照合してから、その設定を使用する。新しい再実行の ID は `E00-v2`〜`E04-v2` と `F00-v2`。元の E00〜E04 と F00 は採点済みの履歴として保持している。
