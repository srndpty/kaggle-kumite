# #036 WSDM – KKBox’s Churn Prediction Challenge

深さは Standard。契約満了後30日以内に有効な再契約がない確率を推定する。主指標は二値 LogLoss。

P0〜P8 完了。直近30・90日の取引集約を加えた E02-final を採用。３月 LogLoss は 0.204854、Kaggle Late Private は 0.12201。 [実験レポート](report.md)

[公式概要](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/overview) · [主催者の論文](https://sdlinpaper.csie.ntu.edu.tw/publications/Conference/Music%20Recommendation%20and%20Churn%20Prediction..pdf) · [新版の対象に関する主催者説明](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/discussion/43622)

## P0–P2　採点と検証

確率0.1のダミー提出は Public 0.18382、Private 0.18339。公式ラベル・取引・最新の提出サンプルの５アーカイブのみ取得した。聴取ログは使用しない。

| 対象 | 行数 | 使える取引 | 解約率 | 履歴なし | 同日追加行 | 取消行 |
|---|---:|---|---:|---:|---:|---:|
| ２月満了 train.csv | 992,931 | 旧版、1月31日まで | 6.3923% | 2,097 | 184,170 | 245,907 |
| ３月満了 train_v2.csv | 970,960 | 旧版、2月28日まで | 8.9942% | 2,527 | 182,596 | 248,413 |
| ４月満了 sample_submission_v2.csv | 907,471 | 旧版＋新版、3月31日まで | — | 0 | 178,123 | 233,874 |

旧取引は21,547,746行（2015-01-01〜2017-02-28）。新版は1,431,009行（2015-01-01〜2017-03-31）で過去日付の追加も含む。旧決定時点に新版の追加を遡及させない。同一取引内容の版間重複は旧版を優先し、同日内は元ファイルの行順、新版の追加は旧版の後に置く。表の同日追加行は会員・取引日ごとの２行目以降の件数。３月の881,701会員（90.81%）が２月に、４月の801,490会員（88.32%）が３月にも登場した。

２月で学習、３月で検証する固定ホールドアウト（official-month-v1）。２月末に満了した会員の30日後は3月30日で、３月特徴量の締切より後になる。従って配布済みラベルを使うオフラインの月間移行評価として扱う。会員キーと過去の解約ラベルはモデル特徴に含めない。

## P3–P4　事前登録

E00 は最新取引のプラン日数、価格、支払額、自動更新、取消、取引からの経過日数、失効までの日数。CPU LightGBM の binary objective、300 rounds、学習率0.05、31 leaves、seed 42を固定する。最新取引のない会員は特徴量欠損のまま保持する。

| Run | E00への追加 | 事前仮説 |
|---|---|---|
| E01 | 全履歴の取引回数、取消率、平均支払額 | 長期的な契約習慣が予測を補う |
| E02 | 直近30・90日の取引回数、取消回数、平均支払額 | 最近の活動が解約の兆候を捉える |
| E03 | 最新２取引間の間隔と失効日・自動更新の差 | 更新の変化が予測を補う |

候補は最良 LogLoss との差0.0005以内なら E00、E03、E02、E01、P6 候補の順。比較は固定予測の会員単位ペア bootstrap（1,000回、seed 42）。

P6 の E04 では「最後の取消から対象月初までの日数」を E00 に加える。取消履歴がない場合は欠損とする。取消が古い場合と直近の場合を区別すると LogLoss が改善すると仮定する。 [１位の本人論文](https://arxiv.org/abs/1802.03396)

## 再現手順

公式アーカイブをコンペの `data/` 内に配布時のパスで展開し、リポジトリのルートで実行する。

```powershell
$d = 'competitions/036-kkbox-churn-prediction-challenge'
$plan = "$d/selection-plan-repro.json"
$receipt = "$d/outputs/selection-repro.json"
uv run python "$d/src/prepare.py"
if ($LASTEXITCODE) { throw '特徴量生成に失敗' }
uv run python "$d/src/train.py" cv --plan $plan
if ($LASTEXITCODE) { throw '学習に失敗' }
uv run python "$d/src/compare.py" E00-repro E01-repro E02-repro E03-repro E04-repro
if ($LASTEXITCODE) { throw '比較に失敗' }
uv run python "$d/src/train.py" select --plan $plan --receipt $receipt
if ($LASTEXITCODE) { throw '選定に失敗' }
uv run python "$d/src/train.py" export --plan $plan --receipt $receipt --export-id final-repro
if ($LASTEXITCODE) { throw '提出生成に失敗' }
```

この手順は新規 clone で未使用の `-repro` ID を使い、最終候補と同じ構成・同点判定順で比較する。実行済みの作業コピーで再実行する場合は、新しい run ID と構成の対応を `src/train.py` の `purpose()` に追加し、候補計画と比較コマンドに反映する。選定記録の出力先と export ID も新しくする。

同日の元ファイル行順は再現用のタイブレークで、実際の時刻順は確認できていない。「最新」はこの順序で定義した契約状態の代理。版間で全項目が一致する新版の行は、旧版に同じ内容が１件でもあれば全件除外する。旧版内の重複と、新版にしかない同一行の重複は保持する。

現行コードは元 CSV・特徴量生成コード・２月と３月の Parquet を CV の識別子に含める。export では４月の入力識別子も別途、証跡付き成果物に保存する。既存 run と既存提出はコミット `464c507` 時点の識別子に対応する。現行コードで新規 export する場合は新しい run ID で CV から実行する。
