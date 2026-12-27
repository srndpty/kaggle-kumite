# #018 Mercari Price Suggestion Challenge

[公式ページ](https://www.kaggle.com/competitions/mercari-price-suggestion-challenge) ・ A 表形式・ビジネス予測 ・ Standard ・ 難度4 ・ 計算負荷 M

出品時の商品名、説明、カテゴリ、ブランド、状態、送料負担から価格を推定する。2017-11-21〜2018-02-21、2,380チーム。Phase 2A で[旧 #018](../018-data-science-bowl-2019/README.md) から差し替えた。

**最終結果**　E02 を採用。OOF RMSLE 0.495190、Public 0.49146、Private 0.49216。[報告書](report.md) ・ [選定](selection.json) ・ [公式採点](submissions.json) ・ [K111](../../knowledge/K111-hash-width-and-sign.md)

## 進捗

- [x] P0. 参加・公式データ・定数提出による採点確認
- [x] 学習前に Quality Gate v3 の特性、不変条件、外部評価を宣言
- [x] P1. 全量 EDA と自力仮説の事前記録
- [x] P2. リーク経路、検証分割、採点・選定手順の固定
- [x] P3. Baseline の固定と初回モデル提出
- [x] P4. 自力の比較実験
- [x] P5. 異なる上位解法を2〜3件調査
- [x] P6. 着眼点を1〜3件アブレーション
- [x] P7. 選定済みモデルの外部評価とエラー分析
- [x] P8. report.md と知見カード

## P0　Stage 2 の公式採点

2026-12-27、[非公開 Notebook v1](https://www.kaggle.com/code/shion5/kumite-mercari-018-probe) で定数予測を実行した（[現行の再生用スクリプト](notebooks/probe.py) はレビュー後に Stage 2 専用へ変更。提出当時のハッシュは p0-submission.json に保持）。公式マウントには7z 3本と ZIP 2本があり、test_stg2.tsv.zip の test_id 順に全3,460,725行を価格15で出力した。提出 **60560389** は COMPLETE、Public RMSLE **0.77752**、Private **0.77767**。採点疎通専用で、候補に含めない。旧ステージの693,359行と混ぜない。両ステージとも全 ID が一意で、各提出見本の ID 順と一致した。

- [提出記録](p0-submission.json) は 2026-12-27 13:22:23 UTC。照会は `kaggle competitions submissions mercari-price-suggestion-challenge -v`。
- モデル提出も Notebook 限定。P3 以降はローカルと Notebook のトークン、ハッシュ行列、価格予測、提出順を共通の小標本で比較する。推論は分割処理し、出力前に ID・件数・有限性・非負を検査する。

## P1　全量 EDA

[監査記録](input-audit.json) は原本と展開ファイルの SHA-256、全列の原順、各分布と分割を含む。ハッシュはローカル観測。空文字を保持し、文字列 NA を自動で欠損にしない。

| 項目 | 学習 | Stage 2 |
|---|---:|---:|
| 行数 | 1,482,535 | 3,460,725 |
| ブランド空欄 | 632,682 | 1,476,490 |
| カテゴリ空欄 | 6,327 | 14,833 |
| 説明空欄 | 4 | 6 |
| 説明が No description yet | 82,489 | 193,571 |

価格の四分位点は10、17、29。95%点75、99%点170、最大2,009。0の874行を含め全行を同じ重みで使う。目的変数は log1p(price)。6入力列が完全に重複する行は最初の1行を除き143件。重複も残し、同じ検証群にまとめる。

## 自力仮説と選定規則

[事前計画](selection-plan.json) の各レシピは順にハッシュ次元と符号付与を指定する。

| | 符号なし | 符号あり |
|---|---|---|
| 65,536 次元 | E00 | E01 |
| 1,048,576 次元 | E02 | E03 |

1. H1　小さい次元で符号を付けると、無関係な単語の衝突による類似度の過大評価が軽減し、E01 が E00 を下回ると予想する。
2. H2　符号なしで次元を増やすと衝突が減り、E02 が E00 を下回ると予想する。
3. H3　符号の効果は小さい次元ほど大きく、RMSLE の差の差 (E01−E00)−(E03−E02) は負と予想する。E03−E01 も報告する。

商品名・説明は NFKC、casefold 後に Unicode の単語を1文字から切り出す。その他は欄ごとに値全体を使う。空欄に専用トークンを与え、全トークンに欄名を付けて行内の重複を除く。辞書・IDF・価格由来の特徴は使わない。FeatureHasher の float32 疎行列を行ごとに L2 正規化し、Ridge を固定設定で学習する。各学習 fold の異なるトークン数と使用バケット数を記録し、衝突率を 1−使用数/異なるトークン数で比較する。価格差だけから衝突の影響を断定しない。

選定は全行の保存 OOF を再採点した pooled RMSLE の最小値から **0.0001以内**で E00 → E01 → E02 → E03 の順。小さい次元を優先し、同一次元では符号なしを優先する。僅差は同じ商品名群を対にして復元抽出し、行数と二乗対数誤差和から差の95%区間を求める（2,000回、seed 43）。勝者は変更しない。fold 別、ブランド空欄別、価格帯別は補助診断。P6 の追加検証は選定外。LB は外部評価だけに使う。

## P2　商品名単位の5分割

同じ商品名を記憶するだけで価格を予測できる場合がある。未知の商品名への汎化を測るため、商品名を NFKC、casefold、記号・下線・空白の連続を半角空白1つに置換、両端の空白除去の順で正規化する。空になった名前も1群にする。ソートした群 ID に GroupKFold（shuffle なし）を適用する。価格・test・出品 ID を分割にも特徴設計の学習にも使わない。

- 1,114,811群、最大3,369行。複数行の群に属するのは469,258行。各 fold は学習1,186,028行、検証296,507行で中央値17。fold 0〜4 の価格ゼロ件数は164、162、188、181、179。
- 同名の別商品も同じ群に入る。表記の大きく違う再出品や同一出品者の混入は排除できない。実際のテストに既知の商品名があれば分布は異なる。
- 元の train_id と行位置を特徴から分離する。学習前に原本、原順全列、群、分割を照合し、検証行のラベルを変えても予測が変わらないことを P3 の学習入口で確認する。検証ラベルによる調整は禁止。
- [design.py](src/design.py) で生の対数予測と expm1 後の有限性を検査してから負値を0にする。RMSLE は真値と価格予測の log1p の差の二乗平均平方根。Quality Gate v3 の data_hash は監査 JSON の SHA-256。P3 で実行ソースを SourceSpec に追加し、予約内で不変条件を検査した。

## 再現

リポジトリ直下で実行する。data に公式5ファイルを置き、7z だけを展開する。Stage 2 の ZIP は圧縮状態で読む。既存の監査 JSON は読み取り専用で照合する。

```powershell
$d = 'competitions/018-mercari-price-suggestion-challenge'
'train.tsv.7z','test.tsv.7z','sample_submission.csv.7z','test_stg2.tsv.zip','sample_submission_stg2.csv.zip' |
    ForEach-Object { kaggle competitions download mercari-price-suggestion-challenge -f $_ -p "$d/data" }
Get-ChildItem "$d/data/*.7z" | ForEach-Object { 7z x -aos $_.FullName "-o$d/data" }
uv run python "$d/src/eda.py"
uv run pytest "$d/src" -q
```

## 再実行の保証範囲

**`--attempt r2` などの別 ID は CV の再実行専用**。現行の `finalize.py` と `analysis.py` は当初の run 群専用である。別 attempt の CV を既存の選定・export・分析に混ぜない。別 attempt で再選定以降が必要になった場合は、Phase 3 の個別監査で独立した選定計画と出力先を用意する。元の選定記録、export、AnalysisManifest は上書きしない。

## P3〜P8 の再検証と再実行

[計算予算](budget.md) と主計画を事前に固定した。実験ログの late_score は Private。B00 は初回提出専用で E00 の再実行、P60 は上位解法の追試。両者は主選定外。

- 非公開 Kaggle で `uv run python "$d/src/bridge.py"` が生成する outputs/fixture-script を実行する。fixture.json を outputs/parity に保存する。CV の照合にはこの外部実行結果が必要。Kaggle の認証情報・生データ・予測配列は Git に含めない。
- 新規実行では `uv run python "$d/src/experiment.py" --recipe E00` と同じ形で E00、B00、E01、E02、E03 を実行する。P60 は `uv run python "$d/src/reproduce.py"`。
- `uv run python "$d/src/finalize.py" select baseline` で単独選定、別操作の `export baseline` で提出物を生成する。主選定には同じ入口で select final、export final を使う。保存済みの選定・export は上書きしない。outputs/script-baseline と outputs/script-final の各非公開実行結果を outputs/remote-baseline と outputs/remote-final に取得し、各 compare が成功してから対応する版を提出する。
- 既存証跡は次の順で読み取り専用の再検証ができる。outputs 以下の当時の保存物が必要。分析は初回のみ write、以後は verify とする。

```powershell
uv run python "$d/src/finalize.py" compare baseline
uv run python "$d/src/finalize.py" compare final
uv run python "$d/src/analysis.py" verify
```

## 提出記録の読み取り専用検査

`portable.fixture` の `order` は固定した合成 ID 列の比較に限られる。実際の提出順は Stage 2 の提出見本に対するローカル・Kaggle 両 CSV 全行の照合と、推論時のチャンク順を検査するテストで保証する。

以下はリポジトリ直下からの実行例。履歴の分析コード一覧を維持するため、独立した検査を [src/verification](src/verification/submissions.py) に置いた。

```powershell
$d = 'competitions/018-mercari-price-suggestion-challenge'
Push-Location "$d/src"
try { uv run python -m verification.submissions } finally { Pop-Location }
```

ローカル検査では `submissions.json` の初回・最終の2件を、当初の選定記録、実験ログの Private、export 証跡、保存した送信スクリプト、両 CSV と照合する。Stage 2 原本と提出見本、outputs 以下の当時のファイルが必要で、欠落時は失敗する。価格の絶対・相対許容差は各 1e-5。検査だけでは Kaggle 上の提出 ID や公開スコアの真正性は判定できない。

公式履歴と突き合わせる場合は認証済み環境で次を実行する。履歴取得だけが外部通信を行う。通常 CI は合成対照だけを使う。

```powershell
$history = Join-Path $env:TEMP 'mercari-submissions.csv'
kaggle competitions submissions mercari-price-suggestion-challenge -v | Set-Content -Encoding utf8 $history
if ($LASTEXITCODE) { throw '履歴取得失敗' }
Push-Location "$d/src"
try { uv run python -m verification.submissions --official $history } finally { Pop-Location }
```

`--official` は渡した履歴内の ID、提出日時、ファイル名、完了状態、Public・Private を比較する。履歴の鮮度は取得時点に依存する。履歴 CSV からは隠し採点時の入力や実行コードの同一性までは確認できない。
