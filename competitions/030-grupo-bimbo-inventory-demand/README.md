# #030 Grupo Bimbo Inventory Demand

**過去に取引がない顧客×商品の需要を、商品全体の履歴で補えるか。**
#020 の通常 CV で未検証だった初出ペアを扱う。週次の需要予測（カテゴリ B、難度 3、計算負荷 L）、深さは Standard。

## P0 参加・採点

[公式データ](https://www.kaggle.com/competitions/grupo-bimbo-inventory-demand/data)の各配送行について、在庫計画のために調整済み需要 `Demanda_uni_equil` を予測する。
主催は Grupo Bimbo。Kaggle API で参加済み、締切 2016-08-30 23:59 UTC、1,963 チームを確認した。
[評価指標](https://www.kaggle.com/competitions/grupo-bimbo-inventory-demand/overview/evaluation)は RMSLE（小さいほど良い）。各行の log1p 需要と log1p 予測の差を二乗し、全行平均の平方根を取る。

- File 提出。列は `id,Demanda_uni_equil`。公式 sample と test の ID は一意・同順。第10週と第11週が混在するので、週別に処理した後は必ず原順に戻す。
- 2026-12-26 06:39 UTC に公式 sample（全行 7）を提出。ref 60484726 は Public 0.96225、Private 0.96267。採点疎通のみで、選定・学習・仮説判断に使わない。再現時に再提出は不要。
- `origin/main` の `a1014b5` から `feature/comp-030-grupo-bimbo-inventory-demand` を作成。`dev new 30`、`dev download 30` で取得。原本は D ドライブ。公式 CSV 以外のデータは使わない。

## P1 全量 EDA

学習 74,180,464 行、テスト 6,999,251 行。学習の需要ゼロは 1,336,821 行。各週の中央値は 3、99 パーセンタイルは 59〜67、最大値は全体で 5,000。欠行は需要ゼロとみなさない。
全週で週・営業所・チャネル・ルート・顧客・商品の組は一意。顧客×商品だけでは週内に重複するため評価単位は原本の行とする。

| 予測起点 | 対象週 | 行数 | 初出ペア行数 | 初出率 | 初出顧客の行数 | 初出商品の行数 |
|---|---:|---:|---:|---:|---:|---:|
| 5 | 6 | 10,191,837 | 2,128,372 | 20.88% | 68,429 | 1,467 |
| 5 | 7 | 10,382,849 | 3,075,669 | 29.62% | 109,423 | 301,048 |
| 7 | 8 | 10,406,868 | 1,949,338 | 18.73% | 37,222 | 954 |
| 7 | 9 | 10,408,713 | 2,611,254 | 25.09% | 66,504 | 7,853 |
| 9 | 10 | 3,538,385 | 589,296 | 16.65% | 11,234 | 1,801 |
| 9 | 11 | 3,460,866 | 775,917 | 22.42% | 18,820 | 23,839 |

初出は第3週から起点までに観測がないこと。顧客・商品単体の初出は重なり得る。CV の初出ペアは 9,764,633 / 41,390,267 行（23.59%）、test は 1,365,213 / 6,999,251 行（19.51%）。CV の方が履歴期間が短く、初出の構成も異なる。第7週は商品自体が初出の行も多い。差の原因は未検証。

### 自力仮説と採用順（学習前）

| 候補 | 変更点 | 予想 |
|---|---|---|
| E00 | 営業所・チャネル・ルート・顧客・商品の ID と予測距離 | 基準 |
| E01 | E00 に直近観測週のペア平均需要を追加 | H1 既知ペアで個別の需要水準を捉え、誤差が減る |
| E02 | E00 に商品別の全履歴の平均 log1p 需要を追加 | H2 ペア初出でも既知の商品なら誤差が減る |
| E03 | E01 に E02 の商品集約を追加 | H3 初出では E01、既知では E02 より改善する |

## P2 分割と漏洩対策

- `weekly-v1` は第3〜5週→第6・7週、第3〜7週→第8・9週。提出は第3〜9週→第10・11週。第3〜5週は OOF が NaN、第6〜9週は各行ちょうど1回。第6・7週の実績は第7週末を起点とする次の fold で初めて履歴に入る。
- 同週の売上・返品、目的変数、提出 id は説明変数から除外。2週先も同じ起点で履歴を凍結し、1週先の実績を入れない。未観測の履歴は null のまま扱う。
- 外側の学習例は第3週末から外側起点の前週末まで各週を内側起点とし、1・2週先のうち外側学習期間に収まる行を生成する。履歴集約はその内側起点まで。同じ行が異なる予測距離の学習例になることはあるが、検証行の重複は許さない。
- LightGBM、目的値 log1p、seed 42。外側の正解は採点に限定し、反復数の選択に使わない。生の対数予測の有限性を確認し、逆変換後も非有限値を拒否してから 0 下限を適用する。
- 全 OOF の RMSLE を最小化し、最良値から 0.0001 以内なら E00→E01→E02→E03 の順。小数第4位程度の差で特徴を増やさないための事前規則で、統計的有意差を意味しない。小差は別 seed でも確認。既知・初出、予測距離、fold 別は補助評価。
- [選定計画](src/protocol.py)と [Quality Gate v3](quality-gates.toml) を固定。[全量監査](weekly-audit.json) はローカル観測の SHA-256 と週別の集計。P3 では学習・export の入口と実効設定を SourceSpec に加え、予約内で実データと実行経路の不変条件を検査する。各実験と最終 export での検査結果は [報告書](report.md) を参照。

### 再現（リポジトリ直下）

```powershell
uv run python competitions/030-grupo-bimbo-inventory-demand/src/eda.py
.\dev.ps1 check competitions/030-grupo-bimbo-inventory-demand
```

### P2 レビュー反映

- 分割ハッシュはそのまま維持する。原順の週と週を含む全キーを train・test 別に照合し、特徴量とは別の原本行番号で検証予測を戻す。第6週と第7週を入れ替える異常対照を設ける。
- 各起点の取引履歴から候補と独立に「既知ペア」「初出ペア・既知商品」「初出商品」の排他的な三区分を作る。H1 は E01−E00（既知ペア）、H2 は E02−E00、H3a は E03−E01（ともに初出ペア・既知商品）、H3b は E03−E02（既知ペア）。全候補で初出商品も診断し、件数と RMSLE、基準との差を記録する。
- [事前選定計画](selection-plan.json) の全候補で ID は連続数値として扱い、特徴は float64、欠損は NaN、ゼロを区別する。80 反復、31 葉、深さ 8、葉の最小件数 100、学習率 0.1、全行全列、seed 42。最良から 0.0001 以内に複数候補があれば該当候補を seed 43 で再実行し、感度だけを報告する。
- P6 は自力候補を固定したまま、独立した再現実験として比較する。P3 は E00 で全量学習のメモリも確認する。事前計画の4候補がそろうまで選定記録を生成できないため、モデル提出は P7 にまとめる。

## 進捗

- [x] P0. 参加、公式データ取得、ダミー採点
- [x] P1. 全量 EDA と事前仮説
- [x] P2. 分割、リーク対策、選定計画、Quality Gate v3 の宣言
- [x] P3. Baseline の固定（seed・fold・指標・前処理。可能なら初回の Late Submission）
- [x] P4. 自力の仮説検証（上位解法を読む前に 3〜6 実験）
- [x] P5. 上位解法の調査（アプローチの異なる上位解法を 2〜3 件。出典の種類を記録）
- [x] P6. 上位解法の着眼点の再現（1〜3 件をアブレーション）
- [x] P7. 最終評価・エラー分析（事前に決めたモデルの外部評価と CV との整合性）
- [x] P8. 知見の保存（`report.md`、`knowledge/` のカード）

## 実験ログ

[実験ログ](experiments.jsonl) に全5件を記録した。選定計画の事前コミットは `835d8f2`。RMSLE は小さいほど良い。所要時間と Windows のピークワーキングセットは公開直前の記録値で、公開後の検査は含まない。

| run | 追加列（E00 比） | 第6・7週 | 第8・9週 | pooled | 秒 | MiB |
|---|---|---:|---:|---:|---:|---:|
| E00 | なし | 0.646322 | 0.648305 | 0.647320 | 358 | 12,985 |
| E01 | ペア直近 | 0.525585 | 0.524209 | 0.524894 | 379 | 13,551 |
| E02 | 商品平均 | 0.630190 | 0.628402 | 0.629291 | 177 | 10,999 |
| E03 | ペア直近＋商品平均 | 0.514265 | 0.514659 | **0.514463** | 366 | 14,220 |
| E04 | 営業所×商品平均（P6、選定外） | 0.604758 | 0.607702 | 0.606240 | 133 | 13,763 |

E00 は CV に加え全量学習とテスト推論の成立確認を含む。学習例は起点別に生成し、32,240,387 行と 73,389,759 行の2分割、全量は 115,020,921 行。全候補で `free_raw_data=True` を使用した。P4 の結果は [分析証跡](analysis-p4.json) に保存し、上位解法からの追加実験と分離した。

## P5 上位解法の調査と P6 の事前仮説

E00〜E03 の OOF 公開後に調査。Kaggle の本人 writeup は直接取得で本文が空だったため、いずれも検索インデックスに収録された本文抜粋に基づく。

- [The Slippery Appraisals（1位）](https://www.kaggle.com/competitions/grupo-bimbo-inventory-demand/writeups/the-slippery-appraisals-1-place-solution-of-the-sl) は単一・複合キーで需要統計、ラグ、頻度を作り、主に XGBoost の予測を二段目で統合した。
- [Gilberto & Regis](https://www.kaggle.com/competitions/grupo-bimbo-inventory-demand/writeups/gilberto-regis-6-place-solution-team-gilberto-regi) は翌週の予測を翌々週のラグに使うモデルと、直前週のラグを省くモデルを比較。疎な特徴の libFM なども利用した。題名は6位、ページの順位表記は4位であり、順位の違いは未確認。
- [13位チームの公開 README](https://github.com/ashwin-999/Grupo-Bimbo-inventory-demand/blob/master/README.md) の検索抜粋には、古い期間を集約に使い、学習例は直近に絞る設計が記載されている。

E04 は1位の複合キー集約という発想を E00 に移す。営業所×商品別の平均 log1p 需要を1列だけ追加。初出ペア・既知商品で E00 より改善し、地域ごとの需要水準を捉えられれば E02 も上回ると予想する。営業所×商品というキーと変換は今回の実装判断。学習期間・分割・設定は共通。選定対象に加えず、独立した P6 計画で実行する。

## P7〜P8 選定・外部採点・再検証

[選定記録](selection.json) に従い E03 を全量再学習した。最良と次点の差は 0.010431 で、別 seed 確認の条件外。export `final` の CSV（SHA-256 `550fd340dd73c2548440f0e5d7c557c666fe8314176679d1bbecf46779cae26a`）を 2026-12-26 10:10 UTC に提出した。Kaggle ref 60493761 は Public 0.50629、Private 0.52047。提出前のローカルハッシュと API の提出記録を対応付けた。API から提出物のバイト一致までは検証していない。

[報告書](report.md)・[最終分析](analysis-p7.json)・[知見カード K109](../../knowledge/K109-unseen-pair-known-product.md) を参照。以下の既存証跡の照合には、原本・実験ログ・保存済み outputs のある別作業コピーを使う。学習・生成・提出は行わない。

### P8 レビュー後の履歴検査と復元手順

現行コードでは、内側・外側とも集約に渡す履歴そのものから最大週と行数を記録し、予測対象の週範囲と照合する。履歴を使わない E00 は最大週なし・0 行とする。内側の起点は順に第3〜4週、第3〜6週、全量で第3〜8週。各ブロックの欠落・重複を検出する。合成データで未来週の混入と、第8・9週の正解だけを変更しても両 fold の OOF が変化しないことを検査した。

公開済み E00〜E04 と export は変更前の検査記録を維持している。新しい検査を過去の run に遡って実行したとは扱わない。既存の P7 集計には [P7 復元パッチ](p7-source.patch) を先に適用する。以下はリポジトリ直下から実行する。

```powershell
git apply competitions/030-grupo-bimbo-inventory-demand/p7-source.patch
Set-Location competitions/030-grupo-bimbo-inventory-demand
uv run python src/analyze.py p7 verify
uv run python src/finalize.py verify
```

現行の強化後のコードで新規に再計算する場合は、復元パッチを適用せず、原本と計画を保持し、既存のログ・分析 JSON・選定記録・outputs を持たない別作業コピーのコンペディレクトリで次の順に実行する。既存環境での単独再試行は例として `--recipe E03 --attempt r2` を使う。別 ID は確定済み選定に混ぜない。

```powershell
foreach ($recipe in 'E00','E01','E02','E03') {
    uv run python src/experiment.py --recipe $recipe
    if ($LASTEXITCODE -ne 0) { throw $recipe }
}
uv run python src/analyze.py p4 write
uv run python src/analyze.py p4 verify
uv run python src/reproduce.py --recipe E04
uv run python src/finalize.py select
uv run python src/finalize.py export
uv run python src/analyze.py p7 write
uv run python src/analyze.py p7 verify
```

**ソースの時点。** 初回 export 後に Linux の型検査で Windows 専用のピークメモリ取得が判明し、同じ Windows 計測を行う共通関数に置換した。上の P7 照合は修正後のコードを使う。初回の P4 集計の再検証や元の選定からの再 export には学習時点のコードが必要。上記の P7 復元後、リポジトリ直下から追加で `git apply competitions/030-grupo-bimbo-inventory-demand/training-source.patch` を実行すると当時の `src/experiment.py`（SHA-256 `7e639b8b5c0d17370468c0060bf4e2a5e108eb0351e985063382bc2e378f4af8`）に戻る。既存の公開物や選定記録の上書きは禁止。
