# #035 WSDM – KKBox’s Music Recommendation Challenge

深さは **Standard**。初回観測から１か月以内に同じユーザーが同じ楽曲を再生する確率を予測する。主指標は ROC-AUC。 [Kaggle 公式概要](https://www.kaggle.com/competitions/kkbox-music-recommendation-challenge/overview) · [主催者の仕様](https://sdlinpaper.csie.ntu.edu.tw/publications/Conference/Music%20Recommendation%20and%20Churn%20Prediction..pdf)

作業ブランチは `codex/comp-035-kkbox-music-recommendation-challenge`。分岐元は #036 をマージ済みの `origin/main`（`ff0498a`）。

## P0–P2　採点と固定分割

- 公式 `train`、`test`、`songs`、`sample_submission` の４アーカイブは計 256,619,109 バイト。作業ドライブの空き約224 GBを確認して取得した。配布ファイルはコンペの `data/` に展開する。
- 定数 0.5 の `#035 P0 constant probability` は Public・Private ともに 0.50000。
- train は 7,377,418 行、test は 2,556,790 行。train の陽性率は 50.35%。全 train 行でユーザー・楽曲ペアは一意。再生経路の欠損はタブ 18,371 行、画面 414,804 行、経路種別 21,539 行。
- train のユーザーは 30,755 件、楽曲は 359,966 件。出現件数の中央値／95%点はユーザー 128／831、楽曲 2／49。test で train 未出現のユーザーを含む行は 184,018、未出現の楽曲を含む行は 320,125。
- `pair-group-v1` は seed 42 のラベル層化３ fold。同一ペアを分割せず、一意の場合は通常の層化分割と等価。異なるペア間でユーザーや楽曲は共有される。行順は時刻に使わない。公式 test との時間差は Late Submission で評価する。

## P3–P4　事前登録

E00 は３つの再生経路カテゴリ、曲長、言語、ジャンル数。CPU LightGBM の設定は binary objective、300 rounds、learning rate 0.05、31 leaves、seed 42。生 ID は集約にだけ使う。

| Run | E00 への追加 | 仮説 |
|---|---|---|
| E01 | 学習内のユーザー出現件数 | 活動量が再聴取の順位を補う |
| E02 | 学習内の楽曲出現件数 | 人気が再聴取の順位を補う |
| E03 | ユーザーごとの同一経路利用比率 | 普段使う経路が再聴取の順位を補う |

集約・カテゴリ辞書には学習 fold の行だけを使う。学習行を変換するときは同じユーザー・楽曲ペアの全行を集約から除く。未出現キーは件数０、分母０の比率は欠損。AUC が最良値から 0.001 以内であれば E00、E01、E02、E03、P6 候補の順に採用する。

P4 の OOF ROC-AUC は E00 0.67181、E01 0.68314、E02 0.69274、E03 0.67785。単独追加の中では楽曲出現件数の改善幅が最大だった。各 fold の値と保存予測の指紋は `experiments.jsonl` に記録した。

## P5–P6　上位解法と最終候補

- １位 Bing Bai の解説では、ユーザーごとのアーティスト・言語・再生経路の条件付き頻度や、ユーザー×楽曲・アーティストの SVD を使った。 [１位本人の解説](https://www.kaggle.com/competitions/kkbox-music-recommendation-challenge/writeups/bing-bai-a-brief-introduction-to-the-1st-place-sol)
- ３位 Vasiliy Rubtsov の公開コードでは、前回の聴取からの間隔と LightFM の潜在表現を使い、XGBoost と CatBoost を学習した。 [３位本人の公開コード](https://github.com/VasiliyRubtsov/wsdm_music_recommendations/blob/master/pipeline.ipynb)

E04 は E00 に、ユーザーの学習行のうち対象曲と同一の `artist_name` が占める割合を１列加える。E03 が再生 UI の利用を測るのに対し、E04 は曲をまたぐアーティストの選好を測る。アーティスト名は配布文字列をそのまま比較し、対象名が欠損または分母が０なら特徴量を欠損とする。同一ペア除外と fold 内集約は E03 と同じ。最終候補の再実行 ID と採用順は `selection-plan-final.json` に固定した。

## 最終評価

最終採用は E02-final（楽曲出現件数）。ROC-AUC は OOF 0.692737、Kaggle Public 0.61744、Private 0.62019。E00 の外部スコアは Public 0.61937、Private 0.62533 で、CV と外部評価の順位が逆転した。 [実験レポート](report.md)

## 再現手順

公式の４つの CSV を `data/` 直下に展開し、リポジトリルートで実行する。再現計画の `-repro` ID は同梱の実験ログで未使用。実行済みの作業コピーで繰り返す場合は、`RUN_TRIALS` に新しい ID と trial の対応を登録し、候補計画と比較コマンド、選定記録名、export ID を更新する。新しい export は同じソースで実行した CV の証跡を使う。

```powershell
$d = 'competitions/035-kkbox-music-recommendation-challenge'
$plan = "$d/selection-plan-repro.json"
$receipt = "$d/outputs/selection-repro.json"
uv run python "$d/src/train.py" cv --plan $plan
if ($LASTEXITCODE) { throw '学習に失敗' }
uv run python "$d/src/compare.py" E00-repro E01-repro E02-repro E03-repro E04-repro
if ($LASTEXITCODE) { throw '比較に失敗' }
uv run python "$d/src/train.py" select --plan $plan --receipt $receipt
if ($LASTEXITCODE) { throw '選定に失敗' }
uv run python "$d/src/train.py" export --plan $plan --receipt $receipt --export-id final-repro
if ($LASTEXITCODE) { throw '提出生成に失敗' }
```

レビュー時の分布比較は、保存済み成果物がある作業コピーで `uv run python "$d/src/compare.py" E00-final E02-final --export-id final` を実行する。元 CSV と export の来歴を照合し、保存済み OOF と提出予測から集計する。
