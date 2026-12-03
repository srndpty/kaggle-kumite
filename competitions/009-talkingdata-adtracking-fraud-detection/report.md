# #009 TalkingData AdTracking Fraud Detection Challenge

## P0–P2 公式データと時系列分割

公式原本3本の転送量は計1,551,438,180 bytes。展開前にファイル名と非圧縮サイズを照合した。学習は184,903,890件、公式陽性は456,846件（0.2471%）。学習の最終日は2017-11-09 UTC、テストは翌日04:00 UTC開始。秒単位の重複を保持し、同一 IP・秒の重複分は train・test 合算で53,079,773件だった。

公式陽性の帰属遅延は中央値293秒、最大86,110秒。24時間超は0件で、24時間教師と公式陽性は一致した。陰性の24時間経過を教師の利用開始と仮定した。配布ログ外で起きた帰属や、本番でのラベル確定時点は観測できない。

| 区間（UTC） | 役割 | 検証件数 | 抽出後の学習件数 |
|---|---|---:|---:|
| 2017-11-08 09:00–11:00 | 開発 fold 0 | 6,445,400 | 5,097,330 |
| 2017-11-09 04:00–06:00 | 開発 fold 1 | 7,704,432 | 5,204,741 |
| 2017-11-09 13:00–15:00 | 隔離ホールドアウト | 6,900,806 | 5,284,012 |

定数提出は Kaggle Public / Private ともに0.50000。時刻帯別の件数と陽性数、原本・日別 Parquet・特徴量のハッシュは準備マニフェストに保存した。[P0 の提出履歴](outputs/p0-kaggle.csv) · [準備マニフェスト](outputs/prepared/manifest.json)

## キャッシュ再生成の照合

公式原本から独立に再生成したキャッシュを照合した。日別 Parquet、特徴量全32パーティション、検証行と提出 ID のファイルは SHA-256 が一致した。スレッド数を変えた再生成では、学習抽出4ファイルの Parquet バイト列に差があった。読み戻した全行・順序・ウェイトは一致し、封印した実行で使った学習抽出ファイルを保管した。[再生成マニフェスト](outputs/reproduced-manifest.json)

## P3–P4 自力比較

| Run | fold 0 ROC AUC | fold 1 ROC AUC | fold 平均 | pooled OOF AUC |
|---|---:|---:|---:|---:|
| E00 | 0.841624 | 0.811679 | 0.826652 | 0.825192 |
| E01 | 0.872099 | 0.481736 | 0.676917 | 0.659161 |
| E02 | 0.696621 | 0.683635 | 0.690128 | 0.689003 |
| E03 | 0.831424 | 0.838688 | 0.835056 | 0.836096 |

fold 0 の陽性は15,329件、fold 1 は18,513件。未観測 IP の比率は0.0816%と0.1122%、未観測の IP・アプリ組は1.0607%と1.0957%。累積 IP 件数だけでは期間をまたいで改善が続かなかった。IP・アプリ組の累積件数を加えた E03 が最良で、固定した選定規則で採用した。[P4 選定証跡](outputs/selection.json)

## P5 上位解法と P6 事前登録

- 1位の flowlight / komaki は、カテゴリとその組み合わせの前後クリック間隔や、今後1時間の頻度を使った。ほかにカテゴリ共起の埋め込みと負例抽出を用いた。[本人の発表資料](https://www.slideshare.net/slideshow/talkingdata-adtracking-fraud-detection-challenge-1st-place-solution/96888927)
- 2位の PPP は抽出後のデータで頻度・時差・ユニーク数などを組み合わせ、LightGBM とカテゴリの内積層を持つ NN を平均した。[本人の writeup](https://www.kaggle.com/competitions/talkingdata-adtracking-fraud-detection/writeups/ppp-is-already-in-use-2nd-place-solution-from-ppp)
- 18位のチームでは日ごとに集計する LightGBM のほか、過去期間の統計量に SVD を適用するモデルや、XGBoost などの異種モデルを混合した。[本人の writeup](https://www.kaggle.com/competitions/talkingdata-adtracking-fraud-detection/writeups/lake-side-18th-place-brief-solution-overview)

S00 は E03 の保存 OOF を同じ行順で再認証する。S01 は1位資料の1時間の頻度を、予測時刻を含まない過去1時間 [t−3600, t) の同一 IP 件数に置き換えて加える。ほかの設定と行は固定し、差0.0005以内は S00 を選ぶ。

## P6 過去1時間の頻度

| Run | fold 0 ROC AUC | fold 1 ROC AUC | fold 平均 | pooled OOF AUC |
|---|---:|---:|---:|---:|
| S00 | 0.831424 | 0.838688 | 0.835056 | 0.836096 |
| S01 | 0.770429 | 0.651934 | 0.711181 | 0.702371 |

S00 の OOF は E03 と SHA-256 が一致した。過去1時間の同一 IP 件数を足した S01 は両 fold で悪化し、採用基準を満たさなかった。今回の比較は単一の1時間窓と固定のモデル設定に限る。公式テストの観測時刻には空白があり、窓内の観測量は連続したクリックの期間と変わり得る。[P6 選定証跡](outputs/selection-p6.json)

## P7–P8 隔離ホールドアウトと最終モデル

S00 を固定した後、2017-11-09 13:00–15:00 UTC の隔離ホールドアウト6,900,806件を一度採点した。陽性は16,821件、ROC AUC は **0.677553**。開発の fold 平均から0.157503低下した。未観測 IP は0.0797%、未観測 IP・アプリ組は1.1156%で、開発時と同程度だった。この比較では、午後への時間帯移行と学習時点の違いを切り分けていない。

公式テスト初回クリックの24時間前までを対象に、抽出後の5,355,882件で再学習した。モデルを保存・再ロードして18,790,469件の提出 ID、順序、確率、および再予測値を照合した。提出 CSV の SHA-256 は `4fd95686f6affe3aa02ba52d2b6297398a937c605d5bf01766146ab9e246aaf0`。[ホールドアウト](outputs/exports/outputs/runs/F00/holdout.json) · [最終 export 証跡](outputs/exports/outputs/runs/F00/export_evidence.json)

Kaggle の最終提出は **Public 0.79106 / Private 0.76467** で採点された。Private は開発 fold 平均より0.07039低かった。ホールドアウトの午後2時間と、Kaggle の非公開採点対象では検証分布が異なる。[最終提出履歴](outputs/final-kaggle.csv)

`dev check` と保存 OOF の再採点を通過した。公式原本、準備マニフェスト、抽出と分割、6 run の OOF、F00 の重み・ホールドアウト予測・提出証跡を保持した。再生成時に SHA-256 が一致した日別 Parquet と特徴量キャッシュを整理した。採点後の型付け整備に伴い、F00 の証跡と一致する採点時点のソース2本を outputs/sealed-source に保管した。[実験ログ](experiments.jsonl) · [K061](../../knowledge/K061-label-availability-in-temporal-validation.md)
