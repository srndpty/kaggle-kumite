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
| E01 | 0.872099 | 0.481736 | 0.676917 | 0.659164 |
| E02 | 0.696621 | 0.683635 | 0.690128 | 0.689002 |
| E03 | 0.831424 | 0.838688 | 0.835056 | 0.836103 |

fold 0 の陽性は15,329件、fold 1 は18,513件。未観測 IP の比率は0.0816%と0.1122%、未観測の IP・アプリ組は1.0607%と1.0957%。累積 IP 件数だけでは期間をまたいで改善が続かなかった。IP・アプリ組の累積件数を加えた E03 が最良で、固定した選定規則で採用した。[P4 選定証跡](outputs/selection.json)

## P5 上位解法と P6 事前登録

- 1位の flowlight / komaki は、カテゴリとその組み合わせの前後クリック間隔や、今後1時間の頻度を使った。ほかにカテゴリ共起の埋め込みと負例抽出を用いた。[本人の発表資料](https://www.slideshare.net/slideshow/talkingdata-adtracking-fraud-detection-challenge-1st-place-solution/96888927)
- 2位の PPP は抽出後のデータで頻度・時差・ユニーク数などを組み合わせ、LightGBM とカテゴリの内積層を持つ NN を平均した。[本人の writeup](https://www.kaggle.com/competitions/talkingdata-adtracking-fraud-detection/writeups/ppp-is-already-in-use-2nd-place-solution-from-ppp)
- 18位のチームでは日ごとに集計する LightGBM のほか、過去期間の統計量に SVD を適用するモデルや、XGBoost などの異種モデルを混合した。[本人の writeup](https://www.kaggle.com/competitions/talkingdata-adtracking-fraud-detection/writeups/lake-side-18th-place-brief-solution-overview)

S00 は E03 の保存 OOF を同じ行順で再認証する。S01 は1位資料の1時間の頻度を、予測時刻を含まない過去1時間 [t−3600, t) の同一 IP 件数に置き換えて加える。ほかの設定と行は固定し、差0.0005以内は S00 を選ぶ。
