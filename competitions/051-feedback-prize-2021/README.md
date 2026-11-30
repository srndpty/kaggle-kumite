# #051 Feedback Prize – Evaluating Student Writing

深さ **Standard**。作文内の７種類の談話区間を抽出する。同じ単語スコアから BIO 遷移を制約すると、区間単位 macro F1 が改善するかを検証する。

[公式概要・指標](https://www.kaggle.com/competitions/feedback-prize-2021/overview/description) · [公式データ](https://www.kaggle.com/competitions/feedback-prize-2021/data)

## P0–P2

- PR #61 のマージを含む `origin/main` の `2e32339` から専用ブランチを作成した。
- 公式 ZIP は 33,952,179 バイト、展開対象は 104,416,035 バイト。5 GiB を上限とし、本文・公式注釈・サンプルだけを使用する。
- オフライン CPU Notebook の v1 は入力マウントのパス違いでヘッダーのみを提出し、Public・Private はともに 0.000。v2 は公式テストの公開５作文すべてに先頭語の Claim を出力し、同じ形式で Late Submission に提出した。
- `predictionstring` と空白分割を使用する。正規化した本文ハッシュで作文を束ね、最多区間クラスで層化した３ fold（seed 42、`essay-group-v1`）。著者・課題単位の汎化は未検証。
- 区間一致は重複が双方向とも0.5以上。競合は大きい側の重複率、次いで小さい側の重複率を降順とし、同率は正解・予測の順に解消して一対一で照合する。公式説明は同率の順序を指定していない。

## P3–P4 事前計画

| Run | E00 からの変更 | 仮説 |
|---|---|---|
| E00 | 現在語と前後１語、ハッシュ次元 2¹⁷、SGD log loss、５周、64作文バッチ、seed 42 | 語の出現位置と前後語で談話区間を抽出できる |
| E01 | BIO 制約付き Viterbi 復号 | 孤立した I による余分な区間が減る |
| E02 | 先頭・末尾２〜４文字を追加 | 語形が似た単語に手掛かりを広げられる |
| E03 | 文書内位置の10分位と段落境界を追加 | 冒頭・結論の区間を検出しやすくなる |

採用順は E00、E01、E03、E02、P6 候補。許容差 0.002。
