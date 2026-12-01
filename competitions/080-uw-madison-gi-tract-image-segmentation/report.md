# #080 UW-Madison GI Tract Image Segmentation 振り返り

## 検証する問い

腹部 MRI の前後 1 スライスを使うと、未見患者の臓器分割で境界の欠落が減るか。中心スライスだけを使う U-Net と同一患者分割で比較する。損失の変更と入力解像度の変更も、それぞれ Baseline と比較する。

## 採点と検証設計

採点疎通用の全空マスクは Kaggle の Public / Private でともに 0.00000 を記録した。公式データ 85 患者の全撮像日を患者単位にまとめ、4-fold の検証に使用する。

CV の 3D Hausdorff はローカル近似を使う。外部評価との比較では、評価対象の差と Hausdorff の集約・空マスク規約の差を考慮する。ローカル採点の定義は [README](README.md) に記録した。

## 実験結果

Baseline E00 のローカル OOF は 0.581107。fold 0–3 は 0.577000 / 0.572494 / 0.578022 / 0.596044。保存したマスクからの再採点を経て公開した。

近傍スライスを使った E01 は合成 OOF が 0.578989。陽性スライスの Dice は、3 臓器・2 面積帯の全組み合わせで上がった。小腸の 1–999 画素では 0.23791 から 0.31235。正解が空の小腸スライスにマスクを出す割合は 9.24% から 13.53% に増えた。患者単位ペア bootstrap では、患者等重みの Dice 差は +0.01293（95% 区間 [+0.01015, +0.01591]）、合成指標の差は −0.002118（95% 区間 [−0.00593, +0.00182]）だった。

BCE に soft Dice を加えた E02 は 1–999 画素の陽性領域で 3 臓器すべての再現率が上がった。小腸では 0.27734 から 0.47098。小腸の空マスクに対する偽陽性は 9.24% から 18.86% に増加した。全スライス・臓器の Dice は 0.15942 から 0.17517 に上がったが、撮像日・臓器の HD スコアは 0.86223 から 0.80352 に下がり、合成 OOF は 0.552178 になった。

解像度を上げた E03 の合成 OOF は 0.569230。E00 より 0.011877 低く、全 fold で低下した。撮像日・臓器の HD スコアは 0.86223 から 0.85348、全スライス・臓器の Dice は 0.15942 から 0.14286 に下がった。高解像度側でも更新回数は据え置いた。

## 上位解法

- 2 位は陽性スライスの判定と分割を二段階に分け、2.5D と 3D のモデルを併用した。[参加者本人の解法記事](https://www.kaggle.com/competitions/uw-madison-gi-tract-image-segmentation/writeups/rist-cv-team-2nd-place-solution)
- 3 位は検出モデルで画像を切り出し、2.5D の分類・分割モデルを使った。後処理では連続する陽性・陰性予測から範囲を判定した。[参加者本人の解法記事](https://www.kaggle.com/competitions/uw-madison-gi-tract-image-segmentation/discussion/337468)
- 103 位は事前学習済み Transformer を使う単段の 2.5D 分割に、水平反転の TTA と fold 平均を組み合わせた。[参加者本人の解法記事](https://www.kaggle.com/competitions/uw-madison-gi-tract-image-segmentation/writeups/ait-hobby-team-transformer-based-solution-what-was)

## 孤立マスク抑制

P4 は全候補の OOF を再採点し、E00 を選んだ。再学習した S00 の OOF は E00 とファイルハッシュが一致した。S01 は S00 の同じ撮像日・同じ臓器について、前後の連番に陽性予測がないマスクだけを空にした。合成 OOF は 0.581107 から 0.583143 に改善し、4 fold とも同じ向きだった。

合成スコア差 +0.002036 の患者単位ペア bootstrap 95% 区間は [+0.00133, +0.00285]。全スライス・臓器の Dice は 0.15942 から 0.15938、撮像日・臓器の HD スコアは 0.86223 から 0.86565。空の予測対象に対する偽陽性率は全臓器で下がり、胃では 5.40% から 4.78%。小面積の陽性領域の再現率は全臓器でわずかに低下し、小腸では 0.27734 から 0.27710 だった。

最終選定では保存 OOF から S00 と S01 を再採点し、S01 を採用した。`outputs/selection-p6.json` の SHA-256 は `aa25baef8b6b103181204d9af7d7b62d9f6b942a8b0d7ebee71f5df664060906`。

## 最終 export

S01 の fold 4 本の確率を平均し、元の画像寸法に戻してから閾値 0.5 で二値化し、孤立マスクを抑制する。重みを埋め込んだ `final-080` は Kaggle のソース上限 1 MB を超えたため、重みを非公開 Dataset に分けた `final-080-v2` を公開した。Notebook は各チェックポイントを SHA-256 で検証する。実 MRI 128 スライスを使って Notebook を実行し、384 行の行 ID・順序と RLE を検証した。

`final-080-v2/export_evidence.json` の SHA-256 は `8acffaceda91c227ace2655865bbd1d50878498511c23d854fc31b71ccc2c617`。

## 外部評価

Kaggle は `final-080-v2` の `shion5/kumite-080-final` v1 を Late Submission 59172470 として採点した。Public は 0.74373、Private は 0.73545。`experiments.jsonl` の S01 の `late_score` に Private を記録した。[Kaggle 提出履歴](https://www.kaggle.com/competitions/uw-madison-gi-tract-image-segmentation/submissions)

患者単位 CV は未見患者への一般化を評価する。公式テストには未見患者のほか、学習に含まれる患者の後日の撮像も含まれる。Private はローカル OOF より約 0.152 高い。評価集合、HD の実装、単一 fold 予測と fold 平均の差が重なるため、それぞれの寄与は未特定。外部採点は選定済みの S01 に対して行ったため、孤立マスク抑制の改善幅は OOF で確認した。[Kaggle データ仕様](https://www.kaggle.com/competitions/uw-madison-gi-tract-image-segmentation/data)

知見は K042、K063、K068 に記録した。

## レビュー後の監査

E00 と S00 は保存 OOF と 4 fold のチェックポイントの SHA-256 が一致した。レビュー後は保存 run を Quality Gate で照合して分析し、当時のスコア、選定、Kaggle 提出を維持する。再学習 run にはデータマニフェスト、Python、PyTorch、CUDA、cuDNN、GPU、BF16 の設定を構造化して記録する。レビュー時の実機は Python 3.12.9、PyTorch 2.14.1+cu130、CUDA 13.0、cuDNN 9.24.0、RTX 4090 で BF16 を使用した。

同一 PNG で患者を結ぶと、85 患者はすべて単独の連結成分だった。再標本化の単位を CV と同じ連結成分に揃えても、このデータでの独立単位は患者と一致する。

正解が非空の撮像日・臓器は 822 組中 821 組だった。全空予測のローカル合成スコアは 0.000729927 で、Kaggle のダミー提出は 0.00000。評価対象と規約に差があり、この比較だけでは公式の空マスク規約は特定できない。
