# #080 UW-Madison GI Tract Image Segmentation 振り返り

## 検証する問い

腹部 MRI の前後 1 スライスを使うと、未見患者の臓器分割で境界の欠落が減るか。中心スライスだけを使う U-Net と同一患者分割で比較する。損失の変更と入力解像度の変更も、それぞれ Baseline と比較する。

## 採点と検証設計

採点疎通用の全空マスクは Kaggle の Public / Private でともに 0.00000 を記録した。公式データ 85 患者の全撮像日を患者単位にまとめ、4-fold の検証に使用する。

CV の 3D Hausdorff はローカル近似を使う。外部評価との比較では、評価対象の差と Hausdorff の集約・空マスク規約の差を考慮する。ローカル採点の定義は [README](README.md) に記録した。

## 実験結果

Baseline E00 のローカル OOF は 0.581107。fold 0–3 は 0.577000 / 0.572494 / 0.578022 / 0.596044。保存したマスクからの再採点を経て公開した。

近傍スライスを使った E01 は合成 OOF が 0.578989。陽性スライスの Dice は、3 臓器・2 面積帯の全組み合わせで上がった。小腸の 1–999 画素では 0.23791 から 0.31235。一方、正解が空の小腸スライスにマスクを出す割合は 9.24% から 13.53% に増えた。患者等重みの Dice 差は +0.01293、患者単位ペア bootstrap の 95% 区間は [+0.01015, +0.01591]。この区間の対象は Dice で、合成指標の差は −0.002118。

BCE に soft Dice を加えた E02 は 1–999 画素の陽性領域で 3 臓器すべての再現率が上がった。小腸では 0.27734 から 0.47098。小腸の空マスクに対する偽陽性は 9.24% から 18.86% に増加した。全スライス・臓器の Dice は 0.15942 から 0.17517 に上がったが、撮像日・臓器の HD スコアは 0.86223 から 0.80352 に下がり、合成 OOF は 0.552178 になった。

解像度を上げた E03 の合成 OOF は 0.569230。E00 より 0.011877 低く、全 fold で低下した。

## 上位解法

- 2 位は陽性スライスの判定と分割を二段階に分け、2.5D と 3D のモデルを併用した。[参加者本人の解法記事](https://www.kaggle.com/competitions/uw-madison-gi-tract-image-segmentation/writeups/rist-cv-team-2nd-place-solution)
- 3 位は検出モデルで画像を切り出し、2.5D の分類・分割モデルを使った。後処理では連続する陽性・陰性予測から範囲を判定した。[参加者本人の解法記事](https://www.kaggle.com/competitions/uw-madison-gi-tract-image-segmentation/discussion/337468)
- 103 位は事前学習済み Transformer を使う単段の 2.5D 分割に、水平反転の TTA と fold 平均を組み合わせた。[参加者本人の解法記事](https://www.kaggle.com/competitions/uw-madison-gi-tract-image-segmentation/writeups/ait-hobby-team-transformer-based-solution-what-was)
