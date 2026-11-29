# #071 Carvana 車両マスク

## 評価設計

通常版の5,088枚を318台単位で３ fold に分割した。各 fold は106台、1,696枚で、16方向をすべて含む。完全重複・空マスクは０件。1,280×1,918 の元解像度マスクで画像ごとの Dice を計算し、その平均を主指標にする。

公式評価ページの RLE 説明は列優先だが、公式学習 CSV と GIF は行優先で全5,088枚一致した。列優先で一致したマスクは０枚。そこで実装は１始まり・行優先を採用した。 [評価ページ](https://www.kaggle.com/competitions/carvana-image-masking-challenge/overview/evaluation) · [公式データ](https://www.kaggle.com/competitions/carvana-image-masking-challenge/data)

## 採点の疎通

通常版 test 100,064枚と公式サンプルの ID 集合を照合した。１画素のダミー提出は Public と Private ともに 0.00000。各モデルの適合・CV・選定・export には保存された実験証跡を使う。
