# #079 HuBMAP - Hacking the Human Vasculature

深さは Standard。腎臓の PAS 染色組織画像から、微小血管のインスタンスを検出する。[公式ページ](https://www.kaggle.com/competitions/hubmap-hacking-the-human-vasculature)

## P0 提出経路

2026-12-10 に非公開 Notebook `kumite-079-p0-dummy` の版 2 を Code Competition に提出した。提出名は `Kumite 079 P0 dummy v2`。各テスト TIFF の ID と寸法を読み、公式サンプルのマスクを各タイルに再利用した。Kaggle CLI の提出一覧で COMPLETE、Public 0.000、Private 0.000 を確認した。

評価は単一クラスの Open Images AP。元解像度のマスク IoU 閾値は 0.60。

## P1–P2 実験設計

公式メタデータ上の Dataset 1 はスライド 1 の 270 タイルとスライド 2 の 152 タイルから成る。片方のスライド全体を検証にする 2-fold を使う。Dataset 2 を加える場合も、同じ検証スライドに由来するタイルは学習に含めない。採点対象は検証側 Dataset 1 の `blood_vessel` インスタンス。

| レシピ | 基準からの変更 | 事前仮説 |
| --- | --- | --- |
| E00 | COCO 初期化 Mask R-CNN、384 px、Dataset 1 | 比較基準 |
| E01 | 512 px | 細い血管の見逃しが減る |
| E02 | 学習側の Dataset 2 を追加 | 追加アノテーションで AP が上がる |
| E03 | 学習時の水平反転を追加 | スライド間の AP の差が縮まる |

全候補で seed 42、同一分割と更新ステップ数を使う。候補順は `selection.toml` に固定し、AP が完全に同点ならその順を優先する。

## 進捗

- [x] P0. ダミー提出の採点
- [ ] P1. 全学習画像での EDA、重複・座標監査
- [ ] P2. 分割の証跡と Quality Gate v3 の確定
- [ ] P3. Baseline CV
- [ ] P4. 事前仮説の比較実験
- [ ] P5–P6. 上位解法の調査と追加検証
- [ ] P7–P8. 最終提出、エラー分析、報告書と知見カード
