# #071 Carvana Image Masking Challenge

深さは **Standard**。車両の写真から車体マスクを推定し、元画像単位の平均 Dice で比較する。専用ブランチは `codex/comp-071-carvana-image-masking-challenge`。PR #57 を含む `origin/main`（`2a9c195`）から分岐した。 [公式評価](https://www.kaggle.com/competitions/carvana-image-masking-challenge/overview/evaluation)

## P0–P2　採点と分割

- 通常版の train・test、教師 GIF、教師 RLE、提出サンプルの ZIP を取得対象にした。計約8.80 GB、取得前の空き約258 GB。HQ と車両メタデータは対象外。ダミー `#071 P0 single pixel` は Public・Private ともに 0.00000。 [公式配布](https://www.kaggle.com/competitions/carvana-image-masking-challenge/data)
- 評価ページは列優先と説明するが、配布 RLE と GIF の比較では **１始まり・行優先で5,088/5,088件一致、列優先では０件**。実装では配布マスクから検証した行優先を使用する。
- 318台×16方向の5,088画像。画像・GIF は1280×1918。空マスクと完全重複画像は０件。方向別平均前景率は15.11〜23.78%。
- `vehicle-group-v1` は車両単位の３ fold（各1,696画像、seed 42）。完全重複が存在する場合は車両を同じ成分へ束ねる。

## P3–P4　事前登録

E00 は入力384×576、小型４段 U-Net、初段16チャネル、AdamW（学習率0.001）、batch 8、８ epoch、BCE、seed 42。拡張なし。最終 epoch の確率を元の解像度に戻して閾値0.5で二値化する。

| Run | E00 との差 | 事前仮説 |
|---|---|---|
| E01 | 左右反転 TTA | 撮影方向による局所的な誤りが減る |
| E02 | 学習・推論の入力を512×768に変更 | ミラーや屋根の近くで境界誤りが減る |
| E03 | BCE と soft Dice の等重み平均 | マスク全体の重なりが改善する |

最良値から0.001以内で E00、E01、E03、E02、P6 候補の順に採用する。
