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

P4 の OOF Dice は E00 0.988971、E01 0.988445、E02 0.984198、E03 0.992952。固定設定では高解像度化で全体 Dice が低下し、損失変更が最も改善した。

## P5–P6　上位解法と最終候補

- １位チームは境界に応じた画素の重みづけ、モデル平均、低信頼領域の補正を使った。 [本人インタビュー](https://medium.com/kaggle-blog/carvana-image-masking-challenge-1st-place-winners-interview-78fcc5c887a8)
- 11位 Sukjae Cho は低解像度の粗いマスクと、境界タイルを扱う２段目のモデルを組み合わせた。本人の発表には５位の穴埋め後処理も紹介されている。 [本人の発表資料](https://forums.fast.ai/uploads/default/original/2X/9/9db0efb1be3122448432b65eeac302bfaba4d7e0.pdf)

E04 は E00 の二値マスクのうち、端に接しない500画素以下の４近傍背景成分を埋める。車体内の小さな欠落を減らす仮説を検証する。今回の再検証では、学習設定が同じ重みを指紋照合のうえ再利用し、最終候補用の新しい run ID で元解像度 OOF を再生成する。対応する重みの依存先は実験ログに記録する。

## 最終評価

採用は E03-final（BCE と soft Dice の等重み平均）。OOF Dice は 0.992952、Kaggle Public は 0.99389、Private は 0.99362。E00 の Private 0.99248 から +0.00114。 [実験レポート](report.md)

## 再現手順

通常版の５つの ZIP を `data/` に配置し、リポジトリのルートで実行する。ZIP から直接読み込む。キャッシュは `outputs/cache/` に世代別で生成する。前処理変更後はキャッシュを再生成する。`-repro` は同梱の実験ログで未使用の ID。

旧選定記録と提出はコミット `3ef6c21` までの入力識別子に対応する。現行コードでの新規選定・export は、前処理とキャッシュを含む新しい識別子で CV から実行する。旧 OOF の診断専用コマンドは `uv run python "$d/src/compare.py" E00-final E02-final --historical --worst-sheet "$d/outputs/e02-fold2-worst.png"`。

```powershell
$d = 'competitions/071-carvana-image-masking-challenge'
$plan = "$d/plan-repro.json"
$receipt = "$d/outputs/selection-repro.json"
uv run python "$d/src/data.py"
if ($LASTEXITCODE) { throw '公式データの照合に失敗' }
uv run python "$d/src/run.py" cv --plan $plan
if ($LASTEXITCODE) { throw '学習または OOF 公開に失敗' }
uv run python "$d/src/compare.py" E00-repro E01-repro E03-repro E02-repro E04-repro
if ($LASTEXITCODE) { throw '再採点または比較に失敗' }
uv run python "$d/src/run.py" select --plan $plan --receipt $receipt
if ($LASTEXITCODE) { throw '選定に失敗' }
uv run python "$d/src/run.py" export --plan $plan --receipt $receipt --export-id final-repro
if ($LASTEXITCODE) { throw '提出 CSV の生成に失敗' }
```

### 共通 U-Net・RLE への移行確認

旧実装と共通実装を比較し、102個の合成マスクで RLE 文字列と復号後の画素が一致した。旧 U-Net の重みを共通 U-Net に strict モードで読み込み、同じ入力の出力が完全一致することを確認した。保存 OOF の再採点も E00-final 0.9889708134、E03-final 0.9929517380、E02-final 0.9841983581 で実験ログと一致した。

新規 CV のキャッシュ来歴には共有 RLE の指紋を含める。重み再利用の指紋は実際にインポートされた共有 U-Net とそのブロックの定義を追跡する。旧 OOF の診断には上記の `--historical` を使う。
