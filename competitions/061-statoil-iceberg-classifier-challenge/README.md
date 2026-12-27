# #061 Statoil/C-CORE Iceberg Classifier Challenge

[公式ページ](https://www.kaggle.com/competitions/statoil-iceberg-classifier-challenge) ・ E Computer Vision ・ Standard ・ 難度3 ・ 計算負荷 S

衛星レーダー画像の2バンドと撮像時の入射角から、対象が氷山である確率を推定する。船舶との識別を扱う二値分類。2017-10-23〜2018-01-23、3,330チーム。Phase 2A で[旧 #061 Planet](../061-planet-understanding-the-amazon-from-space/README.md) から差し替えた。

## 進捗

- [x] P0. 公式データと定数提出による採点確認
- [x] 学習前に [Quality Gate v3](quality-gates.toml) の特性と不変条件を宣言
- [x] P1. 全量 EDA と自力仮説の事前記録
- [x] P2. リーク経路・検証分割・比較軸と選定規則の固定
- [x] P3. Baseline の CV と初回モデル提出
- [x] P4. 自力の比較実験と角度のみの対照
- [x] P5. 異なる上位解法を2〜3件調査
- [x] P6. 着眼点を1〜3件アブレーション
- [x] P7. 選定済みモデルの外部評価・エラー分析
- [x] P8. report.md と知見カード

## P0　採点経路

2026-12-28 JST。認証済み CLI で公式配布3本を確認し、[Phase 2A](../../docs/phase2a-selection.md) で取得した各 7z の SHA-256 を照合した。提出見本は列 id, is_iceberg、テストと同じ順の一意な8,424 ID、全確率0.5。見本そのものをファイル提出した。[提出60569063](p0-submission.json) は COMPLETE、Public・Private Log Loss はともに **0.69314**。表示値をそのまま記録した。モデルの選定・実験数には含めない。

## P1　全量で確認した分布

[監査 JSON](input-audit.json) は原本・展開ファイルのローカル観測ハッシュ、原順の各配列、画像対と分割を記録する。ID は文字列のまま扱い、各バンドは5,625要素を原順で75×75に復元した。全10,028件で元画素と float32 変換後の有限性を確認した。

| 項目 | 学習 | テスト |
|---|---:|---:|
| 行数 | 1,604 | 8,424 |
| 氷山 / 非氷山 | 753 / 851 | 非公開 |
| 入射角欠損 | 133 | 0 |
| 観測角度の範囲 | 24.7546〜45.9375 | 23.0805〜50.6618 |
| 観測角度の中央値 | 39.5015 | 40.3758 |
| 全画素の平均（バンド1 / 2） | −20.656 / −26.321 | −22.446 / −24.693 |
| バンド1 − バンド2 の平均 | 5.665 | 2.248 |
| バンド1の画像平均がバンド2を下回る件数 | 14（0.87%） | 2,516（29.87%） |

- 入射角の欠損133件は全て非氷山。観測された1,471件では氷山と非氷山の平均角度は39.250、39.289で近い。欠損を示す専用変数は渡さない。補完値の集中から欠損を間接的に識別できる可能性は残る。
- テストの552件は学習全体の観測角度範囲外。外側検証で各学習 fold の範囲外となるのは計2件。バンド差の分布も異なる。テストでの改善や分布差の原因は CV だけでは判断できない。テストの統計を標準化や検証行の除外に使わない。

## P2　重複と検証分割

[重複検査](src/groups.py) は float32 の2バンドの形状・値が完全一致する組を検出する。近似一致は90度刻みの回転と左右反転を組み合わせた8通りを調べる。各画像を5×5平均で15×15に縮小し、バンドごとに中心化・単位長化した後、2バンド平均相関が0.96以上の組を抽出する。同じ変換で元解像度の両バンドの相関がそれぞれ0.95以上なら近似一致とする。定数バンドは完全一致検査のみ。閾値未満の類似や平行移動、同一観測シーンの混入は排除できない。

全件で完全一致は0組。近似一致は学習内0組、学習とテスト間4組、テスト内12組。**学習内だけ**で重複関係の連結成分を作る。全件の照合は fold 確定後の診断に限り、テストを介した結合、ラベル転記、予測補正は行わない。

[分割](src/design.py) は d4-group-v1。氷山ラベルと角度欠損の組合せを層として、共通の multilabel_group_folds で5分割（seed 42）。現データは1,604群。学習・検証とも両クラスを含み、各行が検証に1回だけ登場する。ラベルは層化に使い、固定後の検証ラベルを学習・標準化・モデル調整に使わない。

| fold | 学習 | 検証 | 検証の氷山 | 検証の角度欠損 |
|---|---:|---:|---:|---:|
| 0 | 1,283 | 321 | 150 | 27 |
| 1 | 1,283 | 321 | 151 | 27 |
| 2 | 1,283 | 321 | 151 | 27 |
| 3 | 1,283 | 321 | 151 | 26 |
| 4 | 1,284 | 320 | 150 | 26 |

## 事前仮説と比較

| 入力 | 入射角なし | 入射角あり |
|---|---|---|
| 元の2バンド | E00 | E02 |
| 元の2バンドと差 | E01 | E03 |

1. H1　バンド間の強度差を明示すると、小型 CNN で相対的な応答を利用しやすくなり、E01 の Log Loss は E00 より低くなると予想する。差は元の2バンドから決定できるため、表現の比較となる。
2. H2　観測角度を加えると、角度に伴う画像の変動を区別でき、E02 が E00 を下回ると予想する。観測行だけでも改善するかを併記する。
3. H3　バンド差と角度が補い合うなら E03 は E01、E02 をともに下回る。両主効果に加え、差の差 (E03−E01)−(E02−E00) も報告する。単独効果の和を上回る改善なら負となる。

E04 は画像をゼロにして角度のみを渡す対照。画像なしでも欠損行に限って損失が小さくなるかを確認する。観測・欠損別、観測行のクラス別、fold 別、画像平均の大小関係別、学習角度範囲外の件数と損失差は補助診断。小標本から効果を断定しない。

## 共通設定と選定規則

- [特徴生成](src/features.py) では元の画素からバンド1−2を作り、外側学習行の画素平均と母標準偏差で各チャネルを標準化する。角度は学習行の観測中央値で補完し、同じ観測行の平均と母標準偏差で標準化する。分散ゼロなら除数は1。無効な入力は検査・標準化後にゼロにする。全候補とも画像3チャネルと角度1列。ID は特徴にしない。
- [事前計画](selection-plan.json) に CNN の幅、最適化、比較と診断を固定。3×3 Conv・BN・ReLU・最大プールを16、32、64チャネルで積み、空間平均と角度を連結する。AdamW、学習率0.001、weight decay 0.0001、batch 32、seed 42、float32、BCEWithLogitsLoss、20 epoch の最終重み。事前学習、拡張、early stopping なし。
- 生 logits を sigmoid 前に検査し、確率は有限かつ [0,1] に限定する。二値 Log Loss の計算時だけ float64 で [1e-15, 1−1e-15] に制限する。保存 OOF 全行の平均損失を再計算し、最小値から **0.001以内** の最初の候補を E00 → E01 → E02 → E03 順で選ぶ。小標本で僅差のときは入力の少ない構成、同数なら外部の角度情報を要しない構成を優先する。
- 僅差の候補には同じ画像群のペア bootstrap（2,000回、seed 43）で損失差の95%区間を併記する。勝者は変えない。初回提出 B00 は E00 と同設定の単独計画。B00、E04、P6、LB は主選定外。最終提出は選定後に全学習行で同じ epoch 数だけ再学習する。
- P3 の前に計画を 3656f6f で固定した。計算予算の目安は単一 GPU で1候補5 fold 合計2時間・VRAM 12 GiB、全量再学習1時間。実行不能なら部分結果を採用せず、記録を保持して再設計前に停止する。別 attempt の再実行は別 ID に保存する。
- [Quality Gate v3](../../docs/agent/experiment-quality-gates.md) の data_hash は監査 JSON の SHA-256。P3 で SourceSpec に学習入口を追加し、原本・行順・fold の確認と検証ラベルの摂動対照を予約内で実施する。実測結果は [振り返り](report.md) を参照。

## 再現

リポジトリ直下で実行する。7z 内部の data/processed を維持する。監査 JSON は再実行時に上書きせず照合する。提出見本を再送信する必要はない。

```powershell
$d = 'competitions/061-statoil-iceberg-classifier-challenge'
'train.json.7z','test.json.7z','sample_submission.csv.7z' |
    ForEach-Object { kaggle competitions download statoil-iceberg-classifier-challenge -f $_ -p "$d/data" }
Get-ChildItem "$d/data/*.7z" | ForEach-Object { 7z x -aos $_.FullName "-o$d/data" }
uv run python "$d/src/eda.py"
uv run pytest "$d/src" -q
kaggle competitions submissions statoil-iceberg-classifier-challenge -v
```

## 初回学習前の補足（選定外）

- [独立診断計画](diagnostic-plan.json) を採用する。RTX 4090 で主計画と同じ小型 CNN、分割 seed 42 のまま学習 seed 43・44 を各4構成、E00-s43 等の独立 ID で実行する。摂動再学習込みで各2 GPU 時間、計16 GPU 時間、VRAM 12 GiB 以内。失敗時は記録を残して停止する。seed 42 の主選定には混ぜない。
- 同じ seed 内で毎回モデルを同じ初期状態から作り、独立した順序用乱数で各 epoch の行順を固定する。初期パラメータ、順序のハッシュ、入力幅、パラメータ数を折ごとに比較する。
- D00 は分析時に各 fold の学習側氷山率を検証側へ割り当て、全行・角度観測行・欠損行で E04 と比べる。選定には使わない。
- JSON の画素は変換前に全要素が整数または浮動小数であることを検査し、bool 混在も拒否する。原本と変換後の配列はそれぞれ P2 のハッシュで照合する。

## P3 以降の再現と監査

新規環境での実行順。P5 の調査は E04 までの自力比較後に行った。CUDA、決定論的演算、TF32 無効で実行する。乱数は各 fold のモデル初期化とミニバッチ用に独立にリセットする。

```powershell
uv run python "$d/src/experiment.py" --recipe E00 B00
uv run python "$d/src/finalize.py" baseline select export
uv run python "$d/src/experiment.py" --recipe E01 E02 E03 E04
uv run python "$d/src/experiment.py" --recipe E00 E01 E02 E03 --seed 43 44
uv run python "$d/src/replicate.py"
uv run python "$d/src/finalize.py" final select export
uv run python "$d/src/analysis.py" write
```

選定記録・分析記録がある環境では生成先を空にするための別作業コピーを用意し、元の証跡を上書きしない。既存の保存物がある場合、`--attempt r2` は別 ID での CV 専用。再選定には独立の計画と出力先が必要。

既存証跡の読み取り専用検査には、公式原本、全 CV の保存物、両 export が必要。通常の合成テストだけで保存物や公式履歴を検証済みとはしない。

```powershell
uv run python "$d/src/analysis.py" verify
uv run python "$d/src/receipts.py"
# 公式再照会が必要な場合（認証済み Kaggle SDK の Python で実行）
python "$d/src/official.py" > "$d/outputs/recheck.json"
uv run python "$d/src/receipts.py" --snapshot "$d/outputs/recheck.json"
```

[提出記録](submissions.json) と [公式一覧の抜粋](official.json) を照合し、各勝者、選定・export・CSV の SHA-256、提出番号、ファイル名・サイズ、日時、説明、状態、両スコアと実験ログの Private を検査する。CSV のハッシュは提出説明にも付記した。API は受信した CSV 自体のハッシュを返さないので、リモート側のバイト一致は独立に証明できない。

## 結果

[選定記録](selection.json) の E03 は OOF 0.360740、Public 0.46678、Private 0.49503。初回 B00 は OOF 0.389419、Public 0.32616、Private 0.34160。外部評価で順序が逆転した。選定の変更や再提出は行っていない。[分析記録](analysis.json) と [振り返り](report.md) に仮説別・学習 seed 別の結果を示す。
