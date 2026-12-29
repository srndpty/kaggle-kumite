# 知見カード

100コンペを通して「何がわかったか」を、手法・原理ごとに1枚のカードにまとめる。
実験ログ（各コンペの `experiments.jsonl`）が「何を実行したか」の証跡なのに対し、カードは
「どの条件で何が有効だったか、どこまで一般化できるか」を書く。

Phase 3 の監査時点は112枚。Phase 4 終了時は K113 を追加して113枚。

## 運用

- ファイル名は `K###-<slug>.md`。番号は作成順
- 同じ知見を別コンペで再確認したら、新しいカードを作らず「証跡」に行を足す。反例も同じカードに書き、「適用条件」を更新する
- 実測していない一般化は「未検証」に書き、「適用条件」には書かない
- 状態: `仮説`（1件で観測）/ `再現`（2件以上で同じ向き）/ `条件付き`（反例あり、条件を特定済み）

## 書式

```markdown
# K###: <手法・原理の名前>

- 状態: 仮説 / 再現 / 条件付き
- 分類: 検証 / 特徴量 / モデル / アンサンブル / 較正 / 前処理 など

## 仮説
## 観測
## 適用条件
## 未検証
## 次の検証機会
## 証跡

| コンペ | run | 結果 |
|---|---|---|
```

## 一覧

| カード | 状態 | 要旨 |
|---|---|---|
| [K001](K001-oof-vs-fold-average.md) | 条件付き | OOF（単一モデル）と提出（fold 平均）は別物。Otto では平均で約 -0.02、NN の State Farm では -0.13（学習し直しの 1 本は Private +0.073）。時系列分割では平均が逆効果で、学習し直しが良い（Rossmann 約 0.004、Recruit 0.038）。#027 は Public +0.0036・Private −0.0048 と向きが分かれた |
| [K002](K002-calibrate-on-submission-form.md) | 再現 | 較正は提出と同じ形の予測で決める。単一モデルの OOF で決めると平均予測には効きすぎ、逆効果になる（Otto +0.0009、State Farm +0.028） |
| [K003](K003-monotone-transform-by-model.md) | 条件付き | log1p は線形モデルには効くが、木モデルと標準化した MLP には効かなかった |
| [K004](K004-cross-fold-label-leak.md) | 仮説 | 全行で作った OOF 特徴を後段の CV に使うと、外側の検証ラベルが学習側に入る |
| [K005](K005-stacking-diversity.md) | 仮説 | 単体で弱くても誤り方の違うモデル（kNN・ExtraTrees・MLP）はスタッキングで効く。#039 では画像と点列の単純平均で MAP@3 +0.0195（同点の 2 モデル） |
| [K006](K006-class-wise-knn-distance.md) | 仮説 | クラス別の最近傍距離は、意味の伏せられた特徴でも強い手がかりになる |
| [K007](K007-time-split-vs-random-split.md) | 再現 | 未来を予測する問題では、ランダム分割は 0.025〜0.045 楽観的。特徴量の採否が変わることもある（Rossmann は逆転、Recruit は逆転せず） |
| [K008](K008-reproduce-information-cutoff-in-validation.md) | 再現 | 検証でも「その時点で分かる情報の範囲」を test と同じにする（予定・予約の打ち切り）。予約は学習行にも打ち切りを入れる。ラベル由来の統計量は学習行では直前まで使う |
| [K009](K009-log-target-for-relative-error.md) | 再現 | 相対誤差・対数誤差の指標では、目的変数を log にして学習する（RMSPE -0.009、RMSLE -0.032） |
| [K010](K010-map-rare-days-to-common-days.md) | 仮説 | 祝日のような少数の特殊な日は、土曜などの普通の日に対応付けると学べる |
| [K011](K011-group-split-vs-random-split.md) | 条件付き | State Farmのランダム分割は19〜30倍楽観的。SpeechではAccuracyがグループ0.8563・ランダム0.7154と逆方向で、差の大きさ・方向は条件依存 |
| [K012](K012-test-neighbour-averaging.md) | 仮説 | test の中の近傍と予測を平均すると logloss が下がる（State Farm Private -0.050）。OOF では効果を 2 倍に見積もる |
| [K013](K013-categorical-splits-vs-numeric.md) | 仮説 | 名義カテゴリの数値扱いがLightGBMのカテゴリ分割より良かった（Porto Seguro、3 seed平均Gini +0.016054）。#029 の BiLSTM でも物理量の R・C は数値の方が one-hot より良い（MAE −0.0023） |
| [K014](K014-ranking-vs-probabilities.md) | 再現 | 順位と確率を分けて評価する。Porto Seguroの重み付けは両方悪化、JigsawではAUC改善でもLogLossは約2倍へ悪化 |
| [K015](K015-feature-group-ablation.md) | 条件付き | 特徴群の除外で Porto Seguro の Gini と MoA の Log Loss は改善。Mercedes-Benz では R² が悪化 |
| [K016](K016-character-features-in-text.md) | 再現 | 文字3〜5-gram 追加で #041 の macro AUC が約 +0.0052、#048 の範囲抽出の Jaccard が +0.00707、#042 の属性別 AUC を含む合成スコアが +0.01954 |
| [K017](K017-customer-history-aggregation.md) | 再現 | #004 の履歴集約で AUC 約 +0.0056〜+0.0057、#005 の過去申込件数・経過日数で平均安定性スコア +0.00512 |
| [K018](K018-recent-history-aggregation.md) | 仮説 | Home Creditで全期間借入集約に直近365日集約を追加し、2 seedでAUC +0.000788 / +0.001562 |
| [K019](K019-fine-grained-supervision-cv-vs-external.md) | 仮説 | Speechの31クラス学習は2seedのCV Accuracyが約+0.04だがPrivateは-0.00529。内部改善が外部へ再現しない例 |
| [K020](K020-quantile-bins-for-additive-effects.md) | 仮説 | Santander では数値特徴を分位点ビンに置換すると、ロジスティック回帰の OOF AUC が +0.02516 |
| [K021](K021-value-frequency-in-numeric-features.md) | 仮説 | Santander では値の出現回数追加で OOF AUC +0.00554、反復値を残した列の追加で +0.00473 |
| [K022](K022-product-holdings-for-ranking.md) | 仮説 | #034 で前月保有商品に条件付けて順位付けすると MAP@7 が +0.00415。#033 では購入履歴を先頭に置くと MAP@12 +0.01714、共購入で +0.00179 |
| [K023](K023-horizontal-flips-for-segmentation.md) | 再現 | 左右反転は #070 と #059 の OOF を改善。#077 の細胞インスタンス分割では学習時反転で OOF AP −0.00329 |
| [K024](K024-extreme-value-mixture-regression.md) | 仮説 | Elo でまれな極端値が二乗誤差の約78%を占めた。同じ特徴での群別回帰の確率加重は OOF RMSE +0.00217 |
| [K025](K025-identity-weighting-bias-auc.md) | 仮説 | #042 の属性言及ありの陰性を2倍に重み付けすると、OOF BPSN は +0.05288、BNSP は −0.04093 |
| [K026](K026-image-summary-with-tabular.md) | 仮説 | #016 の掲載表に幅・高さ・縦横比・明度などの画像統計を追加すると OOF QWK +0.01143 |
| [K027](K027-qwk-threshold-calibration.md) | 仮説 | #016 の内側 OOF 閾値調整で QWK +0.11453、2段階以上の誤分類率は15.87%から24.35% |
| [K028](K028-evaluate-all-hierarchy-levels.md) | 再現 | #021 の点予測と #022 の分位点予測で、商品×店舗の損失と12階層平均の順位が逆転した |
| [K029](K029-round-count-quantiles.md) | 仮説 | #022 の商品×店舗で分位点を丸めると WSPL が 0.30587 → 0.29824、50%区間の被覆率が 58.13% → 73.22% |
| [K030](K030-missing-value-ablation.md) | 仮説 | #010 の数値欠損処理と #023 の気象欠測フラグで明確な改善なし |
| [K031](K031-absolute-loss-for-mae.md) | 仮説 | #014 の時系列 CV で LightGBM の学習損失を二乗誤差から絶対誤差に変えると MAE が 0.07284 → 0.06913。#029 では逆に L2 が −0.0211 良い（反復回数の上限に到達、収束差と未分離） |
| [K032](K032-class-weighting-and-per-class-recall.md) | 条件付き | #059 でクラス頻度の逆平方根を損失に掛けると Accuracy +0.02383（クラス別効果は混在）。#087 の 264 種音響認識では逆平方根サンプラーで希少種 AP +0.00759 の一方、頻出種 AP −0.00934 で全体 padded cMAP5 −0.00632 |
| [K033](K033-shrink-probabilities-to-label-priors.md) | 仮説 | MoA で個別確率をラベルの出現率へ 10% 縮小すると、希少ラベル帯の OOF Log Loss が 0.005034 → 0.004564 |
| [K034](K034-nms-threshold-for-dense-detection.md) | 再現 | 抑制幅を変えると誤検出と見逃しが逆方向に変わった。#062・#074 は空間、#090 は時間方向で確認 |
| [K035](K035-staged-noisy-supervision.md) | 仮説 | #084 の弱ラベル使用量を揃えると、noisy の後に curated で学習した構成が混合学習より OOF lwlrap +0.01083 |

| [K036](K036-periodic-local-time.md) | 仮説 | #090 で現地時刻を1日周期で符号化すると、系列単位3-fold の OOF AP が +0.049922 |
| [K037](K037-summary-source-overlap.md) | 仮説 | #050 で原文と要約の語句一致率を加えると、課題単位 OOF MCRMSE が 0.85492 → 0.75594 |
| [K038](K038-retrieval-vs-reranking.md) | 条件付き | 候補固定の再ランキングで #058 の MAP@25 +0.01279、#037 の平均 F1 +0.07892、#033 の MAP@12 +0.00467。候補 Recall の改善は最終指標に対応しないことがある（K050） |
| [K039](K039-sensor-event-window-length.md) | 仮説 | #091 の過去3秒窓は過去1秒窓より Turn AP +0.03172、StartHesitation AP −0.00870 |
| [K040](K040-l1-for-original-scale-mae.md) | 仮説 | #011 で元尺度 L1 は L2 より全体 MAE が 29.02 改善し、実測上位 1% の MAE は悪化 |
| [K041](K041-patent-peer-similarity.md) | 仮説 | #054 で同じ anchor・CPC の他候補の類似度を加えると OOF Pearson +0.00118 |
| [K042](K042-empty-vs-positive-mask-dice.md) | 再現 | #072 と #080 で Dice loss が陽性の分割を改善した一方、空マスクの誤検出が増え、全体指標が低下 |
| [K043](K043-weather-by-meter.md) | 仮説 | #023 の気象追加は全体 RMSLE −0.068107。冷水・蒸気・温水は改善し、電力は +0.03759 |
| [K044](K044-recency-weighting-and-weekly-gini.md) | 仮説 | #005 の新しさ重視の学習重みは3窓平均安定性スコア −0.04699。最初の窓で週別 Gini の低下が大きくなった |
| [K045](K045-measurement-error-weighting.md) | 仮説 | #094 で除外 CV −0.01871・逆分散重み −0.02467（Private は優劣逆転）。#097 でも関連手法（全配列 SNR 連続重み付きレシピ）で CV −0.000258（方向一致・tolerance 内） |
| [K046](K046-base-pair-probability-features.md) | 仮説 | #094 で bpp 集約特徴は CV −0.00814・Private −0.00839。#097 でも関連手法（配列由来 2D 対合可能行列の Attention Bias）で CV −0.000936 / −0.002640（方向一致） |
| [K047](K047-fold-local-pseudo-labels.md) | 仮説 | #094 で fold 内教師の疑似ラベルは CV −0.00565、Private −0.00226 |
| [K048](K048-collection-round-shift-vs-length.md) | 仮説 | #094 は CV ≈ Public だが Private は約 0.12 悪い。長さ外挿の位置はむしろ誤差が小さく、別の収集ラウンドが主因 |
| [K049](K049-short-window-realized-volatility.md) | 仮説 | #025 で直近300秒・150秒の板 RV を10分 RV に加えると OOF RMSPE −0.01134 |
| [K050](K050-candidate-count-vs-ranker.md) | 再現 | #033 と #040 で候補幅と教師グループの効果を分離。#040 は教師固定で候補40→100件にすると加重 Recall@20 +0.00122、候補固定で教師を広げると −0.00020 |
| [K051](K051-band-limit-waveform-classification.md) | 仮説 | #092 の 1D CNN で 25〜500 Hz の帯域制限を加えると OOF AUC 0.50067 → 0.72396 |
| [K052](K052-multi-detector-waveform-input.md) | 仮説 | #092 の帯域制限・白色化した波形で、1 検出器から 3 検出器に増やすと OOF AUC 0.73009 → 0.78815 |
| [K053](K053-upper-tail-waveform-amplitude.md) | 仮説 | #031 で絶対振幅の上位分位点を追加すると OOF MAE −0.05967、残り 0〜2 秒の窓では −0.18771 |
| [K054](K054-field-specific-text-features.md) | 仮説 | #047 でタイトル・質問本文・回答の単語 TF-IDF を分けると OOF 平均 Spearman +0.03297 |
| [K055](K055-empirical-quantile-rank-ties.md) | 仮説 | #047 の分位点写像は OOF 平均 Spearman +0.01293。改善は綴りの1項目に集中 |
| [K056](K056-whitespace-bridging-for-spans.md) | 仮説 | #055 の文字区間抽出で、陽性トークン間の空白を補うと OOF micro-F1 が 0.76145 → 0.80106 |
| [K057](K057-instance-mask-retained-area.md) | 仮説 | #077 で重複除去後に元面積の半分未満となった候補を棄却すると、OOF AP が 0.21658 → 0.23275。偽陽性 −8,136 件、偽陰性 +152 件 |
| [K058](K058-negative-subsampling-for-rare-positives.md) | 仮説 | #069 の LightGBM は学習 fold の陽性対陰性を 1:5 にすると OOF pAUC 0.02018 → 0.15543。確率 0/1 への飽和も解消 |
| [K059](K059-hard-negatives-for-audio-tags.md) | 仮説 | #085 で弱い背景窓の半数を種別の誤検出窓に置換すると OOF lwlrap 0.347081 → 0.305969 |
| [K060](K060-other-discourses-as-context.md) | 仮説 | #052 で対象論証に同じエッセイの他の論証を加えると OOF LogLoss 0.805329 → 0.751580 |
| [K061](K061-label-availability-in-temporal-validation.md) | 仮説 | #036 では学習ラベルの観測期間が翌月の特徴量締切を越えた |
| [K062](K062-song-frequency-and-temporal-generalization.md) | 仮説 | #035 の楽曲頻度は OOF AUC +0.020923、後続期間の Private AUC −0.00514 |
| [K063](K063-segmentation-resolution-and-boundary.md) | 条件付き | #071 で高解像度化すると境界誤分類率は18.17% → 15.45%、全体 Dice は0.988971 → 0.984198 |
| [K064](K064-target-derived-missingness.md) | 仮説 | #020 では販促不明が将来の販売実績行の欠損を示し、値だけの改変テストでは検出できなかった |
| [K065](K065-expert-vote-distributions.md) | 仮説 | #089 で専門家の投票分布を学習すると患者単位 OOF KL が0.966666 → 0.902361 |
| [K066](K066-empty-image-gating.md) | 仮説 | #073 で船有無ゲートは空画像の誤検出を減らしたが、小型船の一致も減った |
| [K067](K067-bio-decoding-and-span-recall.md) | 仮説 | #051 で BIO 制約は誤分割を減らした一方、区間 macro F1 は0.030258から0.008357に低下 |
| [K068](K068-adjacent-mri-slices.md) | 仮説 | #080 で隣接スライスは陽性の Dice を改善し、空スライスの誤検出を増やした。#065 の疎サンプリング CT（約 5 枚間隔の近傍）では分類 LogLoss +0.0077 と悪化 |
| [K069](K069-cross-fold-auc-pairs.md) | 再現 | #088 と #063 で fold 内と fold 間の正負ペアの AUC が逆方向に変化した例を確認 |
| [K070](K070-fixed-steps-recording-exposure.md) | 仮説 | #088 では固定1,000更新で短い録音の8.08%を抽出した |
| [K071](K071-target-language-adaptation.md) | 仮説 | #043 の対象言語適応は全体 OOF AUC +0.01421。効果は言語内と異言語間の順位で異なった |
| [K072](K072-retrieved-evidence-and-answer-ranking.md) | 仮説 | #057 では BM25 の教科書本文1件で OOF MAP@3 が0.56667から0.49792に低下。正答固有語の一致だけでは改善を判断できなかった |
| [K073](K073-frozen-nll-across-prompts.md) | 仮説 | #056 の課題分割では、凍結 distilgpt2 の平均 NLL が文字 3–5 gram より OOF AUC +0.05058。ただし Late Private は NLL 0.49414、文字 n-gram 0.63741 で順位が逆転した |
| [K074](K074-open-set-query-mix.md) | 条件付き | #081 は未知割合が CV 0.905・テスト約 0.11〜0.14 で選定が崩れた。割合を合わせた #038 では、ずれた割合で決めた閾値は MAP@5 −0.043 だが、候補の順位はほぼ同じ |
| [K075](K075-crop-before-frozen-embedding.md) | 仮説 | #081 で全身 bbox で切り出してから凍結 ResNet-18 で埋め込むと、既知 MAP 0.1189 → 0.1265、Late Private 0.04969 → 0.06201 |
| [K076](K076-row-rmse-loss-for-skewed-multitarget.md) | 仮説 | #096 の 18,211 遺伝子多出力回帰で同一 MLP の損失を MSE（`E04D` 1.401888）→ 行単位 MRRMSE（`E04` 1.167209）に変えると −0.2347（95% CI `[-0.2590, -0.2098]`）、Late Private 0.885（ダミー 0.902 改善） |
| [K077](K077-fold-local-loo-target-stats-extrapolation.md) | 条件付き | #096 で共通基底＋グループ集計時 LOO の SVD-32 ターゲット統計量（`P6A`）は OOF 0.933250・Late Private 0.839 へ改善したが、中心化・SVD・標準化まで内側 5-fold 独立分離した `P6A-r2` は OOF 1.309242 と `E04`（1.167209）より悪化（反例） |
| [K078](K078-molecular-representation-ood-generalization.md) | 仮説 | #098 BELKA の BB 分割 CV で、SMILES 1D-CNN（`E03`）は `share` `0.42344` に対し `non-share` `0.02463` へ急落した一方、分子グラフ MPNN（`E04`）は `non-share` `0.11971`（4.86 倍）を維持。4 表現統合 `P6B` は OOF `0.37045`（`+0.01761` vs `E00`）・Late Private `0.18577`→`0.19863` |
| [K079](K079-organ-threshold-calibration-under-area-skew.md) | 仮説 | #078 では臓器別の閾値較正で2構成の平均Diceが改善。肺と腎臓で改善し、前立腺と脾臓では低下した。 |
| [K080](K080-sed-temporal-attention-weak-audio.md) | 仮説 | #087 BirdCLEF 2023 で GlobalAvgPool（`E00` 0.389962 / 通常 AP 0.180976）を SED 時間アテンションヘッド（`E07`）へ単独置換すると OOF padded cMAP5 `0.487513`（`+0.097551`）・通常 AP `0.287235`（`+0.106259`）、Late Private `0.66235`（ダミー比 `+0.06017`） |
| [K081](K081-one-frame-carry-false-positives.md) | 仮説 | 同じ検出への 1 フレーム補完で FN は 203 件減ったが FP は 6,372 件増え、プールした F2 は 0.013355 低下。動画別では効果の方向が分かれた |
| [K082](K082-roi-nms-and-reader-overlap.md) | 仮説 | #075 で固定 ROI 候補の NMS 強化は主代理 mAP を +0.008325、旧正解では −0.018298。重複 FP と近接病変 recall はともに減少 |
| [K083](K083-class-weighted-logloss-optimal-prediction.md) | 再現 | クラス重み付き LogLoss では p ∝ w·q が最適。#067 で推論後の補正だけで OOF −0.0895、重み付き CE で −0.0825。#065 で補正 −0.0512・重み付き BCE −0.0439（Late Private も改善）。ただし症例単位の正規化では補正の利得が −0.0005 に縮む |
| [K084](K084-learned-localizer-crop-by-condition.md) | 仮説 | 学習した局所化器での切り出しは、#067 の外側陥凹で −0.105 改善、椎間孔で +0.068 悪化。全体 −0.0131 は区間が 0 をまたぐ |
| [K085](K085-low-rank-target-basis-blend.md) | 仮説 | #095 の高次元多出力回帰で fold 別ターゲット低ランク基底をブロック結合すると原空間ブレンドと数学的に厳密一致し省容量で再採点可能（固定等重みは `E05` −0.000499、`S02` +0.000490 を観測） |
| [K086](K086-alibi-conv2d-squeezeformer-length-extrapolation.md) | 仮説 | #097 の RNA 位置別予測で RoPE 系レシピ (`E04`) は Length-OOD A で +0.0132 劣化を観測。ALiBi + 2D ConvNet 対合バイアス (`S01`) + Squeezeformer DW-Conv (`S02`) で主 CV 0.162821（`−0.01631` vs `E00`）・Length-OOD A 0.169108・Late Private `0.16478`（`−0.01876`）へ改善 |
| [K087](K087-pf1-scale-vs-discrimination.md) | 仮説 | #064 では陽性重みを増やすとpF1が上がりAUCが下がった。提出指標と識別・較正を分けて評価する。 |
| [K088](K088-correlation-cluster-medoids-under-drift.md) | 仮説 | #027 で相関クラスタの代表列（750→約105列）に絞ると、fold 平均は −0.0010 で同程度、最悪 fold +0.0167、分析用提出の Private +0.0107 |
| [K089](K089-pearson-loss-mix-for-correlation-metric.md) | 仮説 | #027 の MLP で損失を 0.6 MSE + 0.4 (1 − Pearson) にしても fold 平均 −0.0022（区間は 0 をまたぐ）。MLP 自体が LightGBM より大きく弱い条件 |
| [K090](K090-masked-loss-by-model-family.md) | 仮説 | 採点区間（吸気）だけに損失を入れると、#029 の行単位 LightGBM は MAE −0.0247、BiLSTM は +0.0048 と向きが逆 |
| [K091](K091-sequence-model-vs-row-gbdt-for-history-dependence.md) | 仮説 | 入力の履歴で出力が決まる #029 で、同じ特徴の BiLSTM が行単位 LightGBM より MAE −0.433（0.630 → 0.197） |
| [K092](K092-snap-to-discrete-target-grid.md) | 仮説 | 目標値が等間隔格子に乗る #029 で、予測を格子へ丸めると誤差が間隔の 2.8 倍でも MAE −0.0014〜−0.0015（2 モデルで同じ向き） |
| [K093](K093-invert-known-controller-on-grid.md) | 仮説 | #029 で P 制御の式が格子に厳密に乗る breath（採点時刻の 1.5%）を照合値で置き換えると MAE −0.0054 |
| [K094](K094-multitask-target-differences-for-sequences.md) | 仮説 | #029 の BiLSTM に pressure の 1〜4 時刻差分も予測させる多タスク L1 損失で MAE −0.0183 |
| [K095](K095-median-of-medians-multi-window.md) | 仮説 | #028 の 62 日先予測で、単一窓（56 日）の中央値を 6 つの窓長の中央値の中央値に変えると SMAPE −1.936。曜日比の補正は +0.101 と悪化 |
| [K096](K096-year-ago-week-in-global-gbdt.md) | 仮説 | #028 の全記事共通 LightGBM に前年同期の週の水準 2 列を足すと SMAPE −1.472。lag 364 の自己相関は 0.13 と弱くても効いた |
| [K097](K097-clipped-log-l1-for-smape.md) | 条件付き | #028 の MLP で log1p 残差の L1 を 1 で頭打ちにすると SMAPE −0.178（エポック数を選ぶ指標も同時に変更）。ただし 5 起点中 2 起点では悪化 |
| [K098](K098-round-model-output-near-zero-for-smape.md) | 仮説 | #028 でモデルの予測を整数へ丸めると SMAPE −0.965。改善の約 9 割は、採点セルの約 1% のほぼ 0 の記事から来る。中央値のベースラインでは −0.018 だけ |
| [K099](K099-recover-hidden-order-from-anonymized-rows.md) | 仮説 | #032 で、珍しい値の完全一致から匿名の列順と行のつながりを復元できた。読めた target への置換で RMSLE −0.818、順序の特徴量は −0.034 だけ |
| [K100](K100-select-on-rows-leak-cannot-answer.md) | 仮説 | リークで答えが分かる行は後で置き換えるので、分からない行で比べる。#032 の学習行の追加は、全行 −0.0125 でも分からない行では −0.0011 |
| [K101](K101-fresh-samples-over-repetition.md) | 仮説 | #039 で延べ件数を固定し、5,000 件/クラス × 5 周を 25,000 件 × 1 周に変えると、3 つのモデルで MAP@3 +0.0080〜+0.0087 |
| [K102](K102-stroke-order-as-image-channels.md) | 仮説 | #039 の線画で、描き順を画像のチャネルに入れると MAP@3 +0.0109・+0.0106（件数の違う 2 条件） |
| [K103](K103-learned-rasterization-of-strokes.md) | 仮説 | #039 で、点の特徴を学習してから格子に置くと、手作りの描画より MAP@3 +0.0028。学習時間は約 1.9 倍 |
| [K104](K104-balance-top1-counts-on-test.md) | 仮説 | #039 で test の 1 位候補のクラス件数をそろえると Late Private +0.0087。均等な検証では −0.0011 と逆向きで、分布の仮定が外れると −0.045 |
| [K105](K105-arcface-for-few-shot-identities.md) | 仮説 | #038 で softmax → ArcFace は MAP@5 +0.132、余白 0.3 → 0.5 はさらに +0.031 |
| [K106](K106-mirrored-image-as-new-identity.md) | 仮説 | #038 の尾びれで、通常の反転拡張は +0.005、反転画像を別の個体として明示的に加えると +0.040。推論でも反転を使うとさらに +0.022（ラベルだけの効果は未検証） |
| [K107](K107-identity-mean-embedding.md) | 仮説 | #038 で最大類似度を個体の平均ベクトルに変えると MAP@5 +0.005。写真 1 枚の個体で +0.030、5 枚以上では −0.003 |
| [K108](K108-unknown-threshold-depends-on-gallery-size.md) | 仮説 | #038 でギャラリーを 5,004 → 11,738 枚に増やすと、未知の最良の閾値が 0.474 → 0.500 に上がる。枚数の違う閾値を使うと最大 −0.007 |
| [K109](K109-unseen-pair-known-product.md) | 仮説 | #030 で商品平均の追加により初出ペア・既知商品の RMSLE は 0.021017 改善、初出商品では 0.081200 悪化（E02 対 E00） |
| [K110](K110-solution-complementarity.md) | 仮説 | #100 の開発318問で、問題別の最短解選択による追加削減278手は初回達成で止める手法の7問に集中。38問で採用されたループ除去は候補から外しても総手数が変わらなかった |
| [K111](K111-hash-width-and-sign.md) | 仮説 | #018 でハッシュ次元拡大の平均効果は RMSLE −0.005815、符号付与は +0.000216。語彙衝突と行内相殺を分けて診断した。 |
| [K112](K112-radar-band-and-angle.md) | 仮説 | #061 でバンド差と入射角の併用は seed 42 の OOF を 0.028679 改善したが、Private では 0.15343 悪化。バンド差の効果は seed によって反転した。 |
| [K113](K113-stopping-label-dependence.md) | 仮説 | #019 で外側停止は全窓で評価ラベルに依存。過去窓停止との RMSPE 相対差は全体 +0.0346% だが窓別で方向が反転した。 |
