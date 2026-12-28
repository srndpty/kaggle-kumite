# Phase 3B 監査の再確認

[報告書](../../docs/audit-phase3b.md) の基準コミット専用の調査スクリプト。共通 CLI の合格条件は変更しない。過去の結果を上書きしないよう、検査の再実行には別の作業コピーと空の tmp を使用する。レビュー時の再集約には旧バッチの記録も必要になる。保存先リンクは元の data と outputs を読み取り専用で参照する。コンペ固有コードを読み込むので、内容を確認していない別リビジョンには使用しない。Python の監査フックは OS の隔離を代替しない。

## 部分検査

リポジトリ直下で既存環境を使う。以下は PowerShell の例。分析の子プロセスは番号ごとに独立し、上限は各30分。保存物がない場合は未確認となる。

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:PYTHONUTF8 = "1"
$env:UV_OFFLINE = "1"
uv run python -B tools/phase3b/audit_all.py phase3b
uv run python -B tools/phase3b/receipts.py tmp/phase3b-receipts.jsonl
uv run python -B tools/phase3b/manifests.py tmp/phase3b-manifests.jsonl
uv run python -B tools/phase3b/manifests.py tmp/phase3b-checkpoints.jsonl 66
uv run python -B tools/phase3b/history.py tmp/phase3b-history.jsonl
uv run python -B tools/phase3b/splits.py tmp/phase3b-splits.jsonl
uv run python -B tools/phase3b/driver.py
uv run python -B tools/phase3b/batch.py analysis tmp/phase3b-analysis 27 28 29 32 38 39 64 65 66 81 97 98 > tmp/phase3b-analysis.log
uv run python -B tools/phase3b/batch.py rescore tmp/phase3b-rva 1 11 12 14 15 16 19 23 24 25 27 28 29 30 32 34 37 38 40 41 42 44 45 47 48 49 50 51 52 53 54 55 56 58 59 60 64 65 66 67 71 73 74 77 78 79 80 81 82 83 84 85 87 90 91 92 93 94 96 97 98 > tmp/phase3b-rva.log
$env:PHASE3B_LABELS = "1"
uv run python -B tools/phase3b/batch.py rescore tmp/phase3b-rvg 39 63 95 > tmp/phase3b-rvg.log
Remove-Item Env:PHASE3B_LABELS
uv run python -B tools/phase3b/batch.py rescore tmp/phase3b-rvb 80 > tmp/phase3b-rvb.log
uv run python -B tools/phase3b/batch.py rescore tmp/phase3b-rvtypes 1 14 41 49 59 > tmp/phase3b-rvtypes.log
```

- audit_all は個別の dev audit を呼び、終了値の最大を返す。0 は要求達成、1 は未達を含む、2 は検査エラー。batch の標準出力は番号と子プロセスの終了値。親プロセスの終了値だけで判定しない。再採点は JSONL の各行、分析は終了値と末尾の ANALYSIS_OK を確認する。
- 旧 a〜g は終了記録と当時の結果を試行履歴にだけ使用する。再集約時には旧ディレクトリと同名の .log が必要。rvtypes は型検査対応で採点関数の参照や型注釈を変更した5件の再照合。rvb は #080 の画像不在を判別した後の個別再試行。新しい rva は通常の61件、rvg は前回時間切れの #039・063・095 に限った評価用入力の検査。通常経路で終了0かつ一致する run があるときは限定経路を採用しない。
- 各バッチの終了記録が試行履歴の正本。新規バッチでは targets.txt とも照合する。終了0なら対象 run の順序と件数が一致する JSONL が必要。異常終了した場合は完了行と未実行行を分け、過去の成功へ戻さず勝者の計算から除く。内部エラーは子プロセス終了2、補助検査のエラー集計は異常終了した対象件数。タイムアウトは別扱い。
- 番号・バッチ名・run ID・元ログ SHA-256 を照合し、pooled と保存した各 fold の値から最大絶対差と判定を再計算する。共通監査は基準コミット、現在の共通コード等のハッシュ、監査 ID、水準と対象も検査する。
- report.py は今回のディレクトリ構成専用。コンペごとの pytest の JUnit XML を tmp/phase3b-tests/NNN.xml に保存し、再検査時は NNN-retry.xml に保存する。#001 と #019 は src/leak_check.py をそれぞれ E11 E12、E04 E05 で実行した UTF-8 の標準出力を tmp/phase3b-NNN-leak.log に置く。全入力が揃ったら `uv run python -B tools/phase3b/report.py phase3b-rv-review` で新規フォルダに集約する。
- ZIP には個別監査台帳、集計と明細、補助検査の最終スクリプトを収録。生データ、モデル、予測配列、絶対パスを含み得る生ログ、テスト XML は含めない。外部取得や提出は行わない。
