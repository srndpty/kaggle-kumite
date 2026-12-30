# kaggle-kumite

Kaggleの100課題で仮説を立て、モデルを比較し、外部評価の状況と再現性を監査した機械学習の実験記録です。
改善した条件と改善が消えた条件を整理し、次の課題で使える検証手順をまとめました。

## 実験から何を学べるか

[成果と限界を読む](docs/summary.md) · [8テーマの横断分析](docs/cross-analysis.md) · [問題別の実践ガイド](docs/playbook.md)

実験実施 **100/100**、進捗上の完了 **98/100**、最終公式Privateの保存記録 **93/100**、知見カード **113枚**。
完了には代替承認1件と歴史的な完了を維持して再審議する4件を含み、外部未達は2件。
[review-02](public-data/review-02/snapshot.json) の「実施状況と監査記録」（SA）に基づく審議用の集計で、公式への再照会は行っていない。

## ローカルで検索・比較する

初めて読む場合は総括の代表事例から横断分析へ進み、次の実験を考えるときは実践ガイドを参照してください。静的サイトでは「候補の相補性」や「早期停止」で検索し、条件ごとの違いを比較できます。

Python 3.12 または 3.13 でリポジトリ直下から `python -S -m tools.phase5c.build tmp/preview` を実行し、`tmp/preview/index.html` を開きます。出力先には未使用の名前を指定してください。閲覧版の生成に Kaggle 認証や学習データは不要です。[検査・更新と引き渡し手順](tools/phase5c/README.md)も参照してください。

## リポジトリの案内

- コンペ一覧: [catalog/kaggle100_catalog.md](catalog/kaggle100_catalog.md)
- 全体進捗: [PROGRESS.md](PROGRESS.md)
- 進め方・規約: [AGENTS.md](AGENTS.md)

## 実験用のセットアップ

必要なもの: [uv](https://docs.astral.sh/uv/)、PowerShell 7、kaggle CLI（`~/.kaggle/kaggle.json` 設定済み）。

```powershell
dev setup
```

## 使い方

```powershell
dev list          # カタログ一覧と着手状況
dev new 1         # competitions/001-.../ を生成
dev download 1    # データを data/ に取得（事前に Kaggle で Rules の承諾が必要）
dev check         # lint + 整形確認 + 型検査 + テスト
dev help          # コマンド一覧
```

pre-commitは変更ファイルの整形・lint・型検査を行う。commit前の `dev check` と `main` の CI は全体を検査する。PR の CI は、コンペ固有の変更なら全体の lint・整形確認・型検査に加え、共通テストと対象コンペのテストを実行する。共通コード・依存関係・CI 設定などが変われば全体を検査し、README・レポート・知見カードだけの変更では重い検査を省略する。
