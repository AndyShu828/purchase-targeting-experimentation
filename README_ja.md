# 購買予測ターゲティング & 実験基盤

[![ci](https://github.com/AndyShu828/purchase-targeting-experimentation/actions/workflows/ci.yml/badge.svg)](https://github.com/AndyShu828/purchase-targeting-experimentation/actions/workflows/ci.yml)

公開ECイベントデータ（REES46、2019年10〜11月、約1.1億件 = 109,950,743件）を題材に、後払い（BNPL）事業を想定して、データ基盤を一貫して構築した個人プロジェクトです。
保存形式の設計・データ品質の検証・日次パイプライン・BIへの連携までを作り、その上で購買予測モデルとクーポン配布の実験設計まで行いました。
AIコーディングアシスタントを活用して開発し、設計上の判断とその理由は [`docs/`](docs/) に記録しています。

英語版の詳細は [README.md](README.md) を参照してください。

## 構成

```mermaid
flowchart LR
    raw["CSV 14.7GB"] -->|変換・件数照合| pq["Parquet<br/>日付ごとに61分割"]
    pq --> sql["分析SQL<br/>DuckDB / BigQuery方言"]
    pq -->|ロード・検証クエリ| bq[("BigQuery")]
    pq --> feat["特徴量20個<br/>SQL と PySpark で二重実装"]
    feat --> model["LightGBM<br/>MLflow"]
    model --> dag["Airflow 日次処理<br/>スコアリング → PSI → 警告"]
    sql -->|結果テーブル| bq
    bq --> looker["Looker Studio"]
```

## 主な取り組みと結果

- **日次パイプライン**：Airflowで日次スコアリングの処理を構築。どの日もやり直せる作り（冪等）にし、48日分を再実行して確認。メモリ不足はSparkの並列度を下げて解消。プルリクエストごとにテストを自動実行（GitHub Actions）
  → [docs/pipeline.md](docs/pipeline.md)
- **保存形式**：14.7GBのCSVを日付ごとに分割したParquetに変換し、容量を7.3分の1に、集計を約50倍高速化
  → [docs/storage.md](docs/storage.md)
- **BigQueryのコスト**：パーティションとクラスタリングによるスキャン量（課金の基準）を実測し、クラスタリングでさらに3.0分の1に削減
  → [docs/sql_performance.md](docs/sql_performance.md)
- **データ品質**：総件数の確認では見つからなかった38.4時間分の購入記録の欠損を、日別・種類別の確認で発見し、分析結果を補正
  → [docs/incident_2019_11_15.md](docs/incident_2019_11_15.md)
- **SQLとPySparkの二重実装**：特徴量20個を両方で実装して全量データで結果の一致を確認し、処理速度も比較（DuckDBが1.4〜5倍高速）
  → [docs/spark_vs_duckdb.md](docs/spark_vs_duckdb.md)
- **監視と可視化**：PSIによるドリフト検知に加え、モデル性能の警告基準（上位10%のliftが3.43未満で警告）を、実際のliftを算出する前に設計。結果テーブルをBigQueryに連携し、Looker Studioで購買ファネル（セッション購買率5.98%）と週次コホート別のリピート率（翌週12.78%）を可視化
  → [docs/monitoring.md](docs/monitoring.md)、[docs/dashboard.md](docs/dashboard.md)
- **分析**：購買予測モデル（LightGBM）を作成し、クーポン配布のA/Bテストを事前登録したうえで設計・分析（効果はシミュレーションで設定）
  → [docs/model_report.md](docs/model_report.md)、[docs/experiment_report.md](docs/experiment_report.md)

![Looker Studio：セッション購買率 5.98、翌週リピート率 12.78%、コホート別ヒートマップ](docs/figures/p6_page1_funnel_retention.png)

## 使用技術

Python、SQL（DuckDB / BigQuery）、PySpark、Airflow、BigQuery、Looker Studio、LightGBM、MLflow、GitHub Actions（ruff・sqlfluff・pytest）

## データとシミュレーションについて

- データは公開データセットで、提携加盟店のWebイベントとして扱っています。
- クーポン実験の処理群の結果は、実データに効果を注入したシミュレーションです。手法が既知の効果を正しく推定できるかを確かめたもので、実際のクーポンの効果ではありません。
- 設計ドキュメントは、`model_report.md` と `storage.md` が英語、そのほかは中国語です。
