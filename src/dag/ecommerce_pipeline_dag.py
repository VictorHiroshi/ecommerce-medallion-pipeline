# dags/ecommerce_pipeline_dag.py
from datetime import datetime, timedelta

from airflow import DAG
from airflow.providers.apache.spark.operators.spark_submit import SparkSubmitOperator

default_args = {
    "owner": "data-engineering",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "start_date": datetime(2024, 1, 1),
}

with DAG(
    dag_id="ecommerce_medallion_pipeline",
    default_args=default_args,
    schedule="@daily",
    catchup=False,
    tags=["ecommerce", "medallion", "pyspark"],
) as dag:
    bronze_ingest = SparkSubmitOperator(
        task_id="bronze_ingest",
        application="/opt/airflow/jobs/run_bronze.py",
        conn_id="spark_default",
        verbose=True,
        application_args=["--source-path", "/data/raw/sales.csv"],
    )

    silver_transform = SparkSubmitOperator(
        task_id="silver_transform",
        application="/opt/airflow/jobs/run_silver.py",
        conn_id="spark_default",
        verbose=True,
    )

    gold_aggregate = SparkSubmitOperator(
        task_id="gold_aggregate",
        application="/opt/airflow/jobs/run_gold.py",
        conn_id="spark_default",
        verbose=True,
    )

    bronze_ingest >> silver_transform >> gold_aggregate
