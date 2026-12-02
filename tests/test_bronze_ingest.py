from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)
from pyspark.testing import assertDataFrameEqual

from bronze.ingest import ingest_csv_to_bronze

SALES_SCHEMA = StructType(
    [
        StructField("order_id", StringType(), False),
        StructField("customer_id", StringType(), True),
        StructField("product_id", StringType(), True),
        StructField("quantity", IntegerType(), True),
        StructField("unit_price", DoubleType(), True),
        StructField("order_timestamp", TimestampType(), True),
    ]
)


def test_ingest_csv_to_bronze(spark_session: SparkSession, tmp_path: Path) -> None:
    """Testa a ingestão de CSV para Parquet com schema explícito."""
    # 1. Arrange: cria um CSV de amostra num diretório temporário
    sample_csv = tmp_path / "sales_sample.csv"
    sample_csv.write_text(
        "order_id,customer_id,product_id,quantity,unit_price,order_timestamp\n"
        "1,c1,p1,2,10.5,2024-01-01 10:00:00\n"
        "2,c2,p2,1,20.0,2024-01-01 11:30:00\n"
    )

    target_dir = tmp_path / "bronze"

    # 2. Act
    result_df = ingest_csv_to_bronze(
        spark=spark_session,
        source_path=str(sample_csv),
        target_path=str(target_dir),
        schema=SALES_SCHEMA,
    )

    # 3. Assert: verifica o schema e os dados
    assert result_df.count() == 2
    assert "ingestion_date" in result_df.columns

    # Verifica se o Parquet foi escrito
    written_files = list(target_dir.rglob("*.parquet"))
    assert len(written_files) > 0

    # Lê de volta e compara (usando assertDataFrameEqual do PySpark)
    read_back_df = spark_session.read.parquet(str(target_dir))
    # Remove a coluna de partição para comparar os dados originais
    assertDataFrameEqual(read_back_df.drop("ingestion_date"), result_df.drop("ingestion_date"))
