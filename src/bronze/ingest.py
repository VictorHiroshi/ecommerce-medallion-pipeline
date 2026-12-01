from pyspark.sql import DataFrame, SparkSession, functions
from pyspark.sql.types import StructType


def create_spark_session(app_name: str = "EcommerceBronzeIngest") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        # AQE (Adaptive Query Execution) para performance
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .getOrCreate()
    )


def ingest_csv_to_bronze(
    spark: SparkSession,
    source_path: str,
    target_path: str,
    schema: StructType,
    partition_col: str = "ingestion_date",
) -> DataFrame:
    """
    Lê um CSV, aplica o schema explícito e escreve em Parquet na camada Bronze.

    A escrita é idempotente por partição: se a partição já existir, é substituída
    (modo overwrite dinâmico), garantindo que re-execuções não duplicam dados.
    """
    df = (
        spark.read.option("header", "true")
        .option("mode", "PERMISSIVE")  # Trata linhas corrompidas sem falhar o job
        .schema(schema)
        .csv(source_path)
    )

    df_with_partition = df.withColumn(partition_col, functions.current_date())

    (
        df_with_partition.write.mode("overwrite")
        .option("partitionOverwriteMode", "dynamic")
        .partitionBy(partition_col)
        .parquet(target_path)
    )
    return df_with_partition
