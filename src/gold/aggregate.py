from datetime import date, timedelta

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from gold.quality_checks import run_quality_gates


def build_dim_customer(silver_df: DataFrame) -> DataFrame:
    return silver_df.select(
        "customer_id",
        "customer_name",
        "email",
        "state",
        "signup_date",
    ).dropDuplicates(["customer_id"])


def build_dim_product(silver_df: DataFrame) -> DataFrame:
    return silver_df.select(
        "product_id",
        "product_name",
        "category",
        "catalog_price",
    ).dropDuplicates(["product_id"])


def build_dim_date(spark_session: SparkSession, start: date, end: date) -> DataFrame:
    dates = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    schema = ["date"]
    rows = [(d,) for d in dates]
    df = spark_session.createDataFrame(rows, schema)
    return (
        df.withColumn("date_key", F.date_format("date", "yyyyMMdd").cast("int"))
        .withColumn("year", F.year("date"))
        .withColumn("month", F.month("date"))
        .withColumn("quarter", F.quarter("date"))
        .withColumn("day_of_week", F.dayofweek("date"))
        .withColumn("is_weekend", F.col("day_of_week").isin([1, 7]))
    )


def build_fct_sales(silver_df: DataFrame, dim_date: DataFrame) -> DataFrame:
    return (
        silver_df.select(
            "order_id",
            "customer_id",
            "product_id",
            "order_date",
            "quantity",
            "unit_price",
            "total_amount",
        )
        .join(
            dim_date.select("date", "date_key"),
            silver_df["order_date"] == dim_date["date"],
            how="left",
        )
        .drop("date")
        .withColumnRenamed("date_key", "order_date_key")
    )


def run_gold_layer(
    spark_session: SparkSession,
    silver_path: str,
    gold_base_path: str,
) -> None:
    """
    Executa a modelagem dimensional e os quality gates.
    """
    silver_df = spark_session.read.parquet(silver_path)

    if silver_df is None or silver_df.rdd.isEmpty():
        raise ValueError(
            f"DataFrame lido de {silver_path} está vazio ou não foi carregado corretamente."
        )

    # 1. Constrói as dimensões
    dim_customer = build_dim_customer(silver_df)
    dim_product = build_dim_product(silver_df)

    date_bounds = silver_df.agg(
        F.min("order_date").alias("min_date"),
        F.max("order_date").alias("max_date"),
    ).first()

    if date_bounds is None or date_bounds["min_date"] is None or date_bounds["max_date"] is None:
        raise ValueError("Não foi possível determinar os limites das datas dos pedidos.")

    min_date = date_bounds["min_date"]
    max_date = date_bounds["max_date"]
    dim_date = build_dim_date(spark_session, min_date, max_date)

    # 2. Constrói a fato
    fct_sales = build_fct_sales(silver_df, dim_date)

    # 3. Executa os quality gates ANTES de escrever qualquer tabela
    run_quality_gates(
        spark_session=spark_session,
        fct=fct_sales,
        dim_customer=dim_customer,
        dim_product=dim_product,
        dim_date=dim_date,
    )

    # 4. Escreve as tabelas na camada Ouro (apenas se os gates passarem)
    (dim_customer.write.mode("overwrite").parquet(f"{gold_base_path}/dim_customer"))
    (dim_product.write.mode("overwrite").parquet(f"{gold_base_path}/dim_product"))
    (dim_date.write.mode("overwrite").parquet(f"{gold_base_path}/dim_date"))
    (fct_sales.write.mode("overwrite").parquet(f"{gold_base_path}/fct_sales"))
