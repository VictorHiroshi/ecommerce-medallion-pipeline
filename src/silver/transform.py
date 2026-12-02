from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

# Schemas explícitos (consistentes com a camada Bronze)
CUSTOMERS_SCHEMA = StructType(
    [
        StructField("customer_id", StringType(), False),
        StructField("name", StringType(), True),
        StructField("email", StringType(), True),
        StructField("state", StringType(), True),
        StructField("signup_date", DateType(), True),
    ]
)

PRODUCTS_SCHEMA = StructType(
    [
        StructField("product_id", StringType(), False),
        StructField("name", StringType(), True),
        StructField("category", StringType(), True),
        StructField("unit_price", DoubleType(), True),
    ]
)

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


def read_bronze(spark: SparkSession, path: str, schema: StructType) -> DataFrame:
    return spark.read.parquet(path)


def clean_customers(df: DataFrame) -> DataFrame:
    """Remove duplicatas por customer_id, mantendo o registo mais recente."""
    window = Window.partitionBy("customer_id").orderBy(F.col("signup_date").desc())
    return (
        df.withColumn("rn", F.row_number().over(window))
        .filter(F.col("rn") == 1)
        .drop("rn")
        .filter(F.col("customer_id").isNotNull())
    )


def clean_products(df: DataFrame) -> DataFrame:
    """Remove duplicatas e garante que unit_price > 0."""
    window = Window.partitionBy("product_id").orderBy(F.col("unit_price").desc())
    return (
        df.withColumn("rn", F.row_number().over(window))
        .filter(F.col("rn") == 1)
        .drop("rn")
        .filter((F.col("unit_price") > 0) & F.col("product_id").isNotNull())
    )


def clean_sales(df: DataFrame) -> DataFrame:
    """Remove vendas com quantidade inválida e deduplica por order_id."""
    window = Window.partitionBy("order_id").orderBy(F.col("order_timestamp").desc())
    return (
        df.filter((F.col("quantity") > 0) & F.col("order_id").isNotNull())
        .withColumn("rn", F.row_number().over(window))
        .filter(F.col("rn") == 1)
        .drop("rn")
    )


def build_silver_sales(
    spark: SparkSession,
    bronze_sales_path: str,
    bronze_customers_path: str,
    bronze_products_path: str,
    target_path: str,
) -> DataFrame:
    """
    Constrói a tabela de vendas enriquecida na camada Prata.
    """
    sales = clean_sales(read_bronze(spark, bronze_sales_path, SALES_SCHEMA))
    customers = clean_customers(read_bronze(spark, bronze_customers_path, CUSTOMERS_SCHEMA))
    products = clean_products(read_bronze(spark, bronze_products_path, PRODUCTS_SCHEMA))

    customers_enriched = customers.select(
        "customer_id",
        F.col("name").alias("customer_name"),
        "email",
        "state",
        "signup_date",
    )

    products_enriched = products.select(
        "product_id",
        F.col("name").alias("product_name"),
        "category",
        F.col("unit_price").alias("catalog_price"),  # preço atual do catálogo
    )

    # Enriquecimento: junta vendas com clientes e produtos
    enriched = (
        sales.join(customers_enriched, on="customer_id", how="left")
        .join(products_enriched, on="product_id", how="left")
        .withColumn("total_amount", F.col("quantity") * F.col("unit_price"))
        .withColumn("order_date", F.to_date(F.col("order_timestamp")))
    )

    # Escrita idempotente na camada Prata, particionada por data do pedido
    (
        enriched.write.mode("overwrite")
        .option("partitionOverwriteMode", "dynamic")
        .partitionBy("order_date")
        .parquet(target_path)
    )
    return enriched
