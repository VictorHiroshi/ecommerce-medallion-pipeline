from datetime import date

from pyspark.sql import DataFrame, SparkSession

from gold.aggregate import (
    build_dim_customer,
    build_dim_date,
    build_dim_product,
    build_fct_sales,
)

# Reutiliza os fixtures sample_* já definidos no conftest.py


def test_build_dim_customer_deduplicates_and_renames(sample_customers: DataFrame) -> None:
    silver = sample_customers.withColumnRenamed("name", "customer_name")
    # Na Prata real, a coluna já se chama customer_name; simulamos aqui.
    result = build_dim_customer(silver)
    assert result.count() == 2  # c1 e c2
    columns = result.columns
    assert "customer_name" in columns
    assert "name" not in columns  # build_dim_customer espera customer_name na entrada


def test_build_dim_product_renames_price_to_catalog_price(sample_products: DataFrame) -> None:
    silver = sample_products.withColumnRenamed("name", "product_name").withColumnRenamed(
        "unit_price", "catalog_price"
    )  # Simula a coluna catalog_price vinda da Prata (após a correção da ambiguidade)
    result = build_dim_product(silver)
    assert result.count() == 2
    assert "catalog_price" in result.columns
    assert "unit_price" not in result.columns


def test_build_dim_date_generates_calendar(spark_session: SparkSession) -> None:
    result = build_dim_date(spark_session, date(2024, 1, 1), date(2024, 1, 3))
    assert result.count() == 3  # 1, 2 e 3 de janeiro
    row = result.filter("date == '2024-01-01'").first()

    assert row is not None
    assert row["year"] == 2024
    assert row["month"] == 1
    assert row["quarter"] == 1
    assert row["is_weekend"] is False  # 2024-01-01 é uma segunda-feira


def test_build_fct_sales_keeps_sales_price_not_catalog_price(spark_session: SparkSession) -> None:
    """Prova que total_amount usa o preço da transação, não o preço do catálogo."""
    silver = spark_session.createDataFrame(
        [
            ("o1", "c1", "p1", date(2024, 1, 1), 2, 3000.0, 6000.0),
        ],
        [
            "order_id",
            "customer_id",
            "product_id",
            "order_date",
            "quantity",
            "unit_price",
            "total_amount",
        ],
    )
    dim_date = build_dim_date(spark_session, date(2024, 1, 1), date(2024, 1, 1))
    result = build_fct_sales(silver, dim_date)
    row = result.first()

    assert row is not None
    assert row["total_amount"] == 6000.0  # 2 * 3000, não 2 * catalog_price
    assert row["order_date_key"] == 20240101
