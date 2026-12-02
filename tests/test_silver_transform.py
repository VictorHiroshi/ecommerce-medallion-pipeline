from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

from silver.transform import build_silver_sales, clean_customers, clean_sales


def test_clean_sales_remove_duplicates_and_invalid(sample_sales: DataFrame) -> None:
    result = clean_sales(sample_sales)
    assert result.count() == 2
    order_ids = {row["order_id"] for row in result.collect()}
    assert order_ids == {"o1", "o2"}


def test_clean_customers_keeps_most_recent(sample_customers: DataFrame) -> None:
    result = clean_customers(sample_customers)
    assert result.count() == 2
    alice = result.filter("customer_id == 'c1'").first()
    assert alice is not None
    assert alice["name"] == "Alice Duplicada"  # versão mais recente


def test_build_silver_sales_enriches_and_calculates_total(
    spark_session: SparkSession,
    sample_sales: DataFrame,
    sample_customers: DataFrame,
    sample_products: DataFrame,
    tmp_path: Path,
) -> None:
    bronze_sales_path = str(tmp_path / "bronze_sales")
    bronze_customers_path = str(tmp_path / "bronze_customers")
    bronze_products_path = str(tmp_path / "bronze_products")
    sample_sales.write.parquet(bronze_sales_path)
    sample_customers.write.parquet(bronze_customers_path)
    sample_products.write.parquet(bronze_products_path)

    target_path = str(tmp_path / "silver_sales")
    result = build_silver_sales(
        spark_session,
        bronze_sales_path,
        bronze_customers_path,
        bronze_products_path,
        target_path,
    )

    assert result.count() == 2
    # Verifica o cálculo de total_amount para o1
    o1 = result.filter("order_id == 'o1'").first()
    assert o1 is not None
    assert o1["total_amount"] == 6000.0
    assert o1["catalog_price"] == 3500.0
    assert o1["product_name"] == "Notebook"
    assert o1["customer_name"] == "Alice Duplicada"
