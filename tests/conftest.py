from collections.abc import Generator
from datetime import date, datetime

import pytest
from pyspark.sql import SparkSession
from pyspark.sql.dataframe import DataFrame

from silver.transform import CUSTOMERS_SCHEMA, PRODUCTS_SCHEMA, SALES_SCHEMA


@pytest.fixture(scope="session")
def spark_session() -> Generator[SparkSession]:
    """Cria uma SparkSession local para todos os testes (session-scoped)."""
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("PySparkTests")
        .config("spark.sql.shuffle.partitions", "2")  # Reduz partições para testes
        .config("spark.ui.enabled", "false")  # Desativa UI para ser mais rápido
        .getOrCreate()
    )
    yield spark
    spark.stop()


@pytest.fixture
def sample_customers(spark_session: SparkSession) -> DataFrame:
    data = [
        ("c1", "Alice", "alice@email.com", "SP", date(2023, 1, 1)),
        (
            "c1",
            "Alice Duplicada",
            "alice2@email.com",
            "SP",
            date(2023, 6, 1),
        ),  # duplicata mais recente
        ("c2", "Bob", "bob@email.com", "RJ", date(2023, 2, 1)),
    ]
    return spark_session.createDataFrame(data, CUSTOMERS_SCHEMA)


@pytest.fixture
def sample_products(spark_session: SparkSession) -> DataFrame:
    data = [
        ("p1", "Notebook", "Eletrônicos", 3500.0),  # catálogo atual
        ("p2", "Camiseta", "Moda", 55.0),
    ]
    return spark_session.createDataFrame(data, PRODUCTS_SCHEMA)


@pytest.fixture
def sample_sales(spark_session: SparkSession) -> DataFrame:
    data = [
        ("o1", "c1", "p1", 2, 3000.0, datetime(2024, 1, 1, 10, 0, 0)),
        ("o1", "c1", "p1", 2, 3000.0, datetime(2024, 1, 1, 11, 0, 0)),  # duplicata
        ("o2", "c2", "p2", 1, 50.0, datetime(2024, 1, 2, 12, 0, 0)),
        ("o3", "c1", "p1", 0, 3000.0, datetime(2024, 1, 3, 13, 0, 0)),  # quantidade inválida
    ]
    return spark_session.createDataFrame(data, SALES_SCHEMA)
