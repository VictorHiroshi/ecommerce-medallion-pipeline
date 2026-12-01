# tests/conftest.py
from collections.abc import Generator

import pytest
from pyspark.sql import SparkSession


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
