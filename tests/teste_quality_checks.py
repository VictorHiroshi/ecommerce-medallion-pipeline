# tests/test_quality_checks.py
import pytest
from pyspark.sql import SparkSession

from gold.quality_checks import (
    DataQualityError,
    check_non_negative,
    check_referential_integrity,
    check_uniqueness,
)


def test_check_uniqueness_passes(spark_session: SparkSession) -> None:
    df = spark_session.createDataFrame([(1,), (2,)], ["id"])
    check_uniqueness(df, "id", "test_table")  # não deve levantar exceção


def test_check_uniqueness_fails(spark_session: SparkSession) -> None:
    df = spark_session.createDataFrame([(1,), (1,)], ["id"])
    with pytest.raises(DataQualityError):
        check_uniqueness(df, "id", "test_table")


def test_check_referential_integrity_fails(spark_session: SparkSession) -> None:
    fct = spark_session.createDataFrame([(1, 99)], ["order_id", "customer_id"])
    dim = spark_session.createDataFrame([(1,), (2,)], ["customer_id"])
    with pytest.raises(DataQualityError):
        check_referential_integrity(fct, dim, "customer_id", "customer_id", "fct", "dim")


def test_check_non_negative_fails(spark_session: SparkSession) -> None:
    df = spark_session.createDataFrame([(1, -5.0)], ["id", "amount"])
    with pytest.raises(DataQualityError):
        check_non_negative(df, "amount", "test")
