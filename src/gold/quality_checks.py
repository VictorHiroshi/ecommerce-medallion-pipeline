from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


class DataQualityError(Exception):
    """Exceção levantada quando um quality gate falha."""

    pass


def check_uniqueness(df: DataFrame, column: str, table_name: str) -> None:
    duplicates = df.groupBy(column).count().filter(F.col("count") > 1).count()
    if duplicates > 0:
        raise DataQualityError(
            f"[{table_name}] Coluna '{column}' possui {duplicates} valores duplicados."
        )


def check_referential_integrity(
    fct: DataFrame, dim: DataFrame, fk: str, pk: str, fct_name: str, dim_name: str
) -> None:
    orphans = (
        fct.select(fk).distinct().join(dim.select(pk), fct[fk] == dim[pk], how="left_anti").count()
    )
    if orphans > 0:
        raise DataQualityError(
            f"[{fct_name}] {orphans} registros com '{fk}' não encontrados em '{dim_name}.{pk}'."
        )


def check_not_null(df: DataFrame, column: str, table_name: str) -> None:
    null_count = df.filter(F.col(column).isNull()).count()
    if null_count > 0:
        raise DataQualityError(
            f"[{table_name}] Coluna '{column}' possui {null_count} valores nulos."
        )


def check_non_negative(df: DataFrame, column: str, table_name: str) -> None:
    negative_count = df.filter(F.col(column) < 0).count()
    if negative_count > 0:
        raise DataQualityError(
            f"[{table_name}] Coluna '{column}' possui {negative_count} valores negativos."
        )


def run_quality_gates(
    spark_session: SparkSession,
    fct: DataFrame,
    dim_customer: DataFrame,
    dim_product: DataFrame,
    dim_date: DataFrame,
) -> None:
    """
    Executa todos os quality gates. Falha o pipeline se qualquer check falhar.
    """
    # Unicidade das chaves primárias das dimensões
    check_uniqueness(dim_customer, "customer_id", "dim_customer")
    check_uniqueness(dim_product, "product_id", "dim_product")
    check_uniqueness(dim_date, "date_key", "dim_date")

    # Unicidade da chave da fato (order_id + product_id, pois um pedido pode ter múltiplos itens)
    # Para simplificar, assumimos uma linha por order_id nesta versão.
    check_uniqueness(fct, "order_id", "fct_sales")

    # Integridade referencial: toda venda deve ter cliente, produto e data válidos
    check_referential_integrity(
        fct, dim_customer, "customer_id", "customer_id", "fct_sales", "dim_customer"
    )
    check_referential_integrity(
        fct, dim_product, "product_id", "product_id", "fct_sales", "dim_product"
    )

    # Valores não nulos em colunas críticas
    for col in ["customer_id", "product_id", "order_date_key"]:
        check_not_null(fct, col, "fct_sales")

    # Medidas não negativas
    check_non_negative(fct, "quantity", "fct_sales")
    check_non_negative(fct, "total_amount", "fct_sales")
