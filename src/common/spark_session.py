from pyspark.sql import SparkSession


def create_spark_session(
    app_name: str,
    master: str | None = None,
    extra_config: dict[str, str] | None = None,
) -> SparkSession:
    builder = SparkSession.builder.appName(app_name)
    if master:
        builder = builder.master(master)
    builder = builder.config("spark.sql.adaptive.enabled", "true").config(
        "spark.sql.adaptive.coalescePartitions.enabled", "true"
    )
    if extra_config:
        for key, value in extra_config.items():
            builder = builder.config(key, value)
    return builder.getOrCreate()
