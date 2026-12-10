from pyspark.sql import SparkSession
from src.load_data import load_data, inspect_data


def main():
    spark = (
        SparkSession.builder
        .appName("RetailAnalytics")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    try:
        spark.sparkContext.setLogLevel("ERROR")

        print("=== АНАЛИЗ ПРОДАЖ ИНТЕРНЕТ-МАГАЗИНА ===")

        df = load_data(spark)
        inspect_data(df)

        print("\nПроверка данных завершена!")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
