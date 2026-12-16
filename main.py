from pyspark.sql import SparkSession
from src.load_data import load_data, inspect_data
from src.clean_data import clean_data
from src.analytics import run_analytics
from src.ml_model import run_ml
from src.visualization import run_visualization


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

        print("=== АНАЛИЗ ПРОДАЖ ИНТЕРНЕТ МАГАЗИНА ===")

        # загрузка данных
        df = load_data(spark)

        # проверка данных
        inspect_data(df)

        # очистка данных
        cleaned_df = clean_data(df)

        # аналитика продаж
        run_analytics(cleaned_df)

        # машинное обучение
        run_ml(cleaned_df)

        # создание графиков
        run_visualization()

        print("\nОбработка данных успешно завершена!")

        cleaned_df.unpersist()

    finally:
        spark.stop()


if __name__ == "__main__":
    main()