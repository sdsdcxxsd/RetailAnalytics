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

        print("=== АНАЛИЗ ПРОДАЖ ИНТЕРНЕТ-МАГАЗИНА ===")

        # Этап 1. Загрузка данных
        df = load_data(spark)

        # Этап 2. Проверка данных
        inspect_data(df)

        # Этап 3. Очистка данных
        cleaned_df = clean_data(df)

        # Этап 4. Аналитика продаж
        run_analytics(cleaned_df)

        # Этап 5. Машинное обучение
        run_ml(cleaned_df)

        # Этап 6. Создание графиков
        run_visualization()

        print("\nОбработка данных успешно завершена!")

        cleaned_df.unpersist()

    finally:
        spark.stop()


if __name__ == "__main__":
    main()