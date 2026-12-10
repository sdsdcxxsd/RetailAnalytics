from pathlib import Path

import pandas as pd
from pyspark.sql import functions as F


def load_data(spark):
    file_path = Path("data/raw/online_retail.xlsx")
    csv_path = Path("data/processed/online_retail.csv")

    if not file_path.exists():
        raise FileNotFoundError(f"Файл не найден: {file_path}")

    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Преобразование Excel в CSV для загрузки в Spark
    print("Чтение исходного файла Excel...")

    pandas_df = pd.read_excel(file_path, engine="openpyxl")
    pandas_df.to_csv(csv_path, index=False)

    print("Загрузка данных в PySpark...")

    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(str(csv_path))
    )

    return df


def inspect_data(df):
    print("\n=== ОБЩАЯ ИНФОРМАЦИЯ ===")
    print("Количество строк:", df.count())
    print("Количество столбцов:", len(df.columns))

    print("\n=== СТРУКТУРА ДАННЫХ ===")
    df.printSchema()

    print("\n=== ПЕРВЫЕ 10 СТРОК ===")
    df.show(10, truncate=False)

    print("\n=== ПРОПУЩЕННЫЕ ЗНАЧЕНИЯ ===")
    df.select([
        F.count(F.when(F.col(c).isNull(), 1)).alias(c)
        for c in df.columns
    ]).show(truncate=False)

    print("\n=== КОЛИЧЕСТВО ПОЛНЫХ ДУБЛИКАТОВ ===")
    print(df.count() - df.dropDuplicates().count())

    print("\n=== ПЕРИОД ИССЛЕДОВАНИЯ ===")
    df.select(
        F.min("InvoiceDate").alias("Начало"),
        F.max("InvoiceDate").alias("Конец")
    ).show()

    print("\n=== СТРАНЫ ПОКУПАТЕЛЕЙ ===")
    df.groupBy("Country").count().orderBy(
        F.desc("count")
    ).show(50, truncate=False)

    print("\n=== СТАТИСТИКА ДАННЫХ ===")
    df.select("Quantity", "UnitPrice").describe().show()
