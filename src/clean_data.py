from pyspark.sql import functions as F


def clean_data(df):
    print("\n=== ОЧИСТКА ДАННЫХ ===")

    initial_count = df.count()

    # 1. Выбираем Великобританию
    df = df.filter(
        F.col("Country") == "United Kingdom"
    )

    uk_count = df.count()

    # 2. Удаляем полные дубликаты
    df = df.dropDuplicates()

    unique_count = df.count()

    # 3. Проверяем специальные значения
    print("\n=== ПРОВЕРКА ЦЕН И КОЛИЧЕСТВА ===")

    df.agg(
        F.count(F.when(F.col("UnitPrice") < 0, 1))
        .alias("negative_price"),

        F.count(F.when(F.col("UnitPrice") == 0, 1))
        .alias("zero_price"),

        F.count(F.when(F.col("Quantity") == 0, 1))
        .alias("zero_quantity"),

        F.count(F.when(F.col("Quantity") < 0, 1))
        .alias("negative_quantity")
    ).show()

    # 4. Проверяем нетипичные коды товаров
    print("\n=== НЕТИПИЧНЫЕ КОДЫ ТОВАРОВ ===")

    df.filter(
        ~F.col("StockCode").rlike(
            r"^[0-9]{5}[A-Za-z]*$"
        )
    ).groupBy(
        "StockCode", "Description"
    ).count().orderBy(
        F.desc("count")
    ).show(50, truncate=False)

    # 5. Исключаем операции с неположительной
    # ценой и нулевым количеством
    df = df.filter(
        (F.col("UnitPrice") > 0) &
        (F.col("Quantity") != 0)
    )

    # 6. Определяем тип операции
    is_cancelled = F.upper(
        F.col("InvoiceNo")
    ).startswith("C")

    df = df.withColumn(
        "OperationType",
        F.when(
            is_cancelled & (F.col("Quantity") < 0),
            "Return"
        ).when(
            ~is_cancelled & (F.col("Quantity") > 0),
            "Sale"
        ).otherwise("Other")
    )

    # 7. Определяем товарные позиции
    stock_code = F.upper(F.trim(F.col("StockCode")))

    df = df.withColumn(
        "IsProduct",
        stock_code.rlike(r"^[0-9]{5}[A-Z]*$")
        | stock_code.startswith("DCGS")
        | (stock_code == "PADS")
    )

    # 8. Заполняем отсутствующие названия
    df = df.fillna({
        "Description": "Unknown product"
    })

    # 9. Преобразуем типы данных
    df = df.withColumn(
        "CustomerID",
        F.col("CustomerID").cast("long")
    )

    df = df.withColumn(
        "UnitPrice",
        F.col("UnitPrice").cast("decimal(18,4)")
    )

    # 10. Рассчитываем стоимость позиции
    df = df.withColumn(
        "Revenue",
        F.col("Quantity") * F.col("UnitPrice")
    )

    # 11. Добавляем временные признаки
    df = (
        df
        .withColumn("Date", F.to_date("InvoiceDate"))
        .withColumn("Year", F.year("InvoiceDate"))
        .withColumn("Month", F.month("InvoiceDate"))
        .withColumn("Hour", F.hour("InvoiceDate"))
        .withColumn(
            "DayOfWeek",
            F.dayofweek("InvoiceDate")
        )
    )

    df = df.cache()
    final_count = df.count()

    # 12. Выводим результаты
    print("\n=== РЕЗУЛЬТАТЫ ОЧИСТКИ ===")
    print("Исходное количество строк:", initial_count)
    print("После выбора страны:", uk_count)
    print("Удалено дубликатов:", uk_count - unique_count)
    print("После удаления дубликатов:", unique_count)
    print("После очистки:", final_count)

    print("\n=== ТИПЫ ОПЕРАЦИЙ ===")

    df.groupBy("OperationType").agg(
        F.count("*").alias("Rows"),
        F.countDistinct("InvoiceNo").alias("Invoices"),
        F.sum("Revenue").alias("Revenue")
    ).show(truncate=False)

    print("\n=== ТОВАРНЫЕ КОДЫ ===")

    df.groupBy("IsProduct").count().show()

    # 13. Сохраняем очищенные данные
    df.write.mode("overwrite").parquet(
        "data/processed/cleaned_retail"
    )

    print("\nОчищенные данные сохранены в Parquet.")

    return df