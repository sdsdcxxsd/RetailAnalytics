from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from src.analytics import save_table


def run_ml(df):
    print("\n=== МАШИННОЕ ОБУЧЕНИЕ ===")

    # 1. Отбираем покупки известных клиентов
    sales = df.filter(
        (F.col("IsProduct") == True) &
        (F.col("OperationType") == "Sale") &
        (F.col("CustomerID").isNotNull())
    )

    # 2. Рассчитываем RFM
    last_date = df.agg(F.max("Date")).first()[0]

    rfm = sales.groupBy("CustomerID").agg(
        F.max("Date").alias("LastPurchase"),
        F.countDistinct("InvoiceNo").alias("Frequency"),
        F.sum("Revenue").alias("Monetary")
    )

    rfm = rfm.withColumn(
        "Recency",
        F.datediff(F.lit(last_date), F.col("LastPurchase"))
    )

    rfm = rfm.select(
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary"
    )

    rfm = rfm.withColumn(
        "Monetary", F.col("Monetary").cast("double")
    )

    rfm.show(10, truncate=False)
    print("Количество покупателей:", rfm.count())

    save_table(rfm, "customer_rfm")

    # 3. Объединяем признаки в один вектор
    assembler = VectorAssembler(
        inputCols=["Recency", "Frequency", "Monetary"],
        outputCol="features"
    )

    data = assembler.transform(rfm)

    # 4. Масштабируем признаки
    scaler = StandardScaler(
        inputCol="features",
        outputCol="scaledFeatures"
    )

    scaler_model = scaler.fit(data)
    data = scaler_model.transform(data)

    # 5. Обучаем модель K-Means
    kmeans = KMeans(
        k=3,
        seed=42,
        featuresCol="scaledFeatures"
    )

    model = kmeans.fit(data)

    # Распределяем покупателей по группам
    predictions = model.transform(data)

    # 6. Оцениваем качество кластеризации
    evaluator = ClusteringEvaluator(
        featuresCol="scaledFeatures",
        metricName="silhouette"
    )

    score = evaluator.evaluate(predictions)

    print("\n=== КАЧЕСТВО МОДЕЛИ ===")
    print("Silhouette:", round(score, 4))

    # 7. Анализируем группы покупателей
    segments = predictions.groupBy("prediction").agg(
        F.count("*").alias("Customers"),
        F.round(F.avg("Recency"), 2).alias("AvgRecency"),
        F.round(F.avg("Frequency"), 2).alias("AvgFrequency"),
        F.round(F.avg("Monetary"), 2).alias("AvgMonetary")
    ).orderBy("prediction")

    print("\n=== ГРУППЫ ПОКУПАТЕЛЕЙ ===")
    segments.show(truncate=False)

    # 8. Сохраняем результаты
    customers = predictions.select(
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary",
        "prediction"
    )

    save_table(customers, "customer_segments")
    save_table(segments, "segment_statistics")

    metrics = df.sparkSession.createDataFrame(
        [(3, float(score))],
        ["Clusters", "Silhouette"]
    )

    save_table(metrics, "ml_metrics")

    # Сохраняем обученную модель и масштабирование
    model.write().overwrite().save("results/models/kmeans")
    scaler_model.write().overwrite().save("results/models/scaler")

    print("\nМашинное обучение успешно завершено!")