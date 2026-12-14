from pathlib import Path
from pyspark.sql import functions as F


# Сохранение таблицы в CSV
def save_table(df, name):
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    df.toPandas().to_csv(
        f"results/tables/{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )


# Расчёт динамики продаж
def sales_dynamics(sales, period):
    return sales.groupBy(period).agg(
        F.countDistinct("InvoiceNo").alias("Orders"),
        F.sum("Quantity").alias("UnitsSold"),
        F.sum("Revenue").alias("GrossRevenue")
    ).orderBy(period)


def run_analytics(df):

    # Оставляем только товары
    products = df.filter(F.col("IsProduct") == True)

    # Разделяем продажи и возвраты
    sales = products.filter(F.col("OperationType") == "Sale")
    returns = products.filter(F.col("OperationType") == "Return")

    # 1. Основные показатели
    print("\n=== ОСНОВНЫЕ ПОКАЗАТЕЛИ ===")

    kpi = sales.agg(
        F.countDistinct("InvoiceNo").alias("Orders"),
        F.countDistinct("CustomerID").alias("Customers"),
        F.sum("Quantity").alias("UnitsSold"),
        F.sum("Revenue").alias("GrossRevenue")
    )

    return_summary = returns.agg(
        F.countDistinct("InvoiceNo").alias("ReturnInvoices"),
        F.sum(-F.col("Quantity")).alias("UnitsReturned"),
        F.sum(-F.col("Revenue")).alias("ReturnValue")
    )

    kpi = kpi.crossJoin(return_summary)

    kpi = kpi.withColumn(
        "NetRevenue",
        F.col("GrossRevenue") - F.col("ReturnValue")
    )

    kpi = kpi.withColumn(
        "AverageOrderValue",
        F.round(F.col("GrossRevenue") / F.col("Orders"), 2)
    )

    kpi = kpi.withColumn(
        "ReturnRate",
        F.round(F.col("UnitsReturned") / F.col("UnitsSold") * 100, 2)
    )

    kpi.show(truncate=False)
    save_table(kpi, "main_indicators")

    # 2. Динамика продаж
    print("\n=== ДИНАМИКА ПРОДАЖ ===")

    sales = sales.withColumn(
        "YearMonth", F.date_format("InvoiceDate", "yyyy-MM")
    )

    sales = sales.withColumn(
        "WeekStart", F.to_date(F.date_trunc("week", "InvoiceDate"))
    )

    daily = sales_dynamics(sales, "Date")
    weekly = sales_dynamics(sales, "WeekStart")
    monthly = sales_dynamics(sales, "YearMonth")

    monthly.show(20, truncate=False)

    save_table(daily, "daily_dynamics")
    save_table(weekly, "weekly_dynamics")
    save_table(monthly, "monthly_sales")

    # 3. Активность покупателей
    print("\n=== АКТИВНОСТЬ ПОКУПАТЕЛЕЙ ===")

    hourly = sales_dynamics(sales, "Hour")
    weekday = sales_dynamics(sales, "DayOfWeek")

    hourly.show(24)
    weekday.show(7)

    save_table(hourly, "hourly_sales")
    save_table(weekday, "weekday_sales")

    # 4. Популярные товары
    print("\n=== ПОПУЛЯРНЫЕ ТОВАРЫ ===")

    product_stats = sales.groupBy("StockCode").agg(
        F.max("Description").alias("Description"),
        F.sum("Quantity").alias("UnitsSold"),
        F.sum("Revenue").alias("GrossRevenue")
    )

    top_quantity = product_stats.orderBy(
        F.desc("UnitsSold")
    ).limit(10)

    top_revenue = product_stats.orderBy(
        F.desc("GrossRevenue")
    ).limit(10)

    top_quantity.show(truncate=False)
    top_revenue.show(truncate=False)

    save_table(top_quantity, "top_products_quantity")
    save_table(top_revenue, "top_products_revenue")

    # 5. Доля выручки ТОП-10 товаров
    print("\n=== КОНЦЕНТРАЦИЯ ВЫРУЧКИ ===")

    total = sales.agg(F.sum("Revenue")).first()[0]
    top_total = top_revenue.agg(F.sum("GrossRevenue")).first()[0]

    share = round(top_total / total * 100, 2)

    print("Доля выручки ТОП-10 товаров:", share, "%")

    concentration = df.sparkSession.createDataFrame(
        [(float(share),)], ["Top10Share"]
    )

    save_table(concentration, "revenue_concentration")

    # 6. Анализ возвратов по товарам
    print("\n=== АНАЛИЗ ВОЗВРАТОВ ===")

    return_stats = returns.groupBy("StockCode").agg(
        F.max("Description").alias("ReturnDescription"),
        F.sum(-F.col("Quantity")).alias("UnitsReturned")
    )

    product_returns = product_stats.join(
        return_stats, "StockCode", "full"
    )

    product_returns = product_returns.fillna({
        "UnitsReturned": 0,
        "UnitsSold": 0,
        "GrossRevenue": 0
    })

    # Восстанавливаем названия товаров, у которых были только возвраты
    product_returns = product_returns.withColumn(
        "Description",
        F.coalesce("Description", "ReturnDescription")
    ).drop("ReturnDescription")

    # Рассчитываем долю возвратов, если у товара были продажи
    product_returns = product_returns.withColumn(
        "ReturnRate",
        F.when(
            F.col("UnitsSold") > 0,
            F.round(
                F.col("UnitsReturned") / F.col("UnitsSold") * 100, 2
            )
        )
    )

    top_returns = product_returns.orderBy(
        F.desc("UnitsReturned")
    ).limit(10)

    top_return_rate = product_returns.filter(
        F.col("UnitsSold") >= 100
    ).orderBy(F.desc("ReturnRate")).limit(10)

    top_returns.show(truncate=False)
    top_return_rate.show(truncate=False)

    save_table(top_returns, "top_returns")
    save_table(top_return_rate, "top_return_rate")

    print("\nАналитика успешно завершена!")