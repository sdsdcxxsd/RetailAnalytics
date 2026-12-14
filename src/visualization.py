from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def run_visualization():
    print("\n=== СОЗДАНИЕ ГРАФИКОВ ===")

    Path("results/plots").mkdir(parents=True, exist_ok=True)

    # 1. Динамика выручки по месяцам
    monthly = pd.read_csv("results/tables/monthly_sales.csv")

    plt.figure(figsize=(12, 6))
    plt.plot(monthly["YearMonth"], monthly["GrossRevenue"], marker="o")
    plt.title("Динамика выручки по месяцам")
    plt.xlabel("Месяц")
    plt.ylabel("Выручка, £")
    plt.xticks(rotation=45)
    plt.ticklabel_format(style="plain", axis="y")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/plots/monthly_sales.png", dpi=150)
    plt.close()

    # 2. Активность покупателей по часам
    hourly = pd.read_csv("results/tables/hourly_sales.csv")

    plt.figure(figsize=(10, 6))
    plt.bar(hourly["Hour"], hourly["Orders"])
    plt.title("Активность покупателей по часам")
    plt.xlabel("Час")
    plt.ylabel("Количество заказов")
    plt.xticks(hourly["Hour"])
    plt.tight_layout()
    plt.savefig("results/plots/hourly_sales.png", dpi=150)
    plt.close()

    # 3. ТОП-10 товаров по выручке
    products = pd.read_csv("results/tables/top_products_revenue.csv")
    products = products.sort_values("GrossRevenue")

    plt.figure(figsize=(12, 7))
    plt.barh(products["Description"], products["GrossRevenue"])
    plt.title("ТОП-10 товаров по выручке")
    plt.xlabel("Выручка, £")
    plt.tight_layout()
    plt.savefig("results/plots/top_products.png", dpi=150)
    plt.close()

    # 4. Группы покупателей
    segments = pd.read_csv("results/tables/segment_statistics.csv")

    names = {
        0: "Малоактивные",
        1: "VIP",
        2: "Обычные"
    }

    segments["Group"] = segments["prediction"].map(names)

    plt.figure(figsize=(9, 6))
    plt.bar(segments["Group"], segments["Customers"])
    plt.title("Распределение покупателей по группам")
    plt.xlabel("Группа покупателей")
    plt.ylabel("Количество покупателей")
    plt.tight_layout()
    plt.savefig("results/plots/customer_segments.png", dpi=150)
    plt.close()

    print("Все графики успешно сохранены!")