"""Компьютерная работа № 4.

Описательный статистический анализ задержек авиарейсов.
Индивидуальное задание — вариант 4 «Сравнение аэропортов отправления».
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    PROCESSED_DIR,
    REPORTS_DIR,
    md_table,
    plt,
    save_figure,
    save_table,
)

TABLES_PATH = REPORTS_DIR / "work_04_tables.md"

analysis_df = pd.read_parquet(PROCESSED_DIR / "flights_2008_analysis_sample.parquet")
analysis_df["FlightDate"] = pd.to_datetime(analysis_df["FlightDate"], errors="coerce")

md_sections: list[str] = []


def add_markdown(title: str, body: str) -> None:
    md_sections.append(f"## {title}\n\n{body}\n")


# ---------------------------------------------------------------------------
# Шаг 1. Проверка аналитической выборки
# ---------------------------------------------------------------------------

print("Размер аналитической выборки:", analysis_df.shape)

status_check = analysis_df[["Cancelled", "Diverted"]].value_counts(dropna=False)
print("\n=== Статусы в выборке ===")
print(status_check.to_string())

delay_missing = analysis_df[["DepDelay", "ArrDelay"]].isna().sum()
print("\nПропуски в задержках:")
print(delay_missing.to_string())
print("\nТипы полей задержек:")
print(analysis_df[["DepDelay", "ArrDelay"]].dtypes.to_string())

sample_check = pd.DataFrame({
    "показатель": [
        "Строк в аналитической выборке",
        "Отменённых рейсов",
        "Перенаправленных рейсов",
        "Пропусков DepDelay",
        "Пропусков ArrDelay",
        "Период",
        "Перевозчиков",
        "Аэропортов отправления",
    ],
    "значение": [
        len(analysis_df),
        int((analysis_df["Cancelled"] == 1).sum()),
        int((analysis_df["Diverted"] == 1).sum()),
        int(analysis_df["DepDelay"].isna().sum()),
        int(analysis_df["ArrDelay"].isna().sum()),
        f"{analysis_df['FlightDate'].min():%d.%m.%Y} — {analysis_df['FlightDate'].max():%d.%m.%Y}",
        analysis_df["UniqueCarrier"].nunique(),
        analysis_df["Origin"].nunique(),
    ],
})
save_table(sample_check, "work_04_sample_check")
add_markdown("Проверка аналитической выборки", md_table(
    sample_check.set_index("показатель")
))

# ---------------------------------------------------------------------------
# Шаг 2. Базовые и расширенные статистики
# ---------------------------------------------------------------------------

delay_columns = ["DepDelay", "ArrDelay"]

percentiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]

basic_statistics = analysis_df[delay_columns].describe(
    percentiles=percentiles
).T

basic_statistics = basic_statistics.rename(columns={
    "count": "n", "mean": "среднее", "std": "станд. откл.",
    "min": "минимум", "max": "максимум",
})
print("\n=== Основные статистики ===")
print(basic_statistics.round(2).to_string())
save_table(basic_statistics, "work_04_basic_statistics")
add_markdown("Основные описательные статистики задержек, мин", md_table(
    basic_statistics
))

extended_statistics = pd.DataFrame(index=delay_columns)
extended_statistics["count"] = analysis_df[delay_columns].count()
extended_statistics["mean"] = analysis_df[delay_columns].mean()
extended_statistics["median"] = analysis_df[delay_columns].median()
extended_statistics["variance"] = analysis_df[delay_columns].var()
extended_statistics["std"] = analysis_df[delay_columns].std()
extended_statistics["minimum"] = analysis_df[delay_columns].min()
extended_statistics["maximum"] = analysis_df[delay_columns].max()
extended_statistics["q25"] = analysis_df[delay_columns].quantile(0.25)
extended_statistics["q75"] = analysis_df[delay_columns].quantile(0.75)
extended_statistics["iqr"] = extended_statistics["q75"] - extended_statistics["q25"]
extended_statistics["skewness"] = analysis_df[delay_columns].skew()

extended_statistics = extended_statistics.rename(columns={
    "count": "n", "mean": "среднее", "median": "медиана",
    "variance": "дисперсия", "std": "станд. откл.",
    "minimum": "минимум", "maximum": "максимум",
    "q25": "Q1", "q75": "Q3", "iqr": "IQR", "skewness": "асимметрия",
})
print("\n=== Расширенные статистики ===")
print(extended_statistics.round(2).to_string())
save_table(extended_statistics, "work_04_extended_statistics")
add_markdown("Расширенные статистики задержек", md_table(extended_statistics))

# ---------------------------------------------------------------------------
# Шаг 3. Классификация рейсов по величине задержки
# ---------------------------------------------------------------------------


def classify_delay(value):
    if pd.isna(value):
        return pd.NA
    if value < 0:
        return "Раньше расписания"
    if value < 15:
        return "От 0 до 14 минут"
    if value < 60:
        return "От 15 до 59 минут"
    if value < 180:
        return "От 60 до 179 минут"
    return "180 минут и более"


analysis_df["DepartureStatus"] = analysis_df["DepDelay"].apply(classify_delay)
analysis_df["ArrivalStatus"] = analysis_df["ArrDelay"].apply(classify_delay)

category_order = [
    "Раньше расписания", "От 0 до 14 минут", "От 15 до 59 минут",
    "От 60 до 179 минут", "180 минут и более",
]


def category_summary(series):
    count = series.value_counts(dropna=False).reindex(category_order)
    share = (count / count.sum() * 100).round(2)
    return pd.DataFrame({"рейсов": count, "доля, %": share})


departure_status_summary = category_summary(analysis_df["DepartureStatus"])
arrival_status_summary = category_summary(analysis_df["ArrivalStatus"])

print("\n=== Классификация по задержке отправления ===")
print(departure_status_summary.to_string())
print("\n=== Классификация по задержке прибытия ===")
print(arrival_status_summary.to_string())
save_table(departure_status_summary, "work_04_departure_status")
save_table(arrival_status_summary, "work_04_arrival_status")
add_markdown("Классификация рейсов по задержке отправления", md_table(
    departure_status_summary
))
add_markdown("Классификация рейсов по задержке прибытия", md_table(
    arrival_status_summary
))

# ---------------------------------------------------------------------------
# Шаг 4. Доли для нескольких порогов
# ---------------------------------------------------------------------------

thresholds = [0, 15, 30, 60, 120, 180]

threshold_results = []
for threshold in thresholds:
    threshold_results.append({
        "порог, мин": threshold,
        "отправление, шт.": int((analysis_df["DepDelay"] >= threshold).sum()),
        "отправление, %": float((analysis_df["DepDelay"] >= threshold).mean() * 100),
        "прибытие, шт.": int((analysis_df["ArrDelay"] >= threshold).sum()),
        "прибытие, %": float((analysis_df["ArrDelay"] >= threshold).mean() * 100),
    })

threshold_table = pd.DataFrame(threshold_results)
print("\n=== Доли рейсов с задержкой не менее порога ===")
print(threshold_table.round(2).to_string(index=False))
save_table(threshold_table, "work_04_thresholds")
add_markdown("Доля рейсов с задержкой не менее указанного порога", md_table(
    threshold_table.set_index("порог, мин")
))

# ---------------------------------------------------------------------------
# Шаг 5–7. Гистограммы
# ---------------------------------------------------------------------------

dep_low = analysis_df["DepDelay"].quantile(0.01)
dep_high = analysis_df["DepDelay"].quantile(0.99)
dep_central = analysis_df.loc[
    analysis_df["DepDelay"].between(dep_low, dep_high), "DepDelay"
]

figure, axes = plt.subplots(1, 2, figsize=(14, 4.6))

axes[0].hist(analysis_df["DepDelay"], bins=100, color="steelblue",
             edgecolor="white")
axes[0].set_title("Полный диапазон")
axes[0].set_xlabel("Задержка отправления, мин")
axes[0].set_ylabel("Число рейсов")

axes[1].hist(dep_central, bins=80, color="steelblue", edgecolor="white")
axes[1].axvline(analysis_df["DepDelay"].mean(), color="red", linestyle="--",
                linewidth=2, label="Среднее")
axes[1].axvline(analysis_df["DepDelay"].median(), color="black",
                linestyle="-", linewidth=2, label="Медиана")
axes[1].set_title("Центральные 98%")
axes[1].set_xlabel("Задержка отправления, мин")
axes[1].legend()

figure.suptitle("Распределение задержки отправления")
figure.tight_layout()
save_figure("лаб4_01_задержка_отправления")

arr_low = analysis_df["ArrDelay"].quantile(0.01)
arr_high = analysis_df["ArrDelay"].quantile(0.99)
arr_central = analysis_df.loc[
    analysis_df["ArrDelay"].between(arr_low, arr_high), "ArrDelay"
]

figure, axis = plt.subplots(figsize=(11, 5))
axis.hist(arr_central, bins=80, color="darkorange", edgecolor="white")
axis.axvline(analysis_df["ArrDelay"].mean(), color="red", linestyle="--",
             linewidth=2, label="Среднее")
axis.axvline(analysis_df["ArrDelay"].median(), color="black", linestyle="-",
             linewidth=2, label="Медиана")
axis.axvline(15, color="darkgreen", linestyle=":", linewidth=2,
             label="Порог 15 минут")
axis.set_title("Центральные 98% распределения задержки прибытия")
axis.set_xlabel("Задержка прибытия, мин")
axis.set_ylabel("Число рейсов")
axis.legend()
save_figure("лаб4_02_задержка_прибытия_98")

comparison_low = min(dep_low, arr_low)
comparison_high = max(dep_high, arr_high)
plot_sample = analysis_df.loc[
    analysis_df["DepDelay"].between(comparison_low, comparison_high)
    & analysis_df["ArrDelay"].between(comparison_low, comparison_high)
]

figure, axis = plt.subplots(figsize=(11, 5))
axis.hist(plot_sample["DepDelay"], bins=80, alpha=0.55,
          label="Задержка отправления", color="steelblue")
axis.hist(plot_sample["ArrDelay"], bins=80, alpha=0.55,
          label="Задержка прибытия", color="darkorange")
axis.set_title("Сравнение распределений задержки отправления и прибытия")
axis.set_xlabel("Задержка, мин")
axis.set_ylabel("Число рейсов")
axis.legend()
save_figure("лаб4_03_сравнение_распределений")

# ---------------------------------------------------------------------------
# Шаг 8. Диаграммы размаха
# ---------------------------------------------------------------------------

figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
boxplot_data = [analysis_df["DepDelay"].dropna(), analysis_df["ArrDelay"].dropna()]

axes[0].boxplot(boxplot_data, tick_labels=["Отправление", "Прибытие"],
                showfliers=False)
axes[0].set_title("Без выбросов")
axes[0].set_ylabel("Задержка, мин")
axes[0].grid(axis="y", alpha=0.3)

axes[1].boxplot(boxplot_data, tick_labels=["Отправление", "Прибытие"],
                showfliers=True,
                flierprops={"markersize": 2, "marker": "o", "alpha": 0.4})
axes[1].set_title("С выбросами")
axes[1].grid(axis="y", alpha=0.3)

figure.suptitle("Задержки отправления и прибытия")
figure.tight_layout()
save_figure("лаб4_04_боксплот")

# ---------------------------------------------------------------------------
# Шаг 9. Выбросы методом IQR
# ---------------------------------------------------------------------------

q1 = analysis_df["ArrDelay"].quantile(0.25)
q3 = analysis_df["ArrDelay"].quantile(0.75)
iqr = q3 - q1

lower_iqr_bound = q1 - 1.5 * iqr
upper_iqr_bound = q3 + 1.5 * iqr

print("\n=== Границы IQR для ArrDelay ===")
print(f"Q1 = {q1:.2f}; Q3 = {q3:.2f}; IQR = {iqr:.2f}")
print(f"Нижняя граница: {lower_iqr_bound:.2f}")
print(f"Верхняя граница: {upper_iqr_bound:.2f}")

analysis_df["ArrDelayIQRFlag"] = (
    (analysis_df["ArrDelay"] < lower_iqr_bound)
    | (analysis_df["ArrDelay"] > upper_iqr_bound)
)

iqr_outlier_count = int(analysis_df["ArrDelayIQRFlag"].sum())
iqr_outlier_share = analysis_df["ArrDelayIQRFlag"].mean() * 100

print("Число статистических выбросов:", iqr_outlier_count)
print(f"Доля статистических выбросов: {iqr_outlier_share:.2f}%")

upper_outliers = int((analysis_df["ArrDelay"] > upper_iqr_bound).sum())
lower_outliers = int((analysis_df["ArrDelay"] < lower_iqr_bound).sum())

iqr_table = pd.DataFrame({
    "показатель": ["Q1", "Q3", "IQR", "Нижняя граница", "Верхняя граница",
                   "Выбросов ниже границы", "Выбросов выше границы",
                   "Всего выбросов", "Доля выбросов, %"],
    "значение": [
        round(float(q1), 2), round(float(q3), 2), round(float(iqr), 2),
        round(float(lower_iqr_bound), 2), round(float(upper_iqr_bound), 2),
        lower_outliers, upper_outliers, iqr_outlier_count,
        round(iqr_outlier_share, 2),
    ],
})
save_table(iqr_table, "work_04_iqr")


# ---------------------------------------------------------------------------
# Шаг 10. Экстремальные задержки
# ---------------------------------------------------------------------------

extreme_columns = [
    "FlightDate", "UniqueCarrier", "FlightNum", "TailNum", "Origin", "Dest",
    "CRSDepTime", "DepTime", "DepDelay", "CRSArrTime", "ArrTime", "ArrDelay",
    "ActualElapsedTime", "CRSElapsedTime", "CarrierDelay", "WeatherDelay",
    "NASDelay", "SecurityDelay", "LateAircraftDelay",
]
available_extreme_columns = [c for c in extreme_columns if c in analysis_df.columns]

largest_arrival_delays = (
    analysis_df.sort_values("ArrDelay", ascending=False)
    [available_extreme_columns]
    .head(20)
)
earliest_arrivals = (
    analysis_df.sort_values("ArrDelay", ascending=True)
    [available_extreme_columns]
    .head(20)
)

print("\n=== 20 наибольших задержек прибытия ===")
print(largest_arrival_delays.to_string(index=False))
print("\n=== 20 наиболее ранних прибытий ===")
print(earliest_arrivals.to_string(index=False))

save_table(largest_arrival_delays, "work_04_largest_delays")
save_table(earliest_arrivals, "work_04_earliest_arrivals")

display_columns = [
    "FlightDate", "UniqueCarrier", "FlightNum", "Origin", "Dest",
    "CRSDepTime", "DepDelay", "ArrDelay", "ActualElapsedTime", "CRSElapsedTime",
]
top_delays_display = largest_arrival_delays.head(5)[display_columns].copy()
top_delays_display["FlightDate"] = top_delays_display["FlightDate"].dt.strftime("%d.%m.%Y")
top_delays_display["FlightNum"] = top_delays_display["FlightNum"].astype(str)
top_delays_display["CRSDepTime"] = (
    top_delays_display["CRSDepTime"].astype("Int64").astype(str)
)
add_markdown("5 рейсов с наибольшей задержкой прибытия", md_table(
    top_delays_display.set_index("FlightDate")
))

largest = largest_arrival_delays.head(5)
largest_consistency = pd.DataFrame({
    "рейс": [
        f"{row['UniqueCarrier']} {row['FlightNum']} {row['Origin']}–{row['Dest']}"
        for _, row in largest.iterrows()
    ],
    "ArrDelay": largest["ArrDelay"].to_numpy(dtype=float),
    "DepDelay": largest["DepDelay"].to_numpy(dtype=float),
    "разница ArrDelay − DepDelay": (
        largest["ArrDelay"] - largest["DepDelay"]
    ).to_numpy(dtype=float),
    "причины заполнены": largest[
        ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay",
         "LateAircraftDelay"]
    ].notna().any(axis=1).to_numpy(),
})
save_table(largest_consistency, "work_04_extreme_consistency")

# ---------------------------------------------------------------------------
# Шаг 11. Изменение задержки между отправлением и прибытием
# ---------------------------------------------------------------------------

analysis_df["DelayChange"] = analysis_df["ArrDelay"] - analysis_df["DepDelay"]

delay_change_statistics = (
    analysis_df["DelayChange"]
    .describe(percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    .round(2)
    .rename(index={
        "count": "n",
        "mean": "среднее",
        "std": "станд. откл.",
        "min": "минимум",
        "50%": "медиана",
        "max": "максимум",
    })
)
print("\n=== Изменение задержки ===")
print(delay_change_statistics.to_string())
save_table(delay_change_statistics.to_frame("значение"), "work_04_delay_change_stats")
add_markdown("Статистики изменения задержки ArrDelay − DepDelay, мин", md_table(
    delay_change_statistics.to_frame("значение")
))


def classify_delay_change(value):
    if pd.isna(value):
        return pd.NA
    if value < 0:
        return "Задержка уменьшилась"
    if value > 0:
        return "Задержка увеличилась"
    return "Без изменения"


analysis_df["DelayChangeStatus"] = analysis_df["DelayChange"].apply(
    classify_delay_change
)

change_order = ["Задержка уменьшилась", "Без изменения", "Задержка увеличилась"]
change_counts = (
    analysis_df["DelayChangeStatus"].value_counts().reindex(change_order)
)
delay_change_summary = pd.DataFrame({
    "рейсов": change_counts,
    "доля, %": (change_counts / len(analysis_df) * 100).round(2),
})
print(delay_change_summary.to_string())
save_table(delay_change_summary, "work_04_delay_change_summary")

change_low = analysis_df["DelayChange"].quantile(0.01)
change_high = analysis_df["DelayChange"].quantile(0.99)
delay_change_central = analysis_df.loc[
    analysis_df["DelayChange"].between(change_low, change_high), "DelayChange"
]

figure, axis = plt.subplots(figsize=(11, 5))
axis.hist(delay_change_central, bins=80, color="mediumpurple", edgecolor="white")
axis.axvline(0, color="black", linestyle="--", linewidth=2)
axis.set_title("Изменение задержки между отправлением и прибытием (98%)")
axis.set_xlabel("ArrDelay − DepDelay, мин")
axis.set_ylabel("Число рейсов")
save_figure("лаб4_05_изменение_задержки")

# ---------------------------------------------------------------------------
# Шаг 12. Связь задержек
# ---------------------------------------------------------------------------

sample_size = min(50_000, len(analysis_df))
scatter_sample = analysis_df.sample(n=sample_size, random_state=42)

plot_min = min(scatter_sample["DepDelay"].quantile(0.01),
               scatter_sample["ArrDelay"].quantile(0.01))
plot_max = max(scatter_sample["DepDelay"].quantile(0.99),
               scatter_sample["ArrDelay"].quantile(0.99))

figure, axis = plt.subplots(figsize=(8, 7))
axis.scatter(scatter_sample["DepDelay"], scatter_sample["ArrDelay"],
             alpha=0.15, s=10, color="steelblue")
axis.plot([plot_min, plot_max], [plot_min, plot_max],
          color="red", linestyle="--", label="ArrDelay = DepDelay")
axis.set_xlim(plot_min, plot_max)
axis.set_ylim(plot_min, plot_max)
axis.set_title("Связь задержки отправления и прибытия")
axis.set_xlabel("Задержка отправления, мин")
axis.set_ylabel("Задержка прибытия, мин")
axis.legend()
save_figure("лаб4_06_связь_задержек")

pearson_correlation = analysis_df[["DepDelay", "ArrDelay"]].corr(
    method="pearson"
).iloc[0, 1]
spearman_correlation = analysis_df[["DepDelay", "ArrDelay"]].corr(
    method="spearman"
).iloc[0, 1]

correlation_table = pd.DataFrame({
    "коэффициент": ["Пирсон", "Спирмен"],
    "значение": [round(float(pearson_correlation), 3),
                 round(float(spearman_correlation), 3)],
})
print(f"\nКорреляция Пирсона: {pearson_correlation:.3f}")
print(f"Корреляция Спирмена: {spearman_correlation:.3f}")
save_table(correlation_table, "work_04_correlation")
correlation_display = correlation_table.copy()
correlation_display["значение"] = correlation_display["значение"].map(
    lambda value: f"{value:.3f}".replace(".", ",")
)
save_table(correlation_display, "work_04_correlation_display")

# ---------------------------------------------------------------------------
# Шаг 13. Компенсация задержки отправления
# ---------------------------------------------------------------------------

departure_delayed = analysis_df.loc[analysis_df["DepDelay"] >= 15].copy()
departure_delayed["RecoveredMinutes"] = (
    departure_delayed["DepDelay"] - departure_delayed["ArrDelay"]
)

recovery_summary = pd.Series({
    "Число рейсов с DepDelay >= 15": len(departure_delayed),
    "Задержка уменьшилась, %": (departure_delayed["RecoveredMinutes"] > 0).mean() * 100,
    "Задержка не изменилась, %": (departure_delayed["RecoveredMinutes"] == 0).mean() * 100,
    "Задержка увеличилась, %": (departure_delayed["RecoveredMinutes"] < 0).mean() * 100,
    "Среднее уменьшение задержки, мин": departure_delayed["RecoveredMinutes"].mean(),
    "Медианное уменьшение задержки, мин": departure_delayed["RecoveredMinutes"].median(),
})
print("\n=== Компенсация задержки отправления ===")
print(recovery_summary.round(2).to_string())
save_table(recovery_summary.to_frame("значение"), "work_04_recovery")


recovered_to_below_15 = (departure_delayed["ArrDelay"] < 15).mean() * 100
print(f"Доля рейсов, снизивших задержку прибытия ниже 15 минут: "
      f"{recovered_to_below_15:.2f}%")

# ---------------------------------------------------------------------------
# Шаг 14. Сравнение по месяцам
# ---------------------------------------------------------------------------

monthly_delay_summary = (
    analysis_df.groupby("Month")
    .agg(
        рейсов=("ArrDelay", "size"),
        средняя_приб=("ArrDelay", "mean"),
        медиана_приб=("ArrDelay", "median"),
        p90_приб=("ArrDelay", lambda values: values.quantile(0.90)),
        доля_15=("ArrDelay", lambda values: (values >= 15).mean() * 100),
        доля_60=("ArrDelay", lambda values: (values >= 60).mean() * 100),
    )
    .round(2)
)
print("\n=== Задержки по месяцам ===")
print(monthly_delay_summary.to_string())
save_table(monthly_delay_summary, "work_04_monthly")
add_markdown("Задержки по месяцам", md_table(monthly_delay_summary))

figure, axis = plt.subplots(figsize=(11, 5))
axis.plot(monthly_delay_summary.index, monthly_delay_summary["средняя_приб"],
          marker="o", label="Средняя задержка прибытия")
axis.plot(monthly_delay_summary.index, monthly_delay_summary["медиана_приб"],
          marker="s", label="Медианная задержка прибытия")
axis.set_xticks(range(1, 13))
axis.set_title("Средняя и медианная задержка прибытия по месяцам")
axis.set_xlabel("Месяц")
axis.set_ylabel("Задержка, мин")
axis.legend()
save_figure("лаб4_08_по_месяцам")

# ---------------------------------------------------------------------------
# Шаг 15. Эмпирическая функция распределения
# ---------------------------------------------------------------------------

arr_delay_sorted = np.sort(analysis_df["ArrDelay"].dropna().to_numpy())
cumulative_probability = np.arange(1, len(arr_delay_sorted) + 1) / len(arr_delay_sorted)

figure, axis = plt.subplots(figsize=(11, 5))
axis.plot(arr_delay_sorted, cumulative_probability, color="darkorange")
axis.axvline(15, color="red", linestyle="--", label="15 минут")
axis.axhline(0.90, color="gray", linestyle=":", label="90% рейсов")
axis.set_xlim(arr_low, arr_high)
axis.set_title("Эмпирическая функция распределения задержки прибытия")
axis.set_xlabel("Задержка прибытия, мин")
axis.set_ylabel("Доля рейсов с задержкой не более указанной")
axis.legend()
save_figure("лаб4_07_функция_распределения")

# ---------------------------------------------------------------------------
# Шаг 16. Сохранение
# ---------------------------------------------------------------------------

extended_statistics.to_csv(REPORTS_DIR / "work_04_delay_statistics.csv",
                           sep=";", decimal=",", encoding="utf-8-sig")
threshold_table.to_csv(REPORTS_DIR / "work_04_delay_thresholds.csv",
                       sep=";", decimal=",", encoding="utf-8-sig", index=False)
monthly_delay_summary.to_csv(REPORTS_DIR / "work_04_monthly_summary.csv",
                             sep=";", decimal=",", encoding="utf-8-sig")
analysis_df.to_parquet(
    PROCESSED_DIR / "flights_2008_delay_analysis.parquet", index=False
)
print("\n[данные] flights_2008_delay_analysis.parquet сохранён")

# ---------------------------------------------------------------------------
# Вариант 4. Сравнение аэропортов отправления
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("ВАРИАНТ 4. СРАВНЕНИЕ АЭРОПОРТОВ ОТПРАВЛЕНИЯ")
print("=" * 70)

MIN_FLIGHTS = 1000

origin_groups = analysis_df.groupby("Origin")
airport_source = pd.DataFrame({
    "рейсов": origin_groups.size(),
    "средняя DepDelay": origin_groups["DepDelay"].mean(),
    "медиана DepDelay": origin_groups["DepDelay"].median(),
    "p90 DepDelay": origin_groups["DepDelay"].quantile(0.90),
    "p95 DepDelay": origin_groups["DepDelay"].quantile(0.95),
    "доля >= 15 мин, %": origin_groups["DepDelay"].apply(
        lambda values: (values >= 15).mean() * 100
    ),
    "среднее TaxiOut": origin_groups["TaxiOut"].mean(),
    "медиана TaxiOut": origin_groups["TaxiOut"].median(),
    "средняя ArrDelay": origin_groups["ArrDelay"].mean(),
})

airport_source = airport_source[airport_source["рейсов"] >= MIN_FLIGHTS]
airport_source = airport_source.sort_values("средняя DepDelay", ascending=False)
airport_table = airport_source.round(2)

print(f"\nАэропортов с числом рейсов не менее {MIN_FLIGHTS}: {len(airport_table)}")
print(airport_table.to_string())
save_table(airport_table, "work_04_v4_airports")

top_airports = airport_table.head(10)
bottom_airports = airport_table.tail(5)
add_markdown(
    f"Аэропорты отправления с наибольшей средней задержкой (не менее {MIN_FLIGHTS} рейсов)",
    md_table(top_airports),
)


figure, axis = plt.subplots(figsize=(10, 6))
plot_slice = airport_table.head(15).iloc[::-1]
bars = axis.barh(plot_slice.index, plot_slice["средняя DepDelay"],
                 color="indianred")
axis.set_xlabel("Средняя задержка отправления, мин")
axis.set_ylabel("Аэропорт отправления")
axis.set_title(
    f"15 аэропортов с наибольшей средней задержкой отправления "
    f"(не менее {MIN_FLIGHTS} рейсов)"
)
for bar, value, flights in zip(bars, plot_slice["средняя DepDelay"],
                               plot_slice["рейсов"]):
    axis.text(value + 0.3, bar.get_y() + bar.get_height() / 2,
              f"{value:.1f} (n={flights})", va="center", fontsize=8)
axis.set_xlim(0, plot_slice["средняя DepDelay"].max() * 1.28)
save_figure("лаб4_09_аэропорты_средняя_задержка")

figure, axes = plt.subplots(1, 2, figsize=(15, 6))

for axis, column, title in [
    (axes[0], "средняя DepDelay", "Средняя задержка отправления"),
    (axes[1], "медиана DepDelay", "Медианная задержка отправления"),
]:
    axis.scatter(airport_table["среднее TaxiOut"], airport_table[column],
                 s=airport_table["рейсов"] / 40, alpha=0.6, color="steelblue")
    for code in airport_table.index:
        axis.annotate(code, (airport_table.loc[code, "среднее TaxiOut"],
                             airport_table.loc[code, column]),
                      fontsize=7, xytext=(3, 3), textcoords="offset points")
    axis.set_xlabel("Среднее TaxiOut, мин")
    axis.set_ylabel(f"{title}, мин")
    axis.set_title(title)
    axis.grid(alpha=0.3)

figure.suptitle("Связь среднего времени руления и задержки отправления по аэропортам")
save_figure("лаб4_10_руление_и_задержка")

relation_table = pd.DataFrame({
    "пара показателей": [
        "среднее TaxiOut — средняя DepDelay",
        "среднее TaxiOut — медиана DepDelay",
        "медиана TaxiOut — медиана DepDelay",
        "среднее TaxiOut — p90 DepDelay",
        "среднее TaxiOut — доля >= 15 мин",
    ],
    "Пирсон": [
        airport_source["среднее TaxiOut"].corr(airport_source["средняя DepDelay"]),
        airport_source["среднее TaxiOut"].corr(airport_source["медиана DepDelay"]),
        airport_source["медиана TaxiOut"].corr(airport_source["медиана DepDelay"]),
        airport_source["среднее TaxiOut"].corr(airport_source["p90 DepDelay"]),
        airport_source["среднее TaxiOut"].corr(airport_source["доля >= 15 мин, %"]),
    ],
    "Спирмен": [
        airport_source["среднее TaxiOut"].corr(airport_source["средняя DepDelay"],
                                              method="spearman"),
        airport_source["среднее TaxiOut"].corr(airport_source["медиана DepDelay"],
                                              method="spearman"),
        airport_source["медиана TaxiOut"].corr(airport_source["медиана DepDelay"],
                                              method="spearman"),
        airport_source["среднее TaxiOut"].corr(airport_source["p90 DepDelay"],
                                              method="spearman"),
        airport_source["среднее TaxiOut"].corr(airport_source["доля >= 15 мин, %"],
                                              method="spearman"),
    ],
}).round(3)

print("\n=== Связь TaxiOut и задержки по аэропортам ===")
print(relation_table.to_string(index=False))
save_table(relation_table, "work_04_v4_relation")
relation_display = relation_table.copy()
for column in ["Пирсон", "Спирмен"]:
    relation_display[column] = relation_display[column].map(
        lambda value: f"{value:.3f}".replace(".", ",").replace("-", "\u2212")
    )
add_markdown("Корреляция показателей руления и задержки по аэропортам (вариант 4)",
             md_table(relation_display.set_index("пара показателей")))

consistency = pd.DataFrame({
    "аэропорт": airport_source.index,
    "ранг по средней": airport_source["средняя DepDelay"].rank(ascending=False).astype(int),
    "ранг по медиане": airport_source["медиана DepDelay"].rank(ascending=False).astype(int),
    "ранг по p95": airport_source["p95 DepDelay"].rank(ascending=False).astype(int),
    "ранг по TaxiOut": airport_source["среднее TaxiOut"].rank(ascending=False).astype(int),
})
shift = (consistency["ранг по средней"] - consistency["ранг по медиане"]).abs()
consistency["сдвиг ранга (среднее−медиана)"] = shift
largest_shift = consistency.sort_values("сдвиг ранга (среднее−медиана)",
                                        ascending=False).head(6)

rank_correlation = consistency[["ранг по средней", "ранг по медиане"]].corr(
    method="spearman"
).iloc[0, 1]
print("\nРанговая корреляция среднего и медианы:", round(float(rank_correlation), 3))
save_table(largest_shift, "work_04_v4_rank_shift")

high_taxi = airport_source[airport_source["среднее TaxiOut"]
                          >= airport_source["среднее TaxiOut"].median()]
low_taxi = airport_source[airport_source["среднее TaxiOut"]
                         < airport_source["среднее TaxiOut"].median()]

group_comparison = pd.DataFrame({
    "группа": ["Аэропорты с TaxiOut выше медианы",
               "Аэропорты с TaxiOut ниже медианы"],
    "аэропортов": [len(high_taxi), len(low_taxi)],
    "средняя DepDelay": [round(high_taxi["средняя DepDelay"].mean(), 2),
                         round(low_taxi["средняя DepDelay"].mean(), 2)],
    "медиана DepDelay": [round(high_taxi["медиана DepDelay"].mean(), 2),
                         round(low_taxi["медиана DepDelay"].mean(), 2)],
    "доля >= 15 мин, %": [round(high_taxi["доля >= 15 мин, %"].mean(), 2),
                          round(low_taxi["доля >= 15 мин, %"].mean(), 2)],
})
print("\n=== Группы по интенсивности руления ===")
print(group_comparison.to_string(index=False))
save_table(group_comparison, "work_04_v4_group_comparison")
add_markdown("Сравнение групп аэропортов по интенсивности руления (вариант 4)",
             md_table(group_comparison.set_index("группа")))

TABLES_PATH.write_text("\n".join(md_sections), encoding="utf-8")
print(f"\n[таблицы Markdown] {TABLES_PATH.name}")
print("\nРабота № 4 завершена.")