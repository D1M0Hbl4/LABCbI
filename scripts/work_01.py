"""Компьютерная работа № 1.

Первичный аудит и составление паспорта набора данных.
Индивидуальное задание — вариант 4 «Воздушные суда».
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DATA_DIR,
    REPORTS_DIR,
    md_table,
    plt,
    save_figure,
    save_table,
)

DATA_PATH = DATA_DIR / "flights_2008.csv"
TABLES_PATH = REPORTS_DIR / "work_01_tables.md"

df = pd.read_csv(DATA_PATH, low_memory=False)

md_sections: list[str] = []


def add_markdown(title: str, body: str) -> None:
    md_sections.append(f"## {title}\n\n{body}\n")


# ---------------------------------------------------------------------------
# 1. Проверка структуры
# ---------------------------------------------------------------------------

required_columns = {
    "Year", "Month", "DayofMonth", "DayOfWeek",
    "DepTime", "CRSDepTime", "ArrTime", "CRSArrTime",
    "UniqueCarrier", "FlightNum", "TailNum",
    "ActualElapsedTime", "CRSElapsedTime", "AirTime",
    "ArrDelay", "DepDelay", "Origin", "Dest", "Distance",
    "TaxiIn", "TaxiOut", "Cancelled", "CancellationCode",
    "Diverted", "CarrierDelay", "WeatherDelay", "NASDelay",
    "SecurityDelay", "LateAircraftDelay",
}

missing_columns = required_columns - set(df.columns)
if missing_columns:
    raise ValueError(f"В файле отсутствуют обязательные поля: {sorted(missing_columns)}")
print("Все обязательные поля присутствуют.")

df_raw = df.copy()

n_rows, n_columns = df.shape
print("\n=== Размер таблицы ===")
print("Число строк:", n_rows)
print("Число столбцов:", n_columns)

print("\n=== Первые 5 строк ===")
print(df.head().to_string())
print("\n=== Последние 5 строк ===")
print(df.tail().to_string())

# ---------------------------------------------------------------------------
# 2. Типы данных и память
# ---------------------------------------------------------------------------

field_table = pd.DataFrame({
    "поле": df.columns,
    "программный тип": df.dtypes.astype(str).values,
    "пропусков, шт.": df.isna().sum().values,
    "пропусков, %": (df.isna().mean() * 100).round(2).values,
}).sort_values("пропусков, %", ascending=False)
save_table(field_table, "work_01_fields")

compact_mb = df.memory_usage(deep=True).sum() / 1024**2

string_columns = df.select_dtypes(include=["object", "string", "str"]).columns
memory_df = df.copy()
for column in string_columns:
    memory_df[column] = memory_df[column].astype(object)

memory_bytes = memory_df.memory_usage(deep=True).sum()
memory_mb = memory_bytes / 1024**2
print(f"\nОбъём памяти (строки в object): {memory_mb:.2f} Мбайт")
print(f"Компактное представление pandas: {compact_mb:.2f} Мбайт")

memory_by_column = (
    memory_df.memory_usage(deep=True)
      .sort_values(ascending=False)
      .rename("байт")
      .to_frame()
)
memory_by_column["Мбайт"] = memory_by_column["байт"] / 1024**2
memory_by_column = memory_by_column.drop(index="Index", errors="ignore")
print("\n=== Топ-5 столбцов по памяти ===")
print(memory_by_column.head(5).round(3).to_string())
add_markdown("Столбцы, занимающие больше всего памяти", md_table(
    memory_by_column.head(5).round(3)
))

float_columns = df.select_dtypes(include="float64").columns.tolist()
print("\nСтолбцы float64:", len(float_columns))
print(float_columns)

# ---------------------------------------------------------------------------
# 3. Пропуски
# ---------------------------------------------------------------------------

missing_table = pd.DataFrame({
    "пропусков, шт.": df.isna().sum(),
    "пропусков, %": (df.isna().mean() * 100).round(2),
}).sort_values("пропусков, %", ascending=False)

print("\n=== Таблица пропусков ===")
print(missing_table.to_string())
save_table(missing_table, "work_01_missing")
add_markdown("Поля набора: тип и пропуски", md_table(
    field_table.set_index("поле")
))

figure, axis = plt.subplots(figsize=(9, 6))
nonzero_missing = missing_table[missing_table["пропусков, %"] > 0].sort_values("пропусков, %")
axis.barh(nonzero_missing.index, nonzero_missing["пропусков, %"], color="steelblue")
axis.set_xlabel("Доля пропусков, %")
axis.set_title("Доля пропусков по полям набора")
axis.set_xlim(0, 100)
for position, value in enumerate(nonzero_missing["пропусков, %"]):
    axis.text(value + 1, position, f"{value:.1f}", va="center", fontsize=9)
figure.tight_layout()
save_figure("лаб1_01_пропуски_по_полям")

# ---------------------------------------------------------------------------
# 4. Уникальные значения
# ---------------------------------------------------------------------------

unique_table = pd.DataFrame({
    "уникальных значений": df.nunique(dropna=True),
    "пропусков": df.isna().sum(),
}).sort_values("уникальных значений")

print("\n=== Уникальные значения ===")
print(unique_table.to_string())
save_table(unique_table, "work_01_unique")
add_markdown("Число уникальных значений", md_table(unique_table))

airports = set(df["Origin"].dropna()) | set(df["Dest"].dropna())
airport_stats = pd.DataFrame({
    "показатель": [
        "Авиакомпаний",
        "Воздушных судов (TailNum)",
        "Аэропортов отправления",
        "Аэропортов назначения",
        "Всего различных аэропортов",
    ],
    "значение": [
        df["UniqueCarrier"].nunique(),
        df["TailNum"].nunique(),
        df["Origin"].nunique(),
        df["Dest"].nunique(),
        len(airports),
    ],
})
print("\n=== Число авиакомпаний, бортов и аэропортов ===")
print(airport_stats.to_string(index=False))
save_table(airport_stats, "work_01_airport_stats")

# ---------------------------------------------------------------------------
# 5. Признак маршрута
# ---------------------------------------------------------------------------

df["Route"] = df["Origin"].astype("string") + "-" + df["Dest"].astype("string")

origin_text = df["Origin"].astype("string")
dest_text = df["Dest"].astype("string")
df["AirportPair"] = np.where(
    origin_text <= dest_text,
    origin_text + "-" + dest_text,
    dest_text + "-" + origin_text,
)

route_stats = pd.DataFrame({
    "показатель": ["Направленных маршрутов", "Ненаправленных пар аэропортов"],
    "значение": [df["Route"].nunique(), df["AirportPair"].nunique()],
})
print("\n=== Маршруты ===")
print(route_stats.to_string(index=False))
save_table(route_stats, "work_01_route_stats")

# ---------------------------------------------------------------------------
# 6. Частотный анализ категориальных признаков
# ---------------------------------------------------------------------------

carrier_counts = df["UniqueCarrier"].value_counts(dropna=False).head(10)
carrier_share = (
    df["UniqueCarrier"]
    .value_counts(normalize=True, dropna=False)
    .mul(100)
    .round(2)
)
carrier_table = pd.DataFrame({
    "рейсов": carrier_counts,
    "доля, %": carrier_share,
})

print("\n=== Перевозчики ===")
print(carrier_table.to_string())
save_table(carrier_table, "work_01_carriers")
add_markdown("Рейсы по перевозчикам", md_table(carrier_table))

top_origins = df["Origin"].value_counts(dropna=False).head(5)
top_destinations = df["Dest"].value_counts(dropna=False).head(5)
top_routes = df["Route"].value_counts(dropna=False).head(5)

print("\n=== 10 крупнейших аэропортов отправления ===")
print(top_origins.to_string())
print("\n=== 20 крупнейших аэропортов назначения ===")
print(top_destinations.to_string())
print("\n=== 10 наиболее частых направленных маршрутов ===")
print(top_routes.to_string())

add_markdown("5 крупнейших аэропортов отправления", md_table(
    top_origins.rename("рейсов").to_frame()
))
add_markdown("5 наиболее частых направленных маршрутов", md_table(
    top_routes.rename("рейсов").to_frame()
))

# ---------------------------------------------------------------------------
# 7. Описательная статистика
# ---------------------------------------------------------------------------

numeric_summary = df.describe().T
numeric_summary = numeric_summary.drop(
    index=["Year", "FlightNum", "DepTime", "CRSDepTime", "ArrTime", "CRSArrTime"],
    errors="ignore",
)
numeric_summary = numeric_summary[
    ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
].round(2)
numeric_summary = numeric_summary.rename(columns={
    "count": "n",
    "mean": "среднее",
    "std": "станд. откл.",
    "min": "минимум",
    "max": "максимум",
})
print("\n=== Описательная статистика ===")
print(numeric_summary.to_string())
save_table(numeric_summary, "work_01_describe")
add_markdown("Описательная статистика числовых полей", md_table(numeric_summary))

# ---------------------------------------------------------------------------
# 8. Статусы рейсов
# ---------------------------------------------------------------------------

status_table = pd.crosstab(
    df["Cancelled"],
    df["Diverted"],
    margins=True,
    margins_name="Всего",
)
print("\n=== Статусы рейсов ===")
print(status_table.to_string())
save_table(status_table, "work_01_status")
status_display = status_table.rename(columns={0: "Diverted=0", 1: "Diverted=1"})
status_display.index.name = "Cancelled"
add_markdown("Статусы рейсов (Cancelled × Diverted)", md_table(status_display))

cancelled_share = df["Cancelled"].mean() * 100
diverted_share = df["Diverted"].mean() * 100
print(f"\nДоля отменённых рейсов: {cancelled_share:.2f}%")
print(f"Доля перенаправленных рейсов: {diverted_share:.2f}%")

# ---------------------------------------------------------------------------
# 9. Пропуски в зависимости от статуса
# ---------------------------------------------------------------------------

fields_for_missing_analysis = [
    "DepTime", "ArrTime", "ActualElapsedTime", "AirTime",
    "ArrDelay", "DepDelay", "TaxiIn", "TaxiOut", "CancellationCode",
]

missing_by_status = (
    df.groupby(["Cancelled", "Diverted"])[fields_for_missing_analysis]
      .agg(lambda column: column.isna().mean() * 100)
      .round(2)
)
missing_by_status.index = [
    f"Отменён={cancelled}, перенаправлен={diverted}"
    for cancelled, diverted in missing_by_status.index
]
print("\n=== Доля пропусков, % по статусу рейса ===")
print(missing_by_status.to_string())
save_table(missing_by_status, "work_01_missing_by_status")
add_markdown("Доля пропусков (%) в зависимости от статуса рейса", md_table(
    missing_by_status
))

# ---------------------------------------------------------------------------
# 10. Проверка возможного составного ключа
# ---------------------------------------------------------------------------

possible_key = [
    "Year", "Month", "DayofMonth", "UniqueCarrier",
    "FlightNum", "Origin", "Dest", "CRSDepTime",
]

duplicate_key_count = df.duplicated(subset=possible_key, keep=False).sum()
print("\nСтрок, повторяющихся по возможному составному ключу:", duplicate_key_count)

full_duplicates = df.duplicated(keep=False).sum()
print("Полных дубликатов строк:", full_duplicates)

key_check = pd.DataFrame({
    "проверка": [
        "Полные дубликаты строк",
        "Повторы по составному ключу (8 полей)",
        "Полные дубликаты исходных 29 полей",
    ],
    "строк": [full_duplicates, duplicate_key_count, int(df_raw.duplicated(keep=False).sum())],
})
save_table(key_check, "work_01_key_check")
add_markdown("Проверка дубликатов и составного ключа", md_table(
    key_check.set_index("проверка")
))

# ---------------------------------------------------------------------------
# 11. Паспорт набора данных
# ---------------------------------------------------------------------------

field_dictionary = {
    "Year": ("календарный", "год", "до рейса", "Год выполнения рейса"),
    "Month": ("календарный", "номер месяца 1–12", "до рейса", "Месяц выполнения"),
    "DayofMonth": ("календарный", "день 1–31", "до рейса", "День месяца"),
    "DayOfWeek": ("календарный", "1–7 (1 — понедельник)", "до рейса", "День недели"),
    "DepTime": ("фактический", "HHMM", "после отправления", "Фактическое время отправления, локальное"),
    "CRSDepTime": ("плановый", "HHMM", "до рейса", "Плановое время отправления по расписанию"),
    "ArrTime": ("фактический", "HHMM", "после прибытия", "Фактическое время прибытия, локальное"),
    "CRSArrTime": ("плановый", "HHMM", "до рейса", "Плановое время прибытия по расписанию"),
    "UniqueCarrier": ("идентификационный (категориальный)", "код IATA", "до рейса", "Код перевозчика"),
    "FlightNum": ("идентификационный", "номер", "до рейса", "Номер рейса, не количественная величина"),
    "TailNum": ("идентификационный", "бортовой номер", "до рейса", "Регистрационный номер ВС"),
    "ActualElapsedTime": ("фактический", "мин", "после прибытия", "Фактическая продолжительность рейса"),
    "CRSElapsedTime": ("плановый", "мин", "до рейса", "Плановая продолжительность"),
    "AirTime": ("фактический", "мин", "после прибытия", "Время в воздухе"),
    "ArrDelay": ("результативный", "мин", "после прибытия", "Задержка прибытия, может быть отрицательной"),
    "DepDelay": ("результативный", "мин", "после отправления", "Задержка отправления, может быть отрицательной"),
    "Origin": ("идентификационный (категориальный)", "код IATA", "до рейса", "Аэропорт отправления"),
    "Dest": ("идентификационный (категориальный)", "код IATA", "до рейса", "Аэропорт назначения"),
    "Distance": ("плановый", "мили", "до рейса", "Расстояние между аэропортами"),
    "TaxiIn": ("фактический", "мин", "после прибытия", "Руление после посадки"),
    "TaxiOut": ("фактический", "мин", "после отправления", "Руление перед взлётом"),
    "Cancelled": ("результативный", "0/1", "после отмены", "Признак отмены рейса"),
    "CancellationCode": ("результативный", "A/B/C", "после отмены", "Код причины отмены"),
    "Diverted": ("результативный", "0/1", "после прибытия", "Признак перенаправления"),
    "CarrierDelay": ("результативный", "мин", "после прибытия", "Задержка по вине перевозчика"),
    "WeatherDelay": ("результативный", "мин", "после прибытия", "Задержка из-за погоды"),
    "NASDelay": ("результативный", "мин", "после прибытия", "Задержка по системе УВД"),
    "SecurityDelay": ("результативный", "мин", "после прибытия", "Задержка по безопасности"),
    "LateAircraftDelay": ("результативный", "мин", "после прибытия", "Задержка из-за позднего прибытия ВС"),
}

passport_rows = []
for column in df_raw.columns:
    semantic_type, unit, available, comment = field_dictionary[column]
    passport_rows.append({
        "поле": column,
        "содержательный тип": semantic_type,
        "программный тип": str(df_raw[column].dtype),
        "единица": unit,
        "момент доступности": available,
        "пропуски, %": round(float(df_raw[column].isna().mean() * 100), 2),
        "комментарий": comment,
    })

passport = pd.DataFrame(passport_rows)
save_table(passport, "work_01_passport")
add_markdown("Словарь полей (паспорт набора)", md_table(
    passport.set_index("поле")
))

period_start = pd.Timestamp(
    year=int(df["Year"].iloc[0]), month=int(df["Month"].min()), day=1
)
period_end = pd.Timestamp(
    year=int(df["Year"].iloc[0]), month=12, day=31
)

general_info = pd.DataFrame({
    "характеристика": [
        "Название набора",
        "Предполагаемый источник",
        "Период наблюдений",
        "Число строк",
        "Число столбцов",
        "Объём памяти, Мбайт",
        "Формат файла",
        "Единица наблюдения",
        "Число перевозчиков",
        "Число воздушных судов",
        "Число аэропортов",
        "Доля отменённых рейсов, %",
        "Доля перенаправленных рейсов, %",
    ],
    "значение": [
        "flights_2008.csv (учебная выборка 2008 года)",
        "Открытые данные о выполнении авиарейсов (BTS/RITA, 2008)",
        f"{period_start:%d.%m.%Y} — {period_end:%d.%m.%Y}",
        f"{n_rows:,}".replace(",", " "),
        n_columns,
        round(memory_mb, 2),
        "CSV, разделитель — запятая, кодировка UTF-8",
        "Один запланированный авиарейс в конкретную дату",
        df["UniqueCarrier"].nunique(),
        df["TailNum"].nunique(),
        len(airports),
        round(cancelled_share, 2),
        round(diverted_share, 2),
    ],
})
save_table(general_info, "work_01_general")
add_markdown("Общая информация о наборе", md_table(
    general_info.set_index("характеристика")
))

# ---------------------------------------------------------------------------
# 12. Индивидуальное задание — вариант 4 «Воздушные суда»
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("ВАРИАНТ 4. ВОЗДУШНЫЕ СУДНА")
print("=" * 70)

tail_total = df["TailNum"].nunique()
tail_missing_count = int(df["TailNum"].isna().sum())
tail_missing_share = df["TailNum"].isna().mean() * 100

print(f"Уникальных TailNum: {tail_total}")
print(f"Строк без TailNum: {tail_missing_count} ({tail_missing_share:.2f}%)")

flights_per_tail = df["TailNum"].value_counts(dropna=True)
tail_summary = pd.Series({
    "Число уникальных бортов": tail_total,
    "Строк без TailNum, шт.": tail_missing_count,
    "Доля строк без TailNum, %": round(tail_missing_share, 2),
    "Среднее число рейсов на борт": round(flights_per_tail.mean(), 2),
    "Медиана числа рейсов на борт": round(flights_per_tail.median(), 2),
    "Максимум рейсов на один борт": int(flights_per_tail.max()),
    "Бортов с одним рейсом": int((flights_per_tail == 1).sum()),
})
print("\n=== Сводка по воздушным судам ===")
print(tail_summary.to_string())
save_table(tail_summary.to_frame("значение"), "work_01_v4_summary")

top_tails = flights_per_tail.head(10).rename("рейсов").to_frame()
top_tails["доля от всех рейсов, %"] = (
    top_tails["рейсов"] / len(df) * 100
).round(3)

top_tail_carriers = (
    df[df["TailNum"].isin(top_tails.index)]
    .groupby("TailNum")["UniqueCarrier"]
    .agg(lambda values: ", ".join(sorted(values.unique())))
)
top_tails["перевозчик"] = top_tail_carriers

print("\n=== Борта с наибольшим числом записей ===")
print(top_tails.to_string())
save_table(top_tails, "work_01_v4_top_tails")
add_markdown("Борта с наибольшим числом записей (вариант 4)", md_table(top_tails))

top_tails_models = (
    df[df["TailNum"].isin(top_tails.index[:10])]
    .groupby("TailNum")
    .agg(
        рейсов=("TailNum", "size"),
        перевозчик=("UniqueCarrier", lambda values: ", ".join(sorted(values.unique()))),
        среднее_расстояние=("Distance", "mean"),
        средняя_задержка=("ArrDelay", "mean"),
    )
    .round(1)
)

figure, axis = plt.subplots(figsize=(10, 6))
orders = top_tails["рейсов"].sort_values()
axis.barh(orders.index, orders.values, color="teal")
axis.set_xlabel("Число записей (рейсов), шт.")
axis.set_ylabel("Бортовой номер")
axis.set_title("10 воздушных судов с наибольшим числом записей")
for position, value in enumerate(orders.values):
    axis.text(value + 2, position, str(value), va="center", fontsize=9)
figure.tight_layout()
save_figure("лаб1_02_топ-10_бортов")

tail_missing_by_status = (
    df.groupby(["Cancelled", "Diverted"])["TailNum"]
      .agg(
          рейсов="size",
          без_TailNum=lambda values: values.isna().sum(),
          доля_пропусков=lambda values: values.isna().mean() * 100,
      )
      .round(2)
)
tail_missing_by_status.index = [
    f"Отменён={cancelled}, перенаправлен={diverted}"
    for cancelled, diverted in tail_missing_by_status.index
]
print("\n=== Пропуски TailNum по статусу ===")
print(tail_missing_by_status.to_string())
save_table(tail_missing_by_status, "work_01_v4_tail_missing_by_status")
add_markdown("Пропуски `TailNum` по статусу рейса (вариант 4)", md_table(
    tail_missing_by_status
))

completed = df[(df["Cancelled"] == 0) & (df["Diverted"] == 0)]
cancelled = df[df["Cancelled"] == 1]
diverted = df[df["Diverted"] == 1]

status_comparison = pd.DataFrame({
    "группа": ["Выполненные", "Отменённые", "Перенаправленные"],
    "рейсов": [len(completed), len(cancelled), len(diverted)],
    "без TailNum, шт.": [
        int(completed["TailNum"].isna().sum()),
        int(cancelled["TailNum"].isna().sum()),
        int(diverted["TailNum"].isna().sum()),
    ],
    "доля без TailNum, %": [
        round(completed["TailNum"].isna().mean() * 100, 2),
        round(cancelled["TailNum"].isna().mean() * 100, 2),
        round(diverted["TailNum"].isna().mean() * 100, 2),
    ],
})
print("\n=== Сравнение статусов по TailNum ===")
print(status_comparison.to_string(index=False))
save_table(status_comparison, "work_01_v4_status_comparison")
add_markdown("Сравнение пропусков `TailNum` по группам рейсов (вариант 4)", md_table(
    status_comparison.set_index("группа")
))

figure, axis = plt.subplots(figsize=(8, 5))
bars = axis.bar(
    status_comparison["группа"],
    status_comparison["доля без TailNum, %"],
    color=["#4a7ebb", "#c0504d", "#9bbb59"],
)
axis.set_ylabel("Доля строк без TailNum, %")
axis.set_title("Пропуски бортового номера в зависимости от статуса рейса")
axis.set_ylim(0, 100)
for bar, value in zip(bars, status_comparison["доля без TailNum, %"]):
    axis.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}%", ha="center")
figure.tight_layout()
save_figure("лаб1_03_пропуски_бортов_по_статусу")

tail_missing_by_carrier = (
    df.groupby("UniqueCarrier")["TailNum"]
      .agg(рейсов="size", пропусков=lambda values: values.isna().sum())
      .assign(**{"доля пропусков, %": lambda frame: (
          frame["пропусков"] / frame["рейсов"] * 100
      ).round(2)})
      .sort_values("доля пропусков, %", ascending=False)
)
print("\n=== Пропуски TailNum по перевозчикам ===")
print(tail_missing_by_carrier.to_string())
save_table(tail_missing_by_carrier, "work_01_v4_tail_missing_by_carrier")


TABLES_PATH.write_text("\n".join(md_sections), encoding="utf-8")
print(f"\n[таблицы Markdown] {TABLES_PATH.name}")
print("\nРабота № 1 завершена.")
