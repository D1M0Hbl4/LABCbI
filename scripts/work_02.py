"""Компьютерная работа № 2.

Преобразование календарных данных и времени.
Индивидуальное задание — вариант 4 «Циклическое кодирование».
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DATA_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    md_table,
    plt,
    save_figure,
    save_table,
)

DATA_PATH = DATA_DIR / "flights_2008.csv"
TABLES_PATH = REPORTS_DIR / "work_02_tables.md"

df = pd.read_csv(DATA_PATH, low_memory=False)

md_sections: list[str] = []


def add_markdown(title: str, body: str) -> None:
    md_sections.append(f"## {title}\n\n{body}\n")


# ---------------------------------------------------------------------------
# Шаг 2. Формирование календарной даты
# ---------------------------------------------------------------------------

df["FlightDate"] = pd.to_datetime(
    {
        "year": pd.to_numeric(df["Year"], errors="coerce"),
        "month": pd.to_numeric(df["Month"], errors="coerce"),
        "day": pd.to_numeric(df["DayofMonth"], errors="coerce"),
    },
    errors="coerce",
)

invalid_date_count = int(df["FlightDate"].isna().sum())
print("Число некорректных дат:", invalid_date_count)

date_range = pd.DataFrame({
    "показатель": [
        "Первая дата",
        "Последняя дата",
        "Число уникальных дат",
        "Календарных дней в периоде",
        "Дней без единого рейса",
        "Некорректных дат",
    ],
    "значение": [
        f"{df['FlightDate'].min():%d.%m.%Y}",
        f"{df['FlightDate'].max():%d.%m.%Y}",
        df["FlightDate"].nunique(),
        (df["FlightDate"].max() - df["FlightDate"].min()).days + 1,
        (df["FlightDate"].max() - df["FlightDate"].min()).days + 1
        - df["FlightDate"].nunique(),
        invalid_date_count,
    ],
})
print("\n=== Календарный охват ===")
print(date_range.to_string(index=False))
save_table(date_range, "work_02_date_range")
add_markdown("Календарный охват набора", md_table(date_range.set_index("показатель")))

# ---------------------------------------------------------------------------
# Шаг 3. Проверка дня недели
# ---------------------------------------------------------------------------

df["CalculatedDayOfWeek"] = df["FlightDate"].dt.dayofweek + 1
df["DayOfWeekMismatch"] = df["CalculatedDayOfWeek"] != df["DayOfWeek"]

mismatch_count = int(df["DayOfWeekMismatch"].sum())
print("\nЧисло несоответствий дня недели:", mismatch_count)

day_of_week_table = (
    df.groupby("DayOfWeek")
      .agg(
          рейсов=("DayOfWeek", "size"),
          расчётный_день=("CalculatedDayOfWeek", lambda values: sorted(values.unique())),
      )
      .reset_index()
)
day_of_week_table["расчётный_день"] = day_of_week_table["расчётный_день"].apply(
    lambda values: ", ".join(str(value) for value in values)
)
print(day_of_week_table.to_string(index=False))
save_table(day_of_week_table, "work_02_day_of_week")

# ---------------------------------------------------------------------------
# Шаг 4. Функция проверки HHMM
# ---------------------------------------------------------------------------


def validate_hhmm(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")

    is_integer = values.isna() | np.isclose(values, np.round(values))

    integer_values = values.round()
    hours = integer_values // 100
    minutes = integer_values % 100

    standard_time = hours.between(0, 23) & minutes.between(0, 59)
    midnight_2400 = (hours == 24) & (minutes == 0)

    return values.isna() | (is_integer & (standard_time | midnight_2400))


time_columns = ["CRSDepTime", "CRSArrTime", "DepTime", "ArrTime"]

time_validation_results = []
for column in time_columns:
    valid_mask = validate_hhmm(df[column])
    time_validation_results.append({
        "поле": column,
        "пропусков": int(df[column].isna().sum()),
        "недопустимых": int((~valid_mask).sum()),
        "значений 2400": int((df[column] == 2400).sum()),
    })

time_validation_table = pd.DataFrame(time_validation_results)
print("\n=== Проверка полей времени ===")
print(time_validation_table.to_string(index=False))
save_table(time_validation_table, "work_02_time_validation")
add_markdown("Проверка полей времени формата HHMM", md_table(
    time_validation_table.set_index("поле")
))

for column in time_columns:
    valid_mask = validate_hhmm(df[column])
    invalid_values = (
        df.loc[~valid_mask, column]
          .value_counts(dropna=False)
          .head(20)
    )
    print(f"\nНедопустимые значения в {column}: {int((~valid_mask).sum())}")
    if len(invalid_values):
        print(invalid_values.to_string())

# ---------------------------------------------------------------------------
# Шаг 5. Преобразование HHMM в минуты от начала суток
# ---------------------------------------------------------------------------


def hhmm_to_minutes(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    integer_values = values.round()

    hours = integer_values // 100
    minutes = integer_values % 100

    valid_standard = hours.between(0, 23) & minutes.between(0, 59)
    valid_2400 = (hours == 24) & (minutes == 0)

    result = pd.Series(np.nan, index=series.index, dtype="float64")
    result.loc[valid_standard] = (
        hours.loc[valid_standard] * 60 + minutes.loc[valid_standard]
    )
    result.loc[valid_2400] = 0
    return result


def hhmm_day_shift(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return (values == 2400).astype("int8")


for column in time_columns:
    df[column + "_Minutes"] = hhmm_to_minutes(df[column])
    df[column + "_DayShift"] = hhmm_day_shift(df[column])

print("\n=== Пример преобразования HHMM ===")
print(
    df[["CRSDepTime", "CRSDepTime_Minutes", "CRSDepTime_DayShift",
        "CRSArrTime", "CRSArrTime_Minutes", "CRSArrTime_DayShift"]]
    .head(10)
    .to_string()
)

# ---------------------------------------------------------------------------
# Шаг 6. Плановые и расчётные временные метки
# ---------------------------------------------------------------------------

df["ScheduledDepartureDateTime"] = (
    df["FlightDate"]
    + pd.to_timedelta(df["CRSDepTime_DayShift"], unit="D")
    + pd.to_timedelta(df["CRSDepTime_Minutes"], unit="m")
)

df["ScheduledArrivalDateTimeCalculated"] = (
    df["ScheduledDepartureDateTime"]
    + pd.to_timedelta(df["CRSElapsedTime"], unit="m")
)

planned_arrival_offset = (
    df["CRSArrTime_Minutes"]
    + df["CRSArrTime_DayShift"].astype("int64") * 1440
    - df["CRSDepTime_Minutes"]
    - df["CRSDepTime_DayShift"].astype("int64") * 1440
    - df["CRSElapsedTime"]
) % 1440
valid_arrival_offset = planned_arrival_offset.notna()


def offset_label(value):
    if pd.isna(value):
        return None
    if value % 60 != 0:
        return "не целое число часов"
    hours = int(value if value <= 720 else value - 1440) // 60
    if hours == 0:
        return "0 ч"
    return f"{hours:+d} ч".replace("-", "\u2212")


arrival_offset_table = (
    planned_arrival_offset[valid_arrival_offset]
    .map(offset_label)
    .value_counts()
    .rename_axis("сдвиг")
    .reset_index(name="рейсов")
)
save_table(arrival_offset_table, "work_02_arrival_offset")
add_markdown("Сдвиг расчётной метки прибытия относительно CRSArrTime", md_table(
    arrival_offset_table.set_index("сдвиг")
))

arrival_exceptions = df.loc[
    valid_arrival_offset & (planned_arrival_offset % 60 != 0),
    ["UniqueCarrier", "FlightNum", "Origin", "Dest", "FlightDate",
     "CRSDepTime", "CRSArrTime", "CRSElapsedTime"],
].copy()
arrival_exceptions["FlightDate"] = pd.to_datetime(
    arrival_exceptions["FlightDate"]
).dt.strftime("%d.%m.%Y")
for column in ["CRSDepTime", "CRSArrTime"]:
    arrival_exceptions[column] = arrival_exceptions[column].map(
        lambda value: f"{int(value):04d}" if pd.notna(value) else "—"
    )
arrival_exceptions = arrival_exceptions.rename(columns={
    "UniqueCarrier": "Перевозчик",
    "FlightNum": "Рейс",
    "Origin": "Откуда",
    "Dest": "Куда",
    "FlightDate": "Дата",
    "CRSDepTime": "План. вылет",
    "CRSArrTime": "План. прилёт",
    "CRSElapsedTime": "План. продолжительность",
})
save_table(arrival_exceptions, "work_02_arrival_exceptions")
add_markdown("Исключения при проверке расчётной метки прибытия", md_table(
    arrival_exceptions.set_index("Перевозчик")
))

df["ActualDepartureDateTimeCalculated"] = (
    df["ScheduledDepartureDateTime"]
    + pd.to_timedelta(df["DepDelay"], unit="m")
)

calculated_actual_dep_minutes = (
    df["ActualDepartureDateTimeCalculated"].dt.hour * 60
    + df["ActualDepartureDateTimeCalculated"].dt.minute
)

difference = (
    calculated_actual_dep_minutes - df["DepTime_Minutes"]
).abs()

df["DepTimeDifferenceModuloDay"] = np.minimum(difference, 1440 - difference)

print("\n=== Расхождение расчётного и фактического времени отправления, мин ===")
print(df["DepTimeDifferenceModuloDay"].describe().round(2).to_string())

night_crossing = df.loc[
    df["DepTimeDifferenceModuloDay"] > 60,
    ["FlightDate", "CRSDepTime", "DepTime", "DepDelay",
     "DepTimeDifferenceModuloDay"],
]
print("Строк с расхождением более 60 минут:", len(night_crossing))

# ---------------------------------------------------------------------------
# Шаг 7. Час, часть суток, выходной день
# ---------------------------------------------------------------------------

df["ScheduledDepartureHour"] = (
    df["CRSDepTime_Minutes"] // 60
).astype("Int64")


def get_day_period(hour):
    if pd.isna(hour):
        return pd.NA
    if 0 <= hour < 6:
        return "Ночь"
    if 6 <= hour < 12:
        return "Утро"
    if 12 <= hour < 18:
        return "День"
    return "Вечер"


df["ScheduledDeparturePeriod"] = (
    df["ScheduledDepartureHour"].apply(get_day_period).astype("category")
)

period_table = (
    df["ScheduledDeparturePeriod"]
      .value_counts(dropna=False)
      .rename("рейсов")
      .to_frame()
)
period_table["доля, %"] = (
    period_table["рейсов"] / len(df) * 100
).round(2)

print("\n=== Части суток ===")
print(period_table.to_string())
save_table(period_table, "work_02_periods")
add_markdown("Распределение плановых отправлений по частям суток", md_table(
    period_table
))

df["IsWeekend"] = df["DayOfWeek"].isin([6, 7])

weekend_table = pd.DataFrame({
    "группа": ["Будние дни", "Выходные дни"],
    "рейсов": [int((~df["IsWeekend"]).sum()), int(df["IsWeekend"].sum())],
})
weekend_table["доля, %"] = (
    weekend_table["рейсов"] / len(df) * 100
).round(2)
print("\n=== Будние и выходные дни ===")
print(weekend_table.to_string(index=False))
save_table(weekend_table, "work_02_weekend")
add_markdown("Рейсы в будние и выходные дни", md_table(
    weekend_table.set_index("группа")
))

print("\n=== Проверка признака выходного дня ===")
print(pd.crosstab(df["DayOfWeek"], df["IsWeekend"]).to_string())

# ---------------------------------------------------------------------------
# Шаг 8. Циклические признаки
# ---------------------------------------------------------------------------

departure_hour_fractional = df["CRSDepTime_Minutes"] / 60

df["DepartureHourSin"] = np.sin(2 * np.pi * departure_hour_fractional / 24)
df["DepartureHourCos"] = np.cos(2 * np.pi * departure_hour_fractional / 24)
df["DayOfWeekSin"] = np.sin(2 * np.pi * (df["DayOfWeek"] - 1) / 7)
df["DayOfWeekCos"] = np.cos(2 * np.pi * (df["DayOfWeek"] - 1) / 7)

cyclical_columns = [
    "DepartureHourSin", "DepartureHourCos", "DayOfWeekSin", "DayOfWeekCos",
]

cyclical_summary = df[cyclical_columns].describe().T.round(4)
cyclical_summary = cyclical_summary.rename(columns={
    "count": "n",
    "mean": "среднее",
    "std": "станд. откл.",
    "min": "минимум",
    "max": "максимум",
})
print("\n=== Диапазоны циклических признаков ===")
print(cyclical_summary.to_string())
save_table(cyclical_summary, "work_02_cyclical_summary")
add_markdown("Описательные статистики циклических признаков", md_table(
    cyclical_summary
))

identity_check = pd.DataFrame({
    "проверка": [
        "Максимум |sin²+cos² − 1| для часа",
        "Максимум |sin²+cos² − 1| для дня недели",
    ],
    "значение": [
        float((df["DepartureHourSin"]**2 + df["DepartureHourCos"]**2 - 1).abs().max()),
        float((df["DayOfWeekSin"]**2 + df["DayOfWeekCos"]**2 - 1).abs().max()),
    ],
})
print("\n=== Контроль тождества sin²+cos²=1 ===")
print(identity_check.to_string(index=False))

# ---------------------------------------------------------------------------
# Шаг 9. Маршрут, сортировка, сохранение
# ---------------------------------------------------------------------------

df["Route"] = df["Origin"].astype("string") + "-" + df["Dest"].astype("string")

df = df.sort_values(
    ["ScheduledDepartureDateTime", "UniqueCarrier", "FlightNum"]
).reset_index(drop=True)

processed_path = PROCESSED_DIR / "flights_2008_time_processed.csv"
df.to_csv(processed_path, index=False)
df.to_parquet(PROCESSED_DIR / "flights_2008_time_processed.parquet", index=False)
print(f"\n[данные] {processed_path.name}: {df.shape[0]} строк, {df.shape[1]} столбцов")

created_features = pd.DataFrame({
    "признак": [
        "FlightDate",
        "CalculatedDayOfWeek",
        "DayOfWeekMismatch",
        "CRSDepTime_Minutes",
        "CRSDepTime_DayShift",
        "CRSArrTime_Minutes",
        "CRSArrTime_DayShift",
        "DepTime_Minutes",
        "DepTime_DayShift",
        "ArrTime_Minutes",
        "ArrTime_DayShift",
        "ScheduledDepartureDateTime",
        "ScheduledArrivalDateTimeCalculated",
        "ActualDepartureDateTimeCalculated",
        "DepTimeDifferenceModuloDay",
        "ScheduledDepartureHour",
        "ScheduledDeparturePeriod",
        "IsWeekend",
        "DepartureHourSin",
        "DepartureHourCos",
        "DayOfWeekSin",
        "DayOfWeekCos",
        "Route",
    ],
    "смысл": [
        "Календарная дата рейса",
        "День недели, вычисленный из даты (1 — понедельник)",
        "Признак несоответствия дня недели календарю",
        "Минуты от начала суток для планового отправления",
        "Сдвиг суток для значения 2400",
        "Минуты от начала суток для планового прибытия",
        "Сдвиг суток для значения 2400 в плановом прибытии",
        "Минуты от начала суток для фактического отправления",
        "Сдвиг суток для значения 2400 в фактическом отправлении",
        "Минуты от начала суток для фактического прибытия",
        "Сдвиг суток для значения 2400 в фактическом прибытии",
        "Плановая временная метка отправления (локальное время)",
        "Расчётная плановая метка прибытия на шкале аэропорта отправления",
        "Расчётная фактическая метка отправления",
        "Расхождение времени суток расчётной и фактической метки",
        "Плановый час отправления",
        "Часть суток планового отправления",
        "Признак выходного дня",
        "Синус часа отправления",
        "Косинус часа отправления",
        "Синус дня недели",
        "Косинус дня недели",
        "Направленный маршрут отправления-назначения",
    ],
})
save_table(created_features, "work_02_features")
add_markdown("Созданные производные признаки", md_table(
    created_features.set_index("признак")
))

# ---------------------------------------------------------------------------
# Вариант 4. Циклическое кодирование
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("ВАРИАНТ 4. ЦИКЛИЧЕСКОЕ КОДИРОВАНИЕ")
print("=" * 70)

hourly = (
    df.groupby("ScheduledDepartureHour", dropna=True)
      .size()
      .rename("рейсов")
      .to_frame()
)
hourly.index = hourly.index.astype(int)
hourly["доля, %"] = (hourly["рейсов"] / len(df) * 100).round(2)

hourly["sin"] = np.sin(2 * np.pi * hourly.index / 24).round(4)
hourly["cos"] = np.cos(2 * np.pi * hourly.index / 24).round(4)

print("\n=== Плановые отправления по часам с циклическими координатами ===")
print(hourly.to_string())
save_table(hourly, "work_02_v4_hourly")
add_markdown("Плановые отправления по часам и их циклические координаты (вариант 4)",
             md_table(hourly))

figure, axis = plt.subplots(figsize=(9, 9))

sample = df.sample(n=min(20000, len(df)), random_state=42)
scatter = axis.scatter(
    sample["DepartureHourCos"],
    sample["DepartureHourSin"],
    c=sample["CRSDepTime_Minutes"],
    cmap="twilight",
    s=7,
    alpha=0.35,
)

circle_theta = np.linspace(0, 2 * np.pi, 400)
axis.plot(np.cos(circle_theta), np.sin(circle_theta), color="gray", linewidth=0.8)

for hour in (0, 3, 6, 9, 12, 15, 18, 21):
    angle = 2 * np.pi * hour / 24
    x, y = np.cos(angle), np.sin(angle)
    axis.scatter([x], [y], color="black", s=28, zorder=5)
    label = f"{hour}:00"
    axis.annotate(
        label,
        (x, y),
        textcoords="offset points",
        xytext=(10 * np.sign(x) if abs(x) > 0.01 else 0, 10),
        ha="left" if x > 0 else "right",
        fontsize=10,
        fontweight="bold",
    )

axis.annotate(
    "0:00 и 23:00 —\nсоседние точки",
    xy=(1.0, 0.0),
    xytext=(0.35, -0.42),
    fontsize=10,
    color="darkred",
    ha="center",
    arrowprops={"arrowstyle": "->", "color": "darkred", "linewidth": 1.2},
)

axis.annotate(
    "23:00",
    xy=(np.cos(2 * np.pi * 23 / 24), np.sin(2 * np.pi * 23 / 24)),
    xytext=(-55, -6),
    textcoords="offset points",
    fontsize=9,
    color="darkred",
)

axis.set_aspect("equal")
axis.set_xlim(-1.15, 1.15)
axis.set_ylim(-1.15, 1.15)
axis.set_xlabel("DepartureHourCos = cos(2π·h/24)")
axis.set_ylabel("DepartureHourSin = sin(2π·h/24)")
axis.set_title("Плановые отправления в циклических координатах часа")
axis.grid(alpha=0.3)
figure.colorbar(scatter, ax=axis, label="Минуты от начала суток", shrink=0.8)
figure.tight_layout()
save_figure("лаб2_01_циклические_координаты")

figure, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].bar(hourly.index, hourly["рейсов"], color="steelblue", width=0.8)
axes[0].set_xticks(range(0, 24, 2))
axes[0].set_xlabel("Плановый час отправления")
axes[0].set_ylabel("Число рейсов")
axes[0].set_title("Линейное представление: часы 0–23")
axes[0].grid(axis="y", alpha=0.3)
axes[0].axvspan(0, 1, color="red", alpha=0.12)
axes[0].axvspan(23, 24, color="red", alpha=0.12)

polar = figure.add_axes([0.62, 0.12, 0.28, 0.76], projection="polar")
theta = hourly.index.to_numpy() / 24 * 2 * np.pi
polar.bar(theta, hourly["рейсов"].to_numpy(), width=2 * np.pi / 24, color="darkorange")
polar.set_theta_zero_location("N")
polar.set_theta_direction(-1)
polar.set_xticks(np.deg2rad(np.arange(0, 24, 3) / 24 * 360))
polar.set_xticklabels([f"{hour}" for hour in range(0, 24, 3)], fontsize=9)
polar.set_title("Циклическое представление: час — угол", pad=18)
axes[1].axis("off")

figure.tight_layout()
save_figure("лаб2_02_линейное_и_циклическое")

distance_table = pd.DataFrame({
    "пара часов": ["23:00 и 00:00", "22:00 и 01:00", "00:00 и 12:00", "12:00 и 13:00"],
})
hours_pairs = [(23, 0), (22, 1), (0, 12), (12, 13)]
distance_table["разность часов"] = [abs(a - b) for a, b in hours_pairs]
distance_table["циклическое расстояние, ч"] = [
    min(abs(a - b), 24 - abs(a - b)) for a, b in hours_pairs
]
distance_table["евклидово расстояние на окружности"] = [
    round(
        float(
            np.hypot(
                np.cos(2 * np.pi * a / 24) - np.cos(2 * np.pi * b / 24),
                np.sin(2 * np.pi * a / 24) - np.sin(2 * np.pi * b / 24),
            )
        ),
        4,
    )
    for a, b in hours_pairs
]
print("\n=== Сравнение линейного и циклического расстояния ===")
print(distance_table.to_string(index=False))
save_table(distance_table, "work_02_v4_distances")
add_markdown("Линейное и циклическое расстояние между часами (вариант 4)", md_table(
    distance_table.set_index("пара часов")
))

weekend_hours = (
    df.groupby(["IsWeekend", "ScheduledDepartureHour"], dropna=True)
      .size()
      .unstack(0)
      .rename(columns={False: "будни", True: "выходные"})
)
weekend_hours.index = weekend_hours.index.astype(int)
share_weekend = (
    weekend_hours["выходные"]
    / (weekend_hours["будни"] + weekend_hours["выходные"])
    * 100
).round(2)

print("\n=== Отправления по часам: будни и выходные ===")
print(weekend_hours.assign(**{"доля выходных, %": share_weekend}).to_string())

peak_hours = hourly["рейсов"].sort_values(ascending=False).head(3)
quiet_hours = hourly["рейсов"].sort_values().head(3)
print("\nЧасы максимальной интенсивности:", peak_hours.to_dict())
print("Часы минимальной интенсивности:", quiet_hours.to_dict())

TABLES_PATH.write_text("\n".join(md_sections), encoding="utf-8")
print(f"\n[таблицы Markdown] {TABLES_PATH.name}")
print("\nРабота № 2 завершена.")
