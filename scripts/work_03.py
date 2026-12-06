"""Компьютерная работа № 3.

Контроль качества и логической согласованности данных.
Индивидуальное задание — вариант 4 «Дубликаты».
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

TABLES_PATH = REPORTS_DIR / "work_03_tables.md"

df = pd.read_parquet(PROCESSED_DIR / "flights_2008_time_processed.parquet")
df["FlightDate"] = pd.to_datetime(df["FlightDate"], errors="coerce")

md_sections: list[str] = []


def add_markdown(title: str, body: str) -> None:
    md_sections.append(f"## {title}\n\n{body}\n")


# ---------------------------------------------------------------------------
# Сбор результатов проверок
# ---------------------------------------------------------------------------

quality_results = []


def register_check(check_name, mask, severity, description):
    mask_array = np.asarray(mask, dtype=bool)
    quality_results.append({
        "check": check_name,
        "severity": severity,
        "violations": int(mask_array.sum()),
        "share_percent": float(mask_array.mean() * 100),
        "description": description,
    })


# --- Шаг 3. Календарные диапазоны ---
invalid_month = ~df["Month"].between(1, 12)
invalid_day_of_week = ~df["DayOfWeek"].between(1, 7)
invalid_day_of_month = ~df["DayofMonth"].between(1, 31)

register_check("invalid_month", invalid_month, "error", "Месяц вне диапазона 1–12")
register_check("invalid_day_of_week", invalid_day_of_week, "error",
               "День недели вне диапазона 1–7")
register_check("invalid_day_of_month", invalid_day_of_month, "error",
               "День месяца вне диапазона 1–31")

# --- Шаг 4. Бинарные поля ---
invalid_cancelled = ~df["Cancelled"].isin([0, 1])
invalid_diverted = ~df["Diverted"].isin([0, 1])
register_check("invalid_cancelled", invalid_cancelled, "error",
               "Cancelled должно принимать 0 или 1")
register_check("invalid_diverted", invalid_diverted, "error",
               "Diverted должно принимать 0 или 1")

# --- Шаг 5. Расстояние и продолжительность ---
invalid_distance = df["Distance"].notna() & (df["Distance"] <= 0)
invalid_scheduled_elapsed = (
    df["CRSElapsedTime"].notna() & (df["CRSElapsedTime"] <= 0)
)
invalid_actual_elapsed = (
    df["ActualElapsedTime"].notna() & (df["ActualElapsedTime"] <= 0)
)
invalid_air_time = df["AirTime"].notna() & (df["AirTime"] <= 0)
negative_taxi_in = df["TaxiIn"].notna() & (df["TaxiIn"] < 0)
negative_taxi_out = df["TaxiOut"].notna() & (df["TaxiOut"] < 0)

register_check("invalid_distance", invalid_distance, "error",
               "Расстояние должно быть положительным")
register_check("invalid_scheduled_elapsed", invalid_scheduled_elapsed, "error",
               "Плановая продолжительность неположительна")


def hhmm_to_minutes(series):
    numeric = pd.to_numeric(series, errors="coerce")
    hours = (numeric // 100).where(numeric != 2400, 24)
    minutes = (numeric % 100).where(numeric != 2400, 0)
    return hours * 60 + minutes


planned_offset = (
    hhmm_to_minutes(df["CRSArrTime"])
    - hhmm_to_minutes(df["CRSDepTime"])
    - df["CRSElapsedTime"]
) % 1440
planned_time_inconsistent = (
    df["CRSElapsedTime"].gt(0)
    & planned_offset.notna()
    & ((planned_offset % 60 != 0)
       | ((planned_offset > 6 * 60) & (planned_offset < 18 * 60)))
)
register_check(
    "planned_time_inconsistent",
    planned_time_inconsistent,
    "warning",
    "CRSArrTime не согласуется с CRSDepTime + CRSElapsedTime "
    "с учётом часового пояса",
)
register_check("invalid_actual_elapsed", invalid_actual_elapsed, "error",
               "Фактическая продолжительность неположительна")
register_check("invalid_air_time", invalid_air_time, "error",
               "Время в воздухе неположительно для выполненного рейса")
register_check("negative_taxi_in", negative_taxi_in, "error", "TaxiIn < 0")
register_check("negative_taxi_out", negative_taxi_out, "error", "TaxiOut < 0")

# --- Шаг 6. Аэропорты ---
same_origin_destination = (
    df["Origin"].notna() & df["Dest"].notna() & (df["Origin"] == df["Dest"])
)
missing_origin = df["Origin"].isna()
missing_destination = df["Dest"].isna()

register_check("same_origin_destination", same_origin_destination, "warning",
               "Аэропорт отправления совпадает с назначения")
register_check("missing_origin", missing_origin, "error", "Отсутствует Origin")
register_check("missing_destination", missing_destination, "error",
               "Отсутствует Dest")

# --- Шаг 7. Баланс продолжительности ---
df["ElapsedBalance"] = (
    df["ActualElapsedTime"] - (df["TaxiOut"] + df["AirTime"] + df["TaxiIn"])
)

completed_mask = (df["Cancelled"] == 0) & (df["Diverted"] == 0)

elapsed_balance_violation = (
    completed_mask
    & df["ElapsedBalance"].notna()
    & (df["ElapsedBalance"].abs() > 2)
)
register_check("elapsed_balance_violation", elapsed_balance_violation, "warning",
               "Фактическая продолжительность не согласуется с AirTime/рулением")

print("=== Распределение балансового остатка продолжительности ===")
print(df.loc[completed_mask, "ElapsedBalance"]
      .describe(percentiles=[0.01, 0.05, 0.95, 0.99]).round(2).to_string())
print("\nДоля точного равенства (|остаток| <= 0.05):",
      round((df.loc[completed_mask, "ElapsedBalance"].abs() <= 0.05).mean() * 100, 2))

figure, axis = plt.subplots(figsize=(11, 5))
axis.hist(df.loc[completed_mask, "ElapsedBalance"].dropna(), bins=41,
          color="steelblue", edgecolor="white")
axis.set_title("Распределение балансового остатка продолжительности")
axis.set_xlabel("Остаток, мин")
axis.set_ylabel("Число рейсов")
save_figure("лаб3_01_баланс_продолжительности")

# --- Шаг 8. Баланс задержек ---
df["DelayBalance"] = (
    df["ArrDelay"] - (df["DepDelay"] + df["ActualElapsedTime"] - df["CRSElapsedTime"])
)

delay_balance_violation = (
    completed_mask
    & df["DelayBalance"].notna()
    & (df["DelayBalance"].abs() > 2)
)
register_check("delay_balance_violation", delay_balance_violation, "warning",
               "ArrDelay не согласуется с DepDelay и продолжительностью")

print("\n=== Распределение баланса задержек ===")
print(df.loc[completed_mask, "DelayBalance"]
      .describe(percentiles=[0.01, 0.05, 0.95, 0.99]).round(2).to_string())

# --- Шаг 9. Изменение задержки ---
df["DelayChangeDuringFlight"] = df["ArrDelay"] - df["DepDelay"]

# --- Шаг 10. Отменённые рейсы ---
cancelled_mask = df["Cancelled"] == 1
cancelled_with_arrival_time = cancelled_mask & df["ArrTime"].notna()
cancelled_with_air_time = cancelled_mask & df["AirTime"].notna()
cancelled_without_code = cancelled_mask & df["CancellationCode"].isna()
noncancelled_with_code = (df["Cancelled"] == 0) & df["CancellationCode"].notna()

register_check("cancelled_with_arrival_time", cancelled_with_arrival_time, "warning",
               "У отменённого рейса есть фактическое время прибытия")
register_check("cancelled_with_air_time", cancelled_with_air_time, "warning",
               "У отменённого рейса есть время в воздухе")
register_check("cancelled_without_code", cancelled_without_code, "warning",
               "У отменённого рейса нет кода причины")
register_check("noncancelled_with_code", noncancelled_with_code, "warning",
               "Код причины указан у неотменённого рейса")

# --- Шаг 11. Перенаправленные рейсы ---
diverted_mask = df["Diverted"] == 1
diverted_with_normal_arrival_delay = diverted_mask & df["ArrDelay"].notna()
cancelled_and_diverted = (df["Cancelled"] == 1) & (df["Diverted"] == 1)

register_check("diverted_with_arrival_delay", diverted_with_normal_arrival_delay,
               "information", "У перенаправленного рейса заполнена ArrDelay")
register_check("cancelled_and_diverted", cancelled_and_diverted, "warning",
               "Рейс одновременно отменён и перенаправлен")

# --- Шаг 12. Причины задержки ---
delay_reason_columns = [
    "CarrierDelay", "WeatherDelay", "NASDelay",
    "SecurityDelay", "LateAircraftDelay",
]

negative_delay_reason = (df[delay_reason_columns] < 0).any(axis=1)
register_check("negative_delay_reason", negative_delay_reason, "error",
               "Компонента причины задержки отрицательна")

df["DelayReasonSum"] = df[delay_reason_columns].sum(axis=1, min_count=1)
df["DelayReasonBalance"] = df["ArrDelay"] - df["DelayReasonSum"]

reason_available = df[delay_reason_columns].notna().any(axis=1)
print("\n=== ArrDelay, сумма причин и их разность (где причины заполнены) ===")
print(df.loc[reason_available,
             ["ArrDelay", "DelayReasonSum", "DelayReasonBalance"]]
      .describe().round(2).to_string())
print("Строк с заполненными причинами:", int(reason_available.sum()))

# --- Шаг 13. Полные дубликаты ---
full_duplicate_mask = df.duplicated(keep=False)
register_check("full_duplicates", full_duplicate_mask, "warning",
               "Полностью повторяющиеся строки")
print("\nЧисло строк, входящих в полные дубликаты:", int(full_duplicate_mask.sum()))

# --- Шаг 14. Частичные дубликаты по составному ключу ---
key_columns = [
    "Year", "Month", "DayofMonth", "UniqueCarrier",
    "FlightNum", "Origin", "Dest", "CRSDepTime",
]
key_duplicate_mask = df.duplicated(subset=key_columns, keep=False)
register_check("possible_key_duplicates", key_duplicate_mask, "warning",
               "Повтор по предполагаемому составному ключу")
print("Строк, повторяющихся по составному ключу:", int(key_duplicate_mask.sum()))

# --- Шаг 15. Экстремальные значения ---
extreme_departure_delay = df["DepDelay"].notna() & (df["DepDelay"].abs() > 24 * 60)
extreme_arrival_delay = df["ArrDelay"].notna() & (df["ArrDelay"].abs() > 24 * 60)
extreme_taxi_out = df["TaxiOut"].notna() & (df["TaxiOut"] > 180)

register_check("extreme_departure_delay", extreme_departure_delay, "warning",
               "Модуль задержки отправления более 24 ч")
register_check("extreme_arrival_delay", extreme_arrival_delay, "warning",
               "Модуль задержки прибытия более 24 ч")
register_check("extreme_taxi_out", extreme_taxi_out, "warning", "TaxiOut более 180 мин")

# ---------------------------------------------------------------------------
# Шаг 16. Итоговая таблица качества
# ---------------------------------------------------------------------------

quality_table = pd.DataFrame(quality_results).sort_values(
    ["severity", "violations"], ascending=[True, False]
)
print("\n=== Итоговая таблица качества ===")
print(quality_table.to_string(index=False))
save_table(quality_table, "work_03_quality_checks")

severity_labels = {
    "error": "ошибка",
    "warning": "предупреждение",
    "information": "информация",
}

severity_table = (
    quality_table.groupby("severity")["violations"]
        .agg(проверок="size", строк_нарушений="sum")
        .reindex(["error", "warning", "information"])
        .reset_index()
)
severity_table["severity"] = severity_table["severity"].map(severity_labels)
severity_table.columns = ["уровень серьёзности", "проверок", "нарушений (строк)"]
add_markdown("Число проверок и нарушений по уровню серьёзности", md_table(
    severity_table.set_index("уровень серьёзности")
))

quality_display = quality_table.rename(columns={
    "check": "проверка",
    "severity": "уровень",
    "violations": "нарушений",
    "share_percent": "доля, %",
    "description": "описание",
})
quality_display["уровень"] = quality_display["уровень"].map(severity_labels)
add_markdown("Итоговая таблица проверок качества", md_table(
    quality_display.set_index("проверка")
))

# ---------------------------------------------------------------------------
# Шаг 17. Флаги качества строки
# ---------------------------------------------------------------------------

df["HasCriticalError"] = (
    invalid_month
    | invalid_day_of_week
    | invalid_day_of_month
    | invalid_cancelled
    | invalid_diverted
    | invalid_distance
    | invalid_scheduled_elapsed
    | negative_taxi_in
    | negative_taxi_out
    | missing_origin
    | missing_destination
    | negative_delay_reason
)

df["HasQualityWarning"] = (
    same_origin_destination
    | planned_time_inconsistent
    | elapsed_balance_violation
    | delay_balance_violation
    | cancelled_with_arrival_time
    | cancelled_with_air_time
    | cancelled_without_code
    | noncancelled_with_code
    | cancelled_and_diverted
    | full_duplicate_mask
    | key_duplicate_mask
    | extreme_departure_delay
    | extreme_arrival_delay
    | extreme_taxi_out
)

flag_table = pd.DataFrame({
    "флаг": ["Критическая ошибка", "Предупреждение"],
    "строк": [int(df["HasCriticalError"].sum()),
              int(df["HasQualityWarning"].sum())],
    "доля, %": [round(df["HasCriticalError"].mean() * 100, 3),
                round(df["HasQualityWarning"].mean() * 100, 3)],
})
print("\n=== Флаги качества ===")
print(flag_table.to_string(index=False))
save_table(flag_table, "work_03_flags")
add_markdown("Флаги качества строк", md_table(flag_table.set_index("флаг")))

# ---------------------------------------------------------------------------
# Шаг 18. Аналитическая выборка
# ---------------------------------------------------------------------------

analysis_df = df.loc[
    (df["Cancelled"] == 0)
    & (df["Diverted"] == 0)
    & df["ArrDelay"].notna()
    & df["DepDelay"].notna()
    & ~df["HasCriticalError"]
].copy()

n_cancelled = int((df["Cancelled"] == 1).sum())
n_diverted = int((df["Diverted"] == 1).sum())
n_missing_delay = int(
    ((df["Cancelled"] == 0) & (df["Diverted"] == 0)
     & (df["ArrDelay"].isna() | df["DepDelay"].isna())).sum()
)
analysis_note = pd.DataFrame({
    "источник": ["Исходные строки",
                 "Отменённые рейсы, исключено",
                 "Перенаправленные, исключено",
                 "Нет записи о задержке, исключено",
                 "Строки с критической ошибкой, исключено",
                 "Строк в аналитической выборке"],
    "строк": [df.shape[0],
              n_cancelled,
              n_diverted,
              n_missing_delay,
              int(df["HasCriticalError"].sum()),
              analysis_df.shape[0]],
})
print("\n=== Формирование аналитической выборки ===")
print(analysis_note.to_string(index=False))
save_table(analysis_note, "work_03_analysis_sample_note")
add_markdown("Формирование аналитической выборки", md_table(
    analysis_note.set_index("источник")
))

print("Размер аналитической выборки:", analysis_df.shape)
assert (analysis_df["Cancelled"] == 0).all() and (analysis_df["Diverted"] == 0).all()

# ---------------------------------------------------------------------------
# Шаг 19. Сохранение
# ---------------------------------------------------------------------------

df.to_parquet(PROCESSED_DIR / "flights_2008_quality_checked.parquet", index=False)
analysis_df.to_parquet(
    PROCESSED_DIR / "flights_2008_analysis_sample.parquet", index=False
)
print("[данные] quality_checked.parquet и analysis_sample.parquet сохранены")

# ---------------------------------------------------------------------------
# Журнал обработки
# ---------------------------------------------------------------------------

decision_by_check = {
    "invalid_month": "исключить из выборки",
    "invalid_day_of_week": "исключить из выборки",
    "invalid_day_of_month": "исключить из выборки",
    "invalid_cancelled": "исключить из выборки",
    "invalid_diverted": "исключить из выборки",
    "invalid_distance": "исключить из выборки",
    "invalid_scheduled_elapsed": "исключить из выборки",
    "invalid_actual_elapsed": "исключить из выборки",
    "invalid_air_time": "исключить из выборки",
    "negative_taxi_in": "исключить из выборки",
    "negative_taxi_out": "исключить из выборки",
    "missing_origin": "исключить из выборки",
    "missing_destination": "исключить из выборки",
    "negative_delay_reason": "исключить из выборки",
    "same_origin_destination": "пометить, не удалять",
    "planned_time_inconsistent": "пометить, не удалять (возможное изменение расписания)",
    "elapsed_balance_violation": "пометить, не удалять",
    "delay_balance_violation": "пометить, не удалять",
    "cancelled_with_arrival_time": "пометить, не удалять",
    "cancelled_with_air_time": "пометить, не удалять",
    "cancelled_without_code": "пометить, не удалять",
    "noncancelled_with_code": "пометить, не удалять",
    "cancelled_and_diverted": "пометить, не удалять",
    "full_duplicates": "пометить, не удалять (в выборке отсутствуют)",
    "possible_key_duplicates": "пометить, не удалять (в выборке отсутствуют)",
    "extreme_departure_delay": "пометить, не удалять (возможное редкое событие)",
    "extreme_arrival_delay": "пометить, не удалять (возможное редкое событие)",
    "extreme_taxi_out": "пометить, не удалять (долгое руление)",
    "diverted_with_arrival_delay": "учитывать при интерпретации",
}

rationale_by_check = {
    "invalid_month": "дата неоднозначна",
    "invalid_day_of_week": "нарушена логика календаря",
    "invalid_day_of_month": "дата неоднозначна",
    "invalid_distance": "физически невозможно",
    "invalid_scheduled_elapsed": "плановая продолжительность не может быть нулевой",
    "invalid_actual_elapsed": "фактическая продолжительность не может быть нулевой",
    "invalid_air_time": "у выполненного рейса время в воздухе положительно",
    "negative_taxi_in": "зарегистрированное отсутствие не может быть отрицательным",
    "negative_taxi_out": "зарегистрированное отсутствие не может быть отрицательным",
    "missing_origin": "без аэропорта отправления рейс не определен",
    "missing_destination": "без аэропорта назначения рейс не определен",
    "negative_delay_reason": "компонента задержки не бывает отрицательной",
    "same_origin_destination": "возможны возвратные/специальные рейсы",
    "planned_time_inconsistent": "разница не кратна часу и не объясняется часовым поясом",
    "elapsed_balance_violation": "порог 2 мин учебный, возможны округления",
    "delay_balance_violation": "зависит от правил публикации задержек",
    "cancelled_with_arrival_time": "необычное сочетание требует проверки деталей",
    "cancelled_with_air_time": "необычное сочетание требует проверки деталей",
    "cancelled_without_code": "возможно правило публикации не требует код",
    "noncancelled_with_code": "возможна особенность регистрации",
    "cancelled_and_diverted": "статусы не должны сочетаться",
    "full_duplicates": "полных дубликатов в выборке нет",
    "possible_key_duplicates": "повторов по составному ключу в выборке нет",
    "extreme_departure_delay": "возможна реальная задержка более 24 ч",
    "extreme_arrival_delay": "возможна реальная задержка более 24 ч",
    "extreme_taxi_out": "долгое руление возможно в аэропортах с ограничениями",
    "diverted_with_arrival_delay": "у перенаправленного рейса задержка может быть заполнена",
}

stage_by_check = {
    "invalid_month": 3, "invalid_day_of_week": 3, "invalid_day_of_month": 3,
    "invalid_cancelled": 4, "invalid_diverted": 4,
    "invalid_distance": 5, "invalid_scheduled_elapsed": 5,
    "invalid_actual_elapsed": 5, "invalid_air_time": 5,
    "negative_taxi_in": 5, "negative_taxi_out": 5,
    "missing_origin": 6, "missing_destination": 6, "same_origin_destination": 6,
    "planned_time_inconsistent": 9,
    "elapsed_balance_violation": 7, "delay_balance_violation": 8,
    "cancelled_with_arrival_time": 10, "cancelled_with_air_time": 10,
    "cancelled_without_code": 10, "noncancelled_with_code": 10,
    "cancelled_and_diverted": 11, "diverted_with_arrival_delay": 11,
    "negative_delay_reason": 12,
    "full_duplicates": 13, "possible_key_duplicates": 14,
    "extreme_departure_delay": 15, "extreme_arrival_delay": 15,
    "extreme_taxi_out": 15,
}

journal_rows = []
for _, row in quality_table.iterrows():
    journal_rows.append({
        "этап": stage_by_check.get(row["check"], ""),
        "проверка": row["check"],
        "нарушений": int(row["violations"]),
        "решение": decision_by_check.get(row["check"], "—"),
        "обоснование": rationale_by_check.get(row["check"], "—"),
        "уровень": severity_labels.get(row["severity"], row["severity"]),
    })

journal = pd.DataFrame(journal_rows).sort_values("этап").reset_index(drop=True)
journal.insert(0, "№", journal.index + 1)
journal.insert(1, "дата", pd.Timestamp.today().strftime("%d.%m.%Y"))
save_table(journal, "work_03_journal")
add_markdown("Журнал обработки", md_table(journal.set_index("№")))

# ---------------------------------------------------------------------------
# Вариант 4. Дубликаты
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("ВАРИАНТ 4. ДУБЛИКАТЫ")
print("=" * 70)

variant_summary = pd.DataFrame({
    "вопрос": [
        "Полные дубликаты строк (все 29 полей)",
        "Повторы по составному ключу (8 полей)",
        "Повторы без CRSDepTime (7 полей)",
        "Повторы только по номеру рейса в день (5 полей)",
        "Повторы по борту+дата+плановое время",
        "То же, без учёта пустых TailNum",
    ],
    "строк": [
        int(df.duplicated(keep=False).sum()),
        int(df.duplicated(subset=key_columns, keep=False).sum()),
        int(df.duplicated(
            subset=[c for c in key_columns if c != "CRSDepTime"], keep=False
        ).sum()),
        int(df.duplicated(
            subset=["Year", "Month", "DayofMonth", "UniqueCarrier", "FlightNum"],
            keep=False,
        ).sum()),
        int(df.duplicated(
            subset=["TailNum", "Year", "Month", "DayofMonth", "CRSDepTime"],
            keep=False,
        ).sum()),
        int(
            df.loc[df["TailNum"].notna()].duplicated(
                subset=["TailNum", "Year", "Month", "DayofMonth", "CRSDepTime"],
                keep=False,
            ).sum()
        ),
    ],
})
print(variant_summary.to_string(index=False))
save_table(variant_summary, "work_03_v4_dup_summary")
add_markdown("Число повторов по разным определениям ключа (вариант 4)", md_table(
    variant_summary.set_index("вопрос")
))

weak_key = ["Year", "Month", "DayofMonth", "UniqueCarrier", "FlightNum"]
weak_duplicates = df.loc[df.duplicated(subset=weak_key, keep=False)].copy()
weak_duplicates = weak_duplicates.sort_values(weak_key)

print("\n=== Повторы по номеру рейса в один день: примеры ===")
example_columns = ["Year", "Month", "DayofMonth", "UniqueCarrier", "FlightNum",
                   "Origin", "Dest", "CRSDepTime", "DepTime", "Cancelled",
                   "Diverted"]
print(weak_duplicates[example_columns].head(20).to_string(index=False))

multi_segment_groups = (
    weak_duplicates.groupby(weak_key)["Origin"].nunique() > 1
).sum()
print("\nГрупп, где один номер рейса в день обслуживает разные направления:",
      multi_segment_groups)

different_status_groups = (
    weak_duplicates.groupby(weak_key)["Cancelled"].nunique() > 1
).sum()
print("Групп, где в рамках одного номера рейса в день встречаются разные статусы:",
      different_status_groups)

different_crsdep_groups = (
    weak_duplicates.groupby(weak_key)["CRSDepTime"].nunique() > 1
).sum()
print("Групп с разным плановым временем отправления:",
      different_crsdep_groups)

tail_key = ["TailNum", "Year", "Month", "DayofMonth", "CRSDepTime"]
tail_duplicates = df.loc[
    df["TailNum"].notna()
    & df.duplicated(subset=tail_key, keep=False)
].copy()
print("\n=== Борт в одно и то же плановое время (борт в двух рейсах) ===")
if len(tail_duplicates):
    print(tail_duplicates[
        ["TailNum", "Year", "Month", "DayofMonth", "CRSDepTime",
         "UniqueCarrier", "FlightNum", "Origin", "Dest"]
    ].to_string(index=False))
else:
    print("Нет таких случаев.")

rule_proposal = pd.DataFrame({
    "шаг": [
        "1. Определить «истинный» ключ рейса",
        "2. Найти полные дубликаты строк",
        "3. Найти повторы по составному ключу",
        "4. Сравнить различающиеся поля внутри группы",
        "5. Удалять только строки, совпадающие по всем полям",
        "6. В остальных случаях — пометить и разбирать вручную",
    ],
    "действие": [
        "Год + месяц + день + перевозчик + номер рейса + Origin + Dest + плановое время",
        "df.duplicated(keep=False) по всем 29 полям — удалять безопасно",
        "Повтор по ключу, но различие в остальных полях — НЕ удалять без проверки",
        "Если различаются руление/время — возможна вторая регистрация или правка",
        "Единственное обоснованное действие — удаление 100% совпадающих строк",
        "Разные направления при одном номере рейса — это продолжение полёта, коды не путать",
    ],
})
save_table(rule_proposal, "work_03_v4_rule")
add_markdown("Предлагаемое правило автоматического удаления дубликатов (вариант 4)",
             md_table(rule_proposal.set_index("шаг")))

dangerous_cases = pd.DataFrame([
    ("Один номер рейса в день выполняет несколько направлений",
     "Рейсы с одним номером, но разными аэропортами — это разные полёты; удаление по номеру уничтожит данные"),
    ("Повторы с разным плановым или фактическим временем",
     "Может быть результат переноса расписания или повторной регистрации; требуется проверка"),
    ("Повторы с разным статусом (выполнен/отменён)",
     "Удаление скрывает изменение статуса рейса"),
    ("Совпадение по всем полям, но с пропусками вместо нулей",
     "Пропуск не равен нулю; сравнение должно учитывать тип пропуска"),
    ("Совпадение борта и времени в разных аэропортах",
     "Указывает на ошибочные данные или на разные рейсы под одним кодом, а не на дубликат"),
], columns=["случай", "опасность"])
save_table(dangerous_cases, "work_03_v4_dangerous")
add_markdown("Случаи, когда автоматическое удаление опасно (вариант 4)", md_table(
    dangerous_cases.set_index("случай")
))

TABLES_PATH.write_text("\n".join(md_sections), encoding="utf-8")
print(f"\n[таблицы Markdown] {TABLES_PATH.name}")
print("\nРабота № 3 завершена.")