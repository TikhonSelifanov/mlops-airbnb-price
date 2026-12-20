"""Streamlit-дашборд: предсказания цены объявлений Airbnb.

Приложение не вызывает API и не обучает модель: оно читает CSV, который
готовит ``python -m airbnb_price.batch``. Это позволяет показать результаты на
тысячах объявлений, а не на одном запросе.

Запуск:
    streamlit run app.py

По умолчанию читается ``data/predictions.csv``; путь можно переопределить
переменной окружения ``PREDICTIONS_PATH`` или полем в боковой панели.
"""

from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import r2_score

from airbnb_price.batch import (
    BASE_SAMPLE,
    NEW_SAMPLE,
    PREDICTION_COLUMN,
    SAMPLE_COLUMN,
)
from airbnb_price.config import TARGET_COLUMN

PREDICTIONS_PATH_ENV = "PREDICTIONS_PATH"
DEFAULT_PREDICTIONS_PATH = Path("data") / "predictions.csv"
GENERATE_COMMAND = (
    "python -m airbnb_price.train\n"
    "python -m airbnb_price.batch --output-path data/predictions.csv"
)

SAMPLE_LABELS = {BASE_SAMPLE: "Базовая выборка", NEW_SAMPLE: "Новая выборка"}
# Цвета из проверенной категориальной палитры (синий / оранжевый):
# пара различима при дальтонизме, ΔE ≈ 27 по протанопии.
SAMPLE_COLORS = {BASE_SAMPLE: "#257de0", NEW_SAMPLE: "#f47230"}
TEXT_COLOR = "#666666"
GRID_COLOR = "#e7e7e7"
PRICE_COLUMN = PREDICTION_COLUMN
PRICE_LABEL = "Предсказанная цена, £"
Q_LOW, Q_HIGH = 0.01, 0.99
BIN_STEP = 25


@st.cache_data(show_spinner=False)
def load_predictions(path: str) -> pd.DataFrame:
    """Читает CSV с предсказаниями и приводит типы."""
    frame = pd.read_csv(path)
    if PRICE_COLUMN in frame.columns:
        frame[PRICE_COLUMN] = pd.to_numeric(frame[PRICE_COLUMN], errors="coerce")
    if SAMPLE_COLUMN in frame.columns:
        frame[SAMPLE_COLUMN] = frame[SAMPLE_COLUMN].astype(str)
    return frame


def resolve_path(cli_path: str | None = None) -> Path:
    """Путь к CSV: аргумент → переменная окружения → значение по умолчанию."""
    if cli_path:
        return Path(cli_path)
    from_env = os.getenv(PREDICTIONS_PATH_ENV)
    return Path(from_env) if from_env else DEFAULT_PREDICTIONS_PATH


def price_bounds(frame: pd.DataFrame) -> tuple[int, int] | None:
    """Границы ползунка цены.

    Returns:
        Пару целых (низ, верх) либо ``None``, если в данных нет ни одного
        числового предсказания — тогда ползунок показывать не из чего.
    """
    prices = pd.to_numeric(frame[PRICE_COLUMN], errors="coerce").dropna()
    if prices.empty:
        return None
    # Округление наружу: int() усекает, и тогда крайнее объявление с копейками
    # выпадало бы из ползунка, выставленного на весь диапазон.
    low = int(np.floor(prices.min()))
    high = int(np.ceil(prices.max()))
    if high <= low:
        # Streamlit требует min_value < max_value; у одной цены диапазона нет.
        return None
    return low, high


def sample_counts(frame: pd.DataFrame) -> dict[str, int]:
    """Число объявлений по каждой известной выборке (0, если её нет в файле)."""
    counts = frame[SAMPLE_COLUMN].value_counts()
    return {sample: int(counts.get(sample, 0)) for sample in SAMPLE_LABELS}


def chart_clip(frame: pd.DataFrame) -> tuple[float, float] | None:
    """Границы шкалы гистограммы: 1–99 перцентили предсказанной цены.

    Обрезка касается только оси X графика: несколько объявлений дороже
    10 000 £ иначе сжимают основную массу в неразличимую полосу. Из выборки
    эти строки не выбрасываются — метрики и таблицы считаются по всем.

    Returns:
        Пару (низ, верх) для шкалы. Диапазон всегда непустой: если у всех
        объявлений одна цена, шкала расширяется на один шаг биннинга.
    """
    prices = frame[PRICE_COLUMN].dropna()
    if prices.empty:
        return None
    low = float(prices.quantile(Q_LOW))
    high = float(prices.quantile(Q_HIGH))
    if high <= low:
        # Одна и та же цена у всех объявлений — расширяем шкалу на шаг,
        # иначе домен оси вырождается в точку.
        return low - BIN_STEP / 2, high + BIN_STEP / 2
    return low, high


def describe(frame: pd.DataFrame) -> pd.DataFrame:
    """Сводная таблица по выборкам: сколько объявлений и статистики цены."""
    rows = []
    for sample, group in frame.groupby(SAMPLE_COLUMN, sort=False):
        prices = group[PRICE_COLUMN].dropna()
        row = {
            "Выборка": SAMPLE_LABELS.get(sample, sample),
            "Объявлений": len(group),
            "Средняя, £": round(float(prices.mean()), 1),
            "Медиана, £": round(float(prices.median()), 1),
            "10-й перцентиль, £": round(float(prices.quantile(0.1)), 1),
            "90-й перцентиль, £": round(float(prices.quantile(0.9)), 1),
        }
        if TARGET_COLUMN in group.columns and group[TARGET_COLUMN].notna().any():
            row["Средняя фактическая, £"] = round(
                float(group[TARGET_COLUMN].mean()), 1
            )
        rows.append(row)
    return pd.DataFrame(rows)


def quality_metrics(frame: pd.DataFrame) -> pd.DataFrame | None:
    """Метрики качества по выборкам — если в CSV есть фактическая цена.

    Returns:
        Таблица с MAE, медианной абсолютной ошибкой, MdAPE и R² по каждой
        выборке, либо ``None``, если разметки нет.
    """
    if TARGET_COLUMN not in frame.columns:
        return None

    paired = frame.dropna(subset=[TARGET_COLUMN, PRICE_COLUMN])
    if paired.empty:
        return None

    rows = []
    for sample, group in paired.groupby(SAMPLE_COLUMN, sort=False):
        truth = group[TARGET_COLUMN].to_numpy(dtype=float)
        predicted = group[PRICE_COLUMN].to_numpy(dtype=float)
        errors = np.abs(truth - predicted)
        nonzero = truth != 0
        rows.append(
            {
                "Выборка": SAMPLE_LABELS.get(sample, sample),
                "Объявлений": len(group),
                "MAE, £": round(float(errors.mean()), 1),
                "Медианная ошибка, £": round(float(np.median(errors)), 1),
                "MdAPE, %": round(
                    float(np.median(errors[nonzero] / np.abs(truth[nonzero])) * 100), 1
                ),
                "R²": round(
                    float(r2_score(truth, predicted)) if len(group) > 1 else float("nan"), 3
                ),
            }
        )
    return pd.DataFrame(rows)


def price_histogram(
    frame: pd.DataFrame, clip: tuple[float, float]
) -> pd.DataFrame:
    """Считает гистограмму цены по выборкам заранее.

    Биннинг выполняется в pandas, а не в браузере: в JSON графика уходят
    десятки строк вместо десятков тысяч, и подсказка показывает точные числа.
    """
    data = frame[frame[PRICE_COLUMN].between(*clip)]
    edges = np.arange(
        np.floor(clip[0] / BIN_STEP) * BIN_STEP,
        np.ceil(clip[1] / BIN_STEP) * BIN_STEP + BIN_STEP,
        BIN_STEP,
    )
    rows = []
    for sample in SAMPLE_LABELS:
        values = data.loc[data[SAMPLE_COLUMN] == sample, PRICE_COLUMN]
        counts, _ = np.histogram(values, bins=edges)
        for left, right, count in zip(edges[:-1], edges[1:], counts):
            rows.append(
                {
                    "sample": sample,
                    "bin_start": float(left),
                    "bin_end": float(right),
                    "listings": int(count),
                }
            )
    return pd.DataFrame(rows)


def distribution_chart(
    frame: pd.DataFrame, clip: tuple[float, float]
) -> alt.Chart:
    """Сравнение распределений предсказанной цены для двух выборок."""
    histogram = price_histogram(frame, clip)
    return (
        alt.Chart(histogram)
        # Наложение, а не стек: так две выборки сравниваются по форме, а не
        # суммируются в общую высоту.
        .mark_bar(binSpacing=1, stroke="#ffffff", strokeWidth=1, opacity=0.6)
        .encode(
            x=alt.X(
                "bin_start:Q",
                title=PRICE_LABEL,
                scale=alt.Scale(domain=list(clip)),
                axis=alt.Axis(
                    labelColor=TEXT_COLOR, titleColor=TEXT_COLOR, grid=False
                ),
            ),
            x2="bin_end:Q",
            y=alt.Y(
                "listings:Q",
                title="Число объявлений",
                # Без суммирования: две выборки накладываются, а не складываются.
                stack=None,
                axis=alt.Axis(
                    labelColor=TEXT_COLOR, titleColor=TEXT_COLOR, gridColor=GRID_COLOR
                ),
            ),
            color=alt.Color(
                f"{SAMPLE_COLUMN}:N",
                scale=alt.Scale(
                    domain=list(SAMPLE_LABELS), range=list(SAMPLE_COLORS.values())
                ),
                legend=alt.Legend(title=None, orient="top", labelColor=TEXT_COLOR),
                title=None,
            ),
            tooltip=[
                alt.Tooltip("bin_start:Q", title="От, £", format=".0f"),
                alt.Tooltip("bin_end:Q", title="До, £", format=".0f"),
                alt.Tooltip(f"{SAMPLE_COLUMN}:N", title="Выборка"),
                alt.Tooltip("listings:Q", title="Объявлений", format=".0f"),
            ],
        )
        .properties(height=320)
    )


def quantile_chart(frame: pd.DataFrame) -> alt.Chart:
    """Разброс цены по типу комнаты: медиана и межквартильный интервал.

    Вместо box plot считаются квантили — график получается из пяти чисел на
    выборку, а не из всех объявлений, и не теряет выбросы за пределами шкалы.
    """
    aggregated = (
        frame.groupby(["room_type", SAMPLE_COLUMN])[PRICE_COLUMN]
        .quantile([0.25, 0.5, 0.75])
        .unstack()
        .reset_index()
        .rename(columns={0.25: "q25", 0.5: "median", 0.75: "q75"})
    )
    aggregated.columns.name = None

    base = alt.Chart(aggregated).encode(
        x=alt.X(
            "room_type:N",
            title="Тип комнаты",
            axis=alt.Axis(labelColor=TEXT_COLOR, titleColor=TEXT_COLOR, labelAngle=0),
        ),
        y=alt.Y(
            "median:Q",
            title=PRICE_LABEL,
            scale=alt.Scale(type="log"),
            axis=alt.Axis(
                labelColor=TEXT_COLOR, titleColor=TEXT_COLOR, gridColor=GRID_COLOR
            ),
        ),
        color=alt.Color(
            f"{SAMPLE_COLUMN}:N",
            scale=alt.Scale(
                domain=list(SAMPLE_LABELS), range=list(SAMPLE_COLORS.values())
            ),
            legend=alt.Legend(title=None, orient="top", labelColor=TEXT_COLOR),
            title=None,
        ),
        xOffset=alt.XOffset(f"{SAMPLE_COLUMN}:N", sort=list(SAMPLE_LABELS)),
        tooltip=[
            alt.Tooltip("room_type:N", title="Тип комнаты"),
            alt.Tooltip(f"{SAMPLE_COLUMN}:N", title="Выборка"),
            alt.Tooltip("q25:Q", title="25-й перцентиль, £", format=".0f"),
            alt.Tooltip("median:Q", title="Медиана, £", format=".0f"),
            alt.Tooltip("q75:Q", title="75-й перцентиль, £", format=".0f"),
        ],
    )
    interval = base.mark_rule(strokeWidth=3, opacity=0.35)
    point = base.mark_point(filled=True, size=70, opacity=1, stroke="#ffffff", strokeWidth=2)
    return (interval + point).properties(height=320)


def neighbourhood_chart(frame: pd.DataFrame, top_n: int) -> alt.Chart:
    """Средняя предсказанная цена по районам (топ-N по числу объявлений)."""
    counts = frame["neighbourhood_cleansed"].value_counts().head(top_n).index
    subset = frame[frame["neighbourhood_cleansed"].isin(counts)]
    aggregated = (
        subset.groupby(["neighbourhood_cleansed", SAMPLE_COLUMN], as_index=False)[PRICE_COLUMN]
        .mean()
        .rename(columns={PRICE_COLUMN: "mean_price"})
    )
    return (
        alt.Chart(aggregated)
        .mark_bar(size=9, cornerRadiusEnd=4)
        .encode(
            y=alt.Y(
                "neighbourhood_cleansed:N",
                title=None,
                sort="-x",
                axis=alt.Axis(labelColor=TEXT_COLOR, labelLimit=220),
            ),
            x=alt.X(
                "mean_price:Q",
                title="Средняя предсказанная цена, £",
                axis=alt.Axis(labelColor=TEXT_COLOR, titleColor=TEXT_COLOR, gridColor=GRID_COLOR),
            ),
            color=alt.Color(
                f"{SAMPLE_COLUMN}:N",
                scale=alt.Scale(
                    domain=list(SAMPLE_LABELS), range=list(SAMPLE_COLORS.values())
                ),
                legend=alt.Legend(title=None, orient="top", labelColor=TEXT_COLOR),
                title=None,
            ),
            yOffset=alt.YOffset(f"{SAMPLE_COLUMN}:N", sort=list(SAMPLE_LABELS)),
            tooltip=[
                alt.Tooltip("neighbourhood_cleansed:N", title="Район"),
                alt.Tooltip(f"{SAMPLE_COLUMN}:N", title="Выборка"),
                alt.Tooltip("mean_price:Q", title="Средняя цена, £", format=".1f"),
            ],
        )
        .properties(height=max(240, 26 * len(counts)))
    )


def filtered_options(frame: pd.DataFrame, column: str) -> list[str]:
    """Отсортированный список значений колонки для фильтра."""
    if column not in frame.columns:
        return []
    return sorted(frame[column].dropna().astype(str).unique())


def main() -> None:
    """Точка входа Streamlit-приложения."""
    st.set_page_config(
        page_title="Airbnb: предсказанные цены",
        page_icon="🏠",
        layout="wide",
    )

    st.title("Предсказанные цены объявлений Airbnb")
    st.caption(
        "Лондон, Inside Airbnb. Цены предсказаны моделью "
        "`HistGradientBoostingRegressor` из `artifacts/model.pkl`; "
        "сравниваются базовая и новая выборки объявлений."
    )

    sidebar = st.sidebar
    sidebar.header("Данные")
    default_path = resolve_path()
    path_input = sidebar.text_input(
        "CSV с предсказаниями",
        value=str(default_path),
        help="Файл создаётся командой из блока ниже.",
    )
    path = Path(path_input)

    if not path.is_file():
        st.warning(
            "Файл с предсказаниями не найден. Сгенерируйте его — "
            "обучение нужно выполнить один раз."
        )
        st.code(GENERATE_COMMAND, language="bash")
        st.stop()

    try:
        frame = load_predictions(str(path))
    except pd.errors.ParserError as error:
        st.error(f"Не удалось прочитать CSV: {error}")
        st.stop()

    required = {PRICE_COLUMN, SAMPLE_COLUMN}
    missing = required - set(frame.columns)
    if missing:
        st.error(
            "В CSV нет обязательных колонок: "
            + ", ".join(sorted(missing))
            + ". Пересоздайте файл командой из блока выше."
        )
        st.stop()

    if frame.empty or frame[PRICE_COLUMN].isna().all():
        st.warning(
            "В CSV нет ни одного предсказания — строить графики не из чего. "
            "Пересоздайте файл командой из блока выше."
        )
        st.code(GENERATE_COMMAND, language="bash")
        st.stop()

    # --- Фильтры: одна строка на всё приложение ------------------------------
    rooms = filtered_options(frame, "room_type")
    selected_rooms = sidebar.multiselect("Тип комнаты", rooms, default=rooms)

    districts = filtered_options(frame, "neighbourhood_cleansed")
    selected_districts = sidebar.multiselect(
        "Район", districts, default=districts, placeholder="Все районы"
    )

    bounds = price_bounds(frame)
    price_range: tuple[float, float] | None = None
    if bounds is not None:
        # По умолчанию выбран весь диапазон: фильтр не должен молча прятать
        # объявления и расходиться с числом строк в CSV.
        price_range = sidebar.slider(
            "Диапазон предсказанной цены, £",
            min_value=bounds[0],
            max_value=bounds[1],
            value=bounds,
        )
    else:
        sidebar.caption("Все объявления с одной ценой — фильтр по диапазону скрыт.")

    sidebar.divider()
    sidebar.caption(
        "Чтобы обновить данные, запустите `python -m airbnb_price.batch` "
        "и перезагрузите страницу."
    )

    view = frame[frame[SAMPLE_COLUMN].isin(SAMPLE_LABELS)]
    if selected_rooms:
        view = view[view["room_type"].isin(selected_rooms)]
    if selected_districts:
        view = view[view["neighbourhood_cleansed"].isin(selected_districts)]
    if price_range is not None:
        view = view[view[PRICE_COLUMN].between(*price_range)]

    if view.empty:
        st.info("Под выбранные фильтры не подошло ни одно объявление.")
        st.stop()

    # --- Ключевые цифры ------------------------------------------------------
    counts = sample_counts(view)
    base_count = counts[BASE_SAMPLE]
    new_count = counts[NEW_SAMPLE]
    mean_price = float(view[PRICE_COLUMN].mean())
    median_price = float(view[PRICE_COLUMN].median())

    columns = st.columns(4)
    columns[0].metric("Объявлений всего", f"{len(view):,}".replace(",", " "))
    columns[1].metric(
        f"{SAMPLE_LABELS[BASE_SAMPLE]}",
        f"{base_count:,}".replace(",", " "),
        help="Первый снапшот данных.",
    )
    columns[2].metric(
        f"{SAMPLE_LABELS[NEW_SAMPLE]}",
        f"{new_count:,}".replace(",", " "),
        help="Последний снапшот — более свежие объявления.",
    )
    columns[3].metric(
        "Средняя предсказанная цена",
        f"{mean_price:,.0f} £".replace(",", " "),
        help=f"Медиана: {median_price:,.0f} £".replace(",", " "),
    )

    # --- Сравнение распределений --------------------------------------------
    st.subheader("Распределение предсказанной цены")
    clip = chart_clip(view)
    if clip is not None:
        st.caption(
            f"Ось X обрезана по 1–99 перцентилям ({clip[0]:.0f}–{clip[1]:.0f} £), "
            f"чтобы редкие дорогие объявления не сжимали основную массу. "
            f"Вне шкалы осталось "
            f"{int((~view[PRICE_COLUMN].between(*clip)).sum())} объявлений — "
            "в метриках и таблицах они учтены."
        )
        st.altair_chart(distribution_chart(view, clip), width="stretch")
    else:
        st.caption(
            "Все объявления с одной ценой — распределение вырождено, "
            "поэтому гистограмма не строится."
        )

    st.subheader("Статистики по выборкам")
    summary = describe(view)
    st.dataframe(summary, hide_index=True, width="stretch")

    delta_median = summary.loc[summary["Выборка"] == SAMPLE_LABELS[NEW_SAMPLE], "Медиана, £"]
    delta_base = summary.loc[summary["Выборка"] == SAMPLE_LABELS[BASE_SAMPLE], "Медиана, £"]
    if not delta_median.empty and not delta_base.empty:
        change = float(delta_median.iloc[0]) - float(delta_base.iloc[0])
        base_median = float(delta_base.iloc[0])
        if base_median:
            st.caption(
                f"Медиана в новой выборке отличается от базовой на "
                f"{change:+.1f} £ ({change / base_median * 100:+.1f}%)."
            )
        else:
            st.caption(
                f"Медиана в новой выборке отличается от базовой на {change:+.1f} £."
            )

    # --- Качество модели (если в CSV есть фактическая цена) -------------------
    metrics_table = quality_metrics(view)
    if metrics_table is not None:
        st.subheader("Качество предсказаний")
        st.caption(
            "Метрики считаются по фактической цене `price` из CSV. Выборки "
            "пересекаются с обучающими данными, поэтому MAE здесь ниже, чем "
            "на честном групповом тесте (≈ 90 £). R² сильно зависит от "
            "единичных объявлений дороже 10 000 £ — основная метрика MAE."
        )
        st.dataframe(metrics_table, hide_index=True, width="stretch")

    # --- Второй разрез: тип комнаты -----------------------------------------
    if "room_type" in view.columns:
        st.subheader("Цена по типу комнаты")
        st.caption(
            "Логарифмическая шкала: разброс цен в разных типах жилья различается на порядки."
        )
        st.altair_chart(quantile_chart(view), width="stretch")

    # --- Третий разрез: районы ----------------------------------------------
    if "neighbourhood_cleansed" in view.columns:
        st.subheader("Средняя цена по районам")
        top_n = st.slider("Сколько районов показать", 5, 20, 12, step=1)
        st.caption("Районы упорядочены по числу объявлений в выборке.")
        st.altair_chart(neighbourhood_chart(view, top_n), width="stretch")

    # --- Таблица данных -----------------------------------------------------
    with st.expander("Показать данные (первые 200 строк)"):
        preview_columns = [
            column
            for column in (
                SAMPLE_COLUMN,
                "snapshot_date",
                "listing_id",
                "neighbourhood_cleansed",
                "room_type",
                "accommodates",
                TARGET_COLUMN,
                PRICE_COLUMN,
            )
            if column in view.columns
        ]
        st.dataframe(
            view[preview_columns].head(200),
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Скачать отфильтрованный CSV",
            data=view[preview_columns].to_csv(index=False).encode("utf-8"),
            file_name="predictions_filtered.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()