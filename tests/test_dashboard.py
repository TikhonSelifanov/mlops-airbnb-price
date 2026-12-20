"""Тесты подготовки данных для дашборда и Streamlit-приложения.

CSV с предсказаниями не хранится в репозитории: он создаётся из обученной
модели. Поэтому тесты строят маленький CSV сами и проверяют, что приложение
его читает и отрисовывает без обращения к API, S3 и обучению на полных данных.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from airbnb_price.batch import (
    BASE_SAMPLE,
    NEW_SAMPLE,
    PREDICTION_COLUMN,
    SAMPLE_COLUMN,
    add_predictions,
    build_prediction_frame,
    split_by_snapshot,
    summarize,
)
from airbnb_price.config import GROUP_COLUMN, TARGET_COLUMN

#: Колонка с предсказанной ценой в CSV дашборда.
PRICE_COLUMN = PREDICTION_COLUMN


@pytest.fixture
def multi_snapshot_frame(synthetic_frame):
    """Синтетические данные с тремя снапшотами, как в настоящем датасете."""
    frames = []
    for offset, date in enumerate(("2026-03-21", "2026-06-19", "2026-09-17")):
        part = synthetic_frame.head(60).copy()
        part["snapshot_date"] = pd.Timestamp(date)
        part["price"] = part["price"] + offset * 10
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def test_split_by_snapshot_takes_first_and_last(multi_snapshot_frame):
    base, new = split_by_snapshot(multi_snapshot_frame)
    assert base["snapshot_date"].unique().tolist() == [pd.Timestamp("2026-03-21")]
    assert new["snapshot_date"].unique().tolist() == [pd.Timestamp("2026-09-17")]
    assert len(base) == len(new) == 60


def test_split_by_snapshot_ignores_middle_snapshots(multi_snapshot_frame):
    """Средний снапшот в сравнение не попадает — иначе выборки пересекутся."""
    base, new = split_by_snapshot(multi_snapshot_frame)
    used = len(base) + len(new)
    assert used == 2 * 60
    assert used < len(multi_snapshot_frame)


def test_split_by_snapshot_falls_back_to_halves(synthetic_frame):
    """Без колонки snapshot_date данные делятся пополам."""
    frame = synthetic_frame.drop(columns=["snapshot_date"])
    base, new = split_by_snapshot(frame)
    assert len(base) + len(new) == len(frame)
    assert len(base) == len(frame) // 2


def test_split_by_snapshot_single_value_falls_back(synthetic_frame):
    frame = synthetic_frame.copy()
    frame["snapshot_date"] = pd.Timestamp("2026-03-21")
    base, new = split_by_snapshot(frame)
    assert len(base) + len(new) == len(frame)


def test_add_predictions_adds_price_and_label(fitted_pipeline, synthetic_frame):
    data = synthetic_frame.head(10)
    result = add_predictions(fitted_pipeline, data, sample=BASE_SAMPLE)
    assert len(result) == 10
    assert (result[PREDICTION_COLUMN] > 0).all()
    assert (result[SAMPLE_COLUMN] == BASE_SAMPLE).all()
    # Исходная таблица не меняется.
    assert PREDICTION_COLUMN not in data.columns


def test_build_prediction_frame_labels_both_samples(fitted_pipeline, multi_snapshot_frame):
    predictions = build_prediction_frame(fitted_pipeline, multi_snapshot_frame)
    assert set(predictions[SAMPLE_COLUMN]) == {BASE_SAMPLE, NEW_SAMPLE}
    assert predictions[PREDICTION_COLUMN].notna().all()
    assert PREDICTION_COLUMN in predictions.columns


def test_build_prediction_frame_keeps_true_prices(fitted_pipeline, multi_snapshot_frame):
    """Фактическая цена сохраняется — по ней считаются метрики в дашборде."""
    predictions = build_prediction_frame(fitted_pipeline, multi_snapshot_frame)
    assert TARGET_COLUMN in predictions.columns
    assert predictions[TARGET_COLUMN].notna().all()


def test_summarize_reports_counts_and_statistics(fitted_pipeline, multi_snapshot_frame):
    predictions = build_prediction_frame(fitted_pipeline, multi_snapshot_frame)
    summary = summarize(predictions)

    assert set(summary[SAMPLE_COLUMN]) == {BASE_SAMPLE, NEW_SAMPLE}
    assert summary["listings"].sum() == len(predictions)
    for statistic in ("mean", "median", "q10", "q90"):
        assert f"{PREDICTION_COLUMN}_{statistic}" in summary.columns
    # Новая выборка дороже базовой: в фикстуре к цене прибавлено 20 £.
    base_median = summary.loc[summary[SAMPLE_COLUMN] == BASE_SAMPLE, f"{TARGET_COLUMN}_median"]
    new_median = summary.loc[summary[SAMPLE_COLUMN] == NEW_SAMPLE, f"{TARGET_COLUMN}_median"]
    assert float(new_median.iloc[0]) > float(base_median.iloc[0])


def test_summarize_works_without_true_prices(fitted_pipeline, multi_snapshot_frame):
    predictions = build_prediction_frame(fitted_pipeline, multi_snapshot_frame)
    summary = summarize(predictions.drop(columns=[TARGET_COLUMN]))
    assert not summary.empty
    assert f"{PREDICTION_COLUMN}_median" in summary.columns


def test_quality_metrics_reported_per_sample():
    """Метрики качества считаются по фактической цене, если она есть."""
    import app as dashboard

    frame = pd.DataFrame(
        {
            SAMPLE_COLUMN: [BASE_SAMPLE, BASE_SAMPLE, NEW_SAMPLE, NEW_SAMPLE],
            TARGET_COLUMN: [100.0, 200.0, 300.0, 400.0],
            PREDICTION_COLUMN: [110.0, 190.0, 300.0, 380.0],
        }
    )
    table = dashboard.quality_metrics(frame)

    assert table is not None
    assert len(table) == 2
    assert {"MAE, £", "MdAPE, %", "R²"} <= set(table.columns)
    base = table[table["Выборка"] == dashboard.SAMPLE_LABELS[BASE_SAMPLE]]
    assert float(base["MAE, £"].iloc[0]) == pytest.approx(10.0)


def test_quality_metrics_absent_without_true_prices():
    import app as dashboard

    frame = pd.DataFrame(
        {SAMPLE_COLUMN: [BASE_SAMPLE, NEW_SAMPLE], PREDICTION_COLUMN: [100.0, 200.0]}
    )
    assert dashboard.quality_metrics(frame) is None


def test_price_bounds_rounds_outwards():
    """int() усекал бы максимум и крайнее объявление выпадало из ползунка."""
    import app as dashboard

    frame = pd.DataFrame(
        {SAMPLE_COLUMN: [BASE_SAMPLE, NEW_SAMPLE], PREDICTION_COLUMN: [99.4, 200.7]}
    )
    assert dashboard.price_bounds(frame) == (99, 201)


def test_price_bounds_absent_without_predictions():
    import app as dashboard

    frame = pd.DataFrame({SAMPLE_COLUMN: [BASE_SAMPLE], PREDICTION_COLUMN: [float("nan")]})
    assert dashboard.price_bounds(frame) is None


def test_price_bounds_absent_for_a_single_price():
    """Streamlit требует min_value < max_value, поэтому фильтр скрывается."""
    import app as dashboard

    frame = pd.DataFrame({SAMPLE_COLUMN: [BASE_SAMPLE], PREDICTION_COLUMN: [100.0]})
    assert dashboard.price_bounds(frame) is None


def test_chart_clip_stays_non_degenerate():
    """Если у всех объявлений одна цена, домен оси не должен схлопнуться в точку."""
    import app as dashboard

    frame = pd.DataFrame({SAMPLE_COLUMN: [BASE_SAMPLE], PREDICTION_COLUMN: [100.0]})
    clip = dashboard.chart_clip(frame)
    assert clip is not None
    low, high = clip
    assert low < high
    assert low <= 100.0 <= high


def test_sample_counts_reports_zero_for_missing_sample():
    import app as dashboard

    frame = pd.DataFrame(
        {SAMPLE_COLUMN: [BASE_SAMPLE, BASE_SAMPLE], PREDICTION_COLUMN: [100.0, 200.0]}
    )
    assert dashboard.sample_counts(frame) == {BASE_SAMPLE: 2, NEW_SAMPLE: 0}


@pytest.fixture
def predictions_csv(fitted_pipeline, multi_snapshot_frame, tmp_path) -> Path:
    """CSV с предсказаниями — тот же формат, что создаёт batch-скрипт."""
    predictions = build_prediction_frame(fitted_pipeline, multi_snapshot_frame)
    path = tmp_path / "predictions.csv"
    predictions.to_csv(path, index=False)
    return path


def test_app_renders_with_predictions_csv(predictions_csv, monkeypatch):
    """Приложение запускается и показывает цифры, таблицы и графики."""
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.setenv("PREDICTIONS_PATH", str(predictions_csv))

    app = AppTest.from_file(str(app_path), default_timeout=120).run()

    assert not app.exception
    assert app.title[0].value
    assert len(app.metric) == 4
    assert len(app.get("vega_lite_chart")) >= 2
    assert len(app.dataframe) >= 1
    assert not app.error


def test_app_reports_missing_file(tmp_path, monkeypatch):
    """Если CSV нет, приложение подсказывает команду, а не падает трейсбеком."""
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.setenv("PREDICTIONS_PATH", str(tmp_path / "absent.csv"))

    app = AppTest.from_file(str(app_path), default_timeout=120).run()

    assert not app.exception
    assert app.warning
    assert "airbnb_price.batch" in app.code[0].value


def test_app_filters_narrow_the_view(predictions_csv, monkeypatch):
    """Фильтр по типу комнаты сокращает число объявлений в метрике."""
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.setenv("PREDICTIONS_PATH", str(predictions_csv))

    app = AppTest.from_file(str(app_path), default_timeout=120).run()
    total_before = int(app.metric[0].value.replace(" ", ""))

    app.multiselect[0].set_value(["Private room"]).run()
    total_after = int(app.metric[0].value.replace(" ", ""))

    assert total_after < total_before
    assert not app.exception


def test_app_counts_every_row_of_the_csv(predictions_csv, monkeypatch):
    """Ползунок диапазона по умолчанию не прячет строки: всего == число в CSV."""
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.setenv("PREDICTIONS_PATH", str(predictions_csv))

    app = AppTest.from_file(str(app_path), default_timeout=120).run()

    rows = len(pd.read_csv(predictions_csv))
    total = int(app.metric[0].value.replace(" ", ""))
    assert total == rows


def _run_app_with_csv(tmp_path, monkeypatch, body: str):
    """Готовит CSV с указанным содержимым и запускает приложение на нём."""
    from streamlit.testing.v1 import AppTest

    path = tmp_path / "predictions.csv"
    path.write_text(body, encoding="utf-8")
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.setenv("PREDICTIONS_PATH", str(path))
    return AppTest.from_file(str(app_path), default_timeout=120).run(), path


def test_app_survives_csv_without_predictions(tmp_path, monkeypatch):
    """Пустой CSV — предупреждение и команда генерации, а не трейсбек."""
    app, _ = _run_app_with_csv(
        tmp_path, monkeypatch, f"{SAMPLE_COLUMN},{PRICE_COLUMN}\n"
    )
    assert not app.exception
    assert app.warning
    assert "airbnb_price.batch" in app.code[0].value


def test_app_survives_csv_with_only_nan_predictions(tmp_path, monkeypatch):
    app, _ = _run_app_with_csv(
        tmp_path, monkeypatch, f"{SAMPLE_COLUMN},{PRICE_COLUMN}\n{BASE_SAMPLE},\n{NEW_SAMPLE},\n"
    )
    assert not app.exception
    assert app.warning


def test_app_survives_a_single_price(tmp_path, monkeypatch):
    """Одна цена на всё: ползунок диапазона скрывается, приложение работает."""
    app, _ = _run_app_with_csv(
        tmp_path,
        monkeypatch,
        f"{SAMPLE_COLUMN},{PRICE_COLUMN}\n{BASE_SAMPLE},100.0\n{NEW_SAMPLE},100.0\n",
    )
    assert not app.exception
    assert not app.error
    assert len(app.metric) == 4
    # В этом CSV нет районов, поэтому слайдер «сколько районов» тоже не нужен.
    assert app.slider == []


def test_app_survives_csv_without_room_type(tmp_path, monkeypatch):
    """Нет колонки room_type — разрез по типам жилья не рисуется."""
    app, _ = _run_app_with_csv(
        tmp_path,
        monkeypatch,
        f"{SAMPLE_COLUMN},{PRICE_COLUMN}\n{BASE_SAMPLE},100.0\n{NEW_SAMPLE},200.0\n",
    )
    assert not app.exception
    assert not app.error
    assert len(app.metric) == 4


def test_app_survives_missing_new_sample(tmp_path, monkeypatch):
    """В файле только базовая выборка — вторая метрика показывает ноль."""
    app, _ = _run_app_with_csv(
        tmp_path,
        monkeypatch,
        f"{SAMPLE_COLUMN},{PRICE_COLUMN}\n{BASE_SAMPLE},100.0\n{BASE_SAMPLE},150.0\n",
    )
    assert not app.exception
    assert int(app.metric[2].value.replace(" ", "")) == 0


def test_app_survives_zero_base_median(tmp_path, monkeypatch):
    """Нулевая медиана базовой выборки не должна давать деление на ноль."""
    app, _ = _run_app_with_csv(
        tmp_path,
        monkeypatch,
        f"{SAMPLE_COLUMN},{PRICE_COLUMN}\n{BASE_SAMPLE},0.0\n{NEW_SAMPLE},200.0\n",
    )
    assert not app.exception
    assert not app.error