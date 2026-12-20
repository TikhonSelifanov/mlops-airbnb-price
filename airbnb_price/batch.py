"""Подготовка CSV с предсказаниями для Streamlit-приложения.

Streamlit-дашборд не вызывает API и не обучает модель: он читает готовый CSV.
Этот модуль создаёт такой CSV из файла модели. Две выборки разделены по
снапшотам ``snapshot_date``:

* **базовая** — первый снапшот (данные на начало периода);
* **новая** — последний снапшот (более свежие объявления).

Такое деление осмысленно: снапшоты разнесены по времени, поэтому «новая»
выборка имитирует поток новых объявлений, а не случайную подвыборку.

Пример:
    python -m airbnb_price.batch --model-path artifacts/model.pkl \
        --output-path data/predictions.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_MODEL_PATH,
    DEFAULT_S3_BUCKET,
    DEFAULT_S3_KEY,
    FEATURE_COLUMNS,
    GROUP_COLUMN,
    LOCAL_DATA_PATH,
    TARGET_COLUMN,
)
from .data import load_dataset
from .model import compute_metrics, load_model, predict

logger = logging.getLogger("airbnb_price.batch")

#: Имя колонки с предсказанной ценой.
PREDICTION_COLUMN = "predicted_price"
#: Имя колонки с меткой выборки (``base`` / ``new``).
SAMPLE_COLUMN = "sample"
#: Значение ``snapshot_date``, если колонки в данных нет.
DEFAULT_SAMPLE_COLUMN = "snapshot_date"

BASE_SAMPLE = "base"
NEW_SAMPLE = "new"


def split_by_snapshot(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Делит данные на базовую и новую выборки по первому/последнему снапшоту.

    Если колонки ``snapshot_date`` нет (или в ней одно значение), выборки
    делятся пополам по индексу — приложение продолжает работать.

    Returns:
        Пара (базовая, новая) выборок с одинаковым набором колонок.
    """
    if DEFAULT_SAMPLE_COLUMN in frame.columns and frame[DEFAULT_SAMPLE_COLUMN].nunique() > 1:
        dates = sorted(frame[DEFAULT_SAMPLE_COLUMN].dropna().unique())
        base = frame[frame[DEFAULT_SAMPLE_COLUMN] == dates[0]]
        new = frame[frame[DEFAULT_SAMPLE_COLUMN] == dates[-1]]
        return base.reset_index(drop=True), new.reset_index(drop=True)

    middle = len(frame) // 2
    return (
        frame.iloc[:middle].reset_index(drop=True),
        frame.iloc[middle:].reset_index(drop=True),
    )


def add_predictions(
    model,
    frame: pd.DataFrame,
    *,
    sample: str,
) -> pd.DataFrame:
    """Возвращает копию таблицы с колонками ``predicted_price`` и ``sample``."""
    result = frame.copy()
    result[PREDICTION_COLUMN] = np.round(predict(model, result), 2)
    result[SAMPLE_COLUMN] = sample
    return result


def build_prediction_frame(
    model,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Собирает таблицу с предсказаниями для базовой и новой выборок."""
    base, new = split_by_snapshot(frame)
    return pd.concat(
        [
            add_predictions(model, base, sample=BASE_SAMPLE),
            add_predictions(model, new, sample=NEW_SAMPLE),
        ],
        ignore_index=True,
    )


def summarize(predictions: pd.DataFrame) -> pd.DataFrame:
    """Сводка по выборкам: число объявлений и статистики цены и прогноза.

    Колонка фактической цены необязательна: без разметки сводка строится только
    по предсказаниям.
    """
    columns = [PREDICTION_COLUMN]
    if TARGET_COLUMN in predictions.columns:
        columns.insert(0, TARGET_COLUMN)

    rows = []
    for name, group in predictions.groupby(SAMPLE_COLUMN, sort=False):
        row = {
            "sample": name,
            "listings": len(group),
            "unique_listings": group[GROUP_COLUMN].nunique()
            if GROUP_COLUMN in group.columns
            else len(group),
        }
        for column in columns:
            for statistic, value in (
                ("mean", float(group[column].mean())),
                ("median", float(group[column].median())),
                ("q10", float(group[column].quantile(0.1))),
                ("q90", float(group[column].quantile(0.9))),
            ):
                row[f"{column}_{statistic}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def build_parser() -> argparse.ArgumentParser:
    """CLI-аргументы подготовки предсказаний."""
    parser = argparse.ArgumentParser(
        description="Считает предсказания модели и сохраняет CSV для Streamlit.",
    )
    source = parser.add_argument_group("источник данных")
    source.add_argument("--s3-uri", default=None, help="URI вида s3://bucket/key.")
    source.add_argument("--bucket", default=DEFAULT_S3_BUCKET)
    source.add_argument("--key", default=DEFAULT_S3_KEY)
    source.add_argument("--local-path", default=str(LOCAL_DATA_PATH))

    artifacts = parser.add_argument_group("артефакты")
    artifacts.add_argument(
        "--model-path", default=str(DEFAULT_MODEL_PATH), help="Обученный model.pkl."
    )
    artifacts.add_argument(
        "--output-path",
        default="data/predictions.csv",
        help="Куда сохранить CSV с предсказаниями.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Создаёт CSV с предсказаниями. Возвращает код выхода."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )

    local_path = Path(args.local_path) if args.local_path else None
    if local_path is not None and not local_path.is_file():
        logger.warning("Локальный fallback отсутствует: %s", local_path)
        local_path = None

    try:
        frame = load_dataset(
            s3_uri=args.s3_uri,
            bucket=args.bucket,
            key=args.key,
            local_path=local_path,
        )
        model = load_model(args.model_path)
    except Exception:  # noqa: BLE001 - скрипт должен явно упасть с кодом 1
        logger.error("Не удалось подготовить данные или модель:\n%s", traceback.format_exc())
        return 1

    predictions = build_prediction_frame(model, frame)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        column
        for column in (
            SAMPLE_COLUMN,
            DEFAULT_SAMPLE_COLUMN,
            GROUP_COLUMN,
            *FEATURE_COLUMNS,
            TARGET_COLUMN,
            PREDICTION_COLUMN,
        )
        if column in predictions.columns
    ]
    predictions[columns].to_csv(output_path, index=False)
    logger.info("Сохранено %d строк в %s", len(predictions), output_path)

    print(summarize(predictions).to_string(index=False))

    if TARGET_COLUMN in predictions.columns:
        for name, group in predictions.groupby(SAMPLE_COLUMN, sort=False):
            metrics = compute_metrics(
                group[TARGET_COLUMN].to_numpy(dtype=float),
                group[PREDICTION_COLUMN].to_numpy(dtype=float),
            )
            logger.info("Метрики на выборке %s: %s", name, metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())