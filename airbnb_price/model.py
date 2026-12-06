"""Обучение, оценка и сериализация модели.

Модуль не знает про S3 и Docker: на вход приходит DataFrame, на выходе —
обученный Pipeline, метрики и файл ``model.pkl``.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .config import (
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    GROUP_COLUMN,
    TARGET_COLUMN,
)
from .features import build_pipeline

DEFAULT_TEST_SIZE = 0.2


@dataclass
class Metrics:
    """Метрики качества регрессии на тестовой выборке."""

    rmse: float
    mae: float
    median_ae: float
    r2: float
    mdape: float

    def as_dict(self) -> dict[str, float]:
        return {key: float(value) for key, value in asdict(self).items()}

    def __str__(self) -> str:
        return (
            f"RMSE={self.rmse:.2f} MAE={self.mae:.2f} "
            f"MedianAE={self.median_ae:.2f} R2={self.r2:.4f} MdAPE={self.mdape:.2f}%"
        )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    """Считает набор метрик регрессии (в исходных денежных единицах)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    nonzero = y_true != 0
    mdape = (
        float(np.median(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100)
        if nonzero.any()
        else float("nan")
    )
    return Metrics(
        rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
        mae=float(mean_absolute_error(y_true, y_pred)),
        median_ae=float(median_absolute_error(y_true, y_pred)),
        r2=float(r2_score(y_true, y_pred)),
        mdape=mdape,
    )


def split_train_test(
    frame: pd.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = 42,
    group_aware: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Делит данные на train/test.

    По умолчанию используется ``GroupShuffleSplit`` по ``listing_id``: один и
    тот же листинг встречается в нескольких снапшотах, и при обычном
    случайном разбиении его строки попадают и в train, и в test — метрики
    становятся оптимистичными. Групповое разбиение имитирует ситуацию
    «новые объявления», поэтому честно.
    """
    if group_aware and GROUP_COLUMN in frame.columns:
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_idx, test_idx = next(
            splitter.split(frame, groups=frame[GROUP_COLUMN])
        )
    else:
        train_idx, test_idx = train_test_split(
            np.arange(len(frame)), test_size=test_size, random_state=random_state
        )
    return (
        frame.iloc[train_idx].reset_index(drop=True),
        frame.iloc[test_idx].reset_index(drop=True),
    )


def train_model(
    train_frame: pd.DataFrame,
    *,
    model_params: dict[str, Any] | None = None,
) -> Any:
    """Обучает Pipeline на тренировочной части.

    Args:
        train_frame: таблица с признаками и целевой колонкой.
        model_params: переопределения гиперпараметров :func:`build_pipeline`.

    Returns:
        Обученный ``TransformedTargetRegressor`` с внутри Pipeline.
    """
    params = dict(model_params or {})
    pipeline = build_pipeline(**params)
    X = train_frame[FEATURE_COLUMNS]
    y = train_frame[TARGET_COLUMN].to_numpy(dtype=float)
    pipeline.fit(X, y)
    return pipeline


def predict(model: Any, frame: pd.DataFrame) -> np.ndarray:
    """Предсказывает цену для таблицы с признаками."""
    return np.asarray(model.predict(frame[FEATURE_COLUMNS]), dtype=float)


def evaluate(model: Any, frame: pd.DataFrame) -> Metrics:
    """Считает метрики модели на размеченной таблице."""
    y_true = frame[TARGET_COLUMN].to_numpy(dtype=float)
    return compute_metrics(y_true, predict(model, frame))


def save_model(model: Any, path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Сохраняет обученный Pipeline в pickle-файл (создаёт каталог)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_model(path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    """Загружает Pipeline из pickle без повторного обучения.

    Raises:
        FileNotFoundError: файл модели отсутствует (обучение ещё не выполнено).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Файл модели не найден: {path}. Сначала запустите обучение "
            "(сервис train в compose.yaml)."
        )
    with path.open("rb") as handle:
        return pickle.load(handle)


def save_metadata(metadata: dict[str, Any], path: str | Path) -> Path:
    """Сохраняет метаданные обучения в JSON (для отчёта и API)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, default=str)
    return path


def load_metadata(path: str | Path) -> dict[str, Any]:
    """Читает метаданные обучения; при отсутствии файла возвращает пустой словарь."""
    path = Path(path)
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def fit_and_evaluate(
    frame: pd.DataFrame,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = 42,
    model_params: dict[str, Any] | None = None,
    group_aware: bool = True,
) -> tuple[Any, Metrics, pd.DataFrame, pd.DataFrame]:
    """Полный цикл: разбиение → обучение → оценка на тесте."""
    train_frame, test_frame = split_train_test(
        frame,
        test_size=test_size,
        random_state=random_state,
        group_aware=group_aware,
    )
    model = train_model(train_frame, model_params=model_params)
    metrics = evaluate(model, test_frame)
    return model, metrics, train_frame, test_frame
