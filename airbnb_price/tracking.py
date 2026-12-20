"""Логирование экспериментов в MLflow как библиотека (без сервера и UI).

MLflow работает прямо из Python: трекинг лежит в SQLite-файле ``mlflow.db`` в
корне проекта, артефакты ранов — в каталоге ``mlartifacts/``. Оба пути
перечислены в ``.gitignore``, поэтому результаты экспериментов не попадают в
репозиторий.

Почему SQLite, а не каталог ``mlruns``: начиная с MLflow 3 файловый backend
переведён в режим поддержки и по умолчанию отказывается создавать новые раны.
SQLite — штатная замена, и для неё не нужен tracking-сервер.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature

from .config import FEATURE_COLUMNS, NUMERIC_FEATURES, PROJECT_ROOT
from .model import Metrics, evaluate, predict, save_model, split_train_test, train_model

#: Имя эксперимента по умолчанию.
DEFAULT_EXPERIMENT = "airbnb-price"
#: Файл базы трекинга (в корне проекта, в .gitignore).
DEFAULT_DB_PATH = PROJECT_ROOT / "mlflow.db"
#: Каталог артефактов ранов (в корне проекта, в .gitignore).
DEFAULT_ARTIFACT_PATH = PROJECT_ROOT / "mlartifacts"
#: Имя модели внутри рана: адрес получается как ``runs:/<run_id>/model``.
MODEL_ARTIFACT_NAME = "model"
#: Переменная окружения, перекрывающая путь к базе трекинга.
TRACKING_URI_ENV = "MLFLOW_TRACKING_URI"

# MLflow 3 по умолчанию сериализует sklearn-модели через skops и требует
# перечислить доверенные типы (HistGradientBoosting содержит TreePredictor).
# Формат pickle выбирается осознанно: он совпадает с тем, что пишет
# ``model.pkl`` (см. :func:`airbnb_price.model.save_model`), и не требует
# списка типов, который пришлось бы расширять при смене модели.
SERIALIZATION_FORMAT = "pickle"


def get_tracking_uri(
    db_path: str | Path | None = None,
    tracking_uri: str | None = None,
) -> str:
    """Возвращает tracking URI MLflow.

    Приоритет: явный аргумент → явный ``db_path`` → переменная
    ``MLFLOW_TRACKING_URI`` → локальная SQLite-база в корне проекта.

    ``db_path`` проверяется раньше переменной окружения намеренно:
    ``mlflow.set_tracking_uri()`` сама записывает URI в ``MLFLOW_TRACKING_URI``,
    поэтому без этого порядка вызов с другим ``db_path`` в том же процессе
    молча продолжал бы писать в старое хранилище.
    """
    if tracking_uri:
        return tracking_uri
    if db_path:
        return "sqlite:///" + Path(db_path).expanduser().resolve().as_posix()

    from_env = os.getenv(TRACKING_URI_ENV)
    if from_env:
        return from_env
    return "sqlite:///" + Path(DEFAULT_DB_PATH).expanduser().resolve().as_posix()


def init_mlflow(
    experiment: str = DEFAULT_EXPERIMENT,
    *,
    db_path: str | Path | None = None,
    tracking_uri: str | None = None,
    artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
) -> str:
    """Настраивает MLflow на локальную SQLite-базу и выбирает эксперимент.

    Каталог артефактов задаётся только при первом создании эксперимента:
    MLflow не позволяет менять его у существующего.

    Returns:
        Использованный tracking URI.
    """
    uri = get_tracking_uri(db_path, tracking_uri)
    mlflow.set_tracking_uri(uri)

    if mlflow.get_experiment_by_name(experiment) is None:
        location = Path(artifact_path).expanduser().resolve().as_uri()
        mlflow.create_experiment(experiment, artifact_location=location)
    mlflow.set_experiment(experiment)
    return uri


def log_training_run(
    model: Any,
    metrics: Metrics,
    *,
    params: Mapping[str, Any],
    run_name: str | None = None,
    tags: Mapping[str, str] | None = None,
    test_frame: pd.DataFrame | None = None,
    log_model: bool = True,
    model_path: str | Path | None = None,
) -> str:
    """Логирует один ран: параметры, метрики, теги и Pipeline как артефакт.

    Args:
        model: обученный Pipeline.
        metrics: метрики на тестовой выборке.
        params: гиперпараметры и параметры разбиения (плоский словарь).
        run_name: имя рана в таблице сравнения.
        tags: произвольные теги рана.
        test_frame: тестовая выборка — из неё берётся ``input_example`` и
            строится схема входных данных модели (необязательно).
        log_model: логировать ли модель как артефакт рана.
        model_path: если задан — дополнительно сохранить ``model.pkl``
            и приложить файл к рану.

    Returns:
        ``run_id`` созданного рана.
    """
    signature = None
    input_example = None
    if test_frame is not None and len(test_frame):
        # Числовые признаки приводятся к float: иначе MLflow выводит в схеме
        # целочисленные колонки и предупреждает, что пропуски в них станут
        # ошибкой валидации. В данных пропуски в числовых признаках есть.
        input_example = (
            test_frame[FEATURE_COLUMNS]
            .head(5)
            .astype({name: "float64" for name in NUMERIC_FEATURES})
        )
        signature = infer_signature(input_example, predict(model, test_frame.head(5)))

    with mlflow.start_run(run_name=run_name, tags=dict(tags or {})) as run:
        clean_params = {key: value for key, value in params.items() if value is not None}
        mlflow.log_params(clean_params)
        mlflow.log_metrics(metrics.as_dict())

        if log_model:
            mlflow.sklearn.log_model(
                model,
                name=MODEL_ARTIFACT_NAME,
                signature=signature,
                input_example=input_example,
                serialization_format=SERIALIZATION_FORMAT,
            )

        if model_path is not None:
            saved = save_model(model, model_path)
            mlflow.log_artifact(str(saved), artifact_path="pickle")

        return run.info.run_id


def train_and_log(
    frame: pd.DataFrame,
    *,
    model_params: Mapping[str, Any] | None = None,
    run_name: str | None = None,
    tags: Mapping[str, str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    db_path: str | Path = DEFAULT_DB_PATH,
    artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
    experiment: str = DEFAULT_EXPERIMENT,
    model_path: str | Path | None = None,
) -> str:
    """Полный цикл одного рана: разбиение → обучение → оценка → логирование.

    Разбиение групповое по ``listing_id`` — то же, что в обучении из ДЗ1,
    поэтому метрики ранов сравнимы между собой.
    """
    init_mlflow(
        experiment,
        db_path=db_path,
        artifact_path=artifact_path,
    )
    train_frame, test_frame = split_train_test(
        frame, test_size=test_size, random_state=random_state
    )
    model = train_model(train_frame, model_params=model_params)
    metrics = evaluate(model, test_frame)

    params = {
        **dict(model_params or {}),
        "test_size": test_size,
        "random_state": random_state,
        "n_train": len(train_frame),
        "n_test": len(test_frame),
        "split": "group(listing_id)",
    }
    return log_training_run(
        model,
        metrics,
        params=params,
        run_name=run_name,
        tags=tags,
        test_frame=test_frame,
        model_path=model_path,
    )


def load_run_model(run_id: str) -> Any:
    """Загружает Pipeline из артефактов рана (без повторного обучения)."""
    return mlflow.sklearn.load_model(f"runs:/{run_id}/{MODEL_ARTIFACT_NAME}")


def compare_runs(
    experiment: str = DEFAULT_EXPERIMENT,
    *,
    metrics: list[str] | None = None,
    params: list[str] | None = None,
) -> pd.DataFrame:
    """Таблица сравнения ранов: параметры, метрики, имя рана и статус.

    Отсортирована по MAE — основной метрике проекта (устойчива к выбросам).

    Args:
        experiment: имя эксперимента.
        metrics: какие метрики оставить (по умолчанию все из :class:`Metrics`).
        params: какие параметры оставить (по умолчанию — все залогированные).
    """
    runs = mlflow.search_runs(experiment_names=[experiment])
    if runs.empty:
        return runs

    metric_names = metrics or list(Metrics.__dataclass_fields__)
    table = pd.DataFrame(
        {
            "run_id": runs["run_id"],
            "run_name": runs.get("tags.mlflow.runName"),
            "status": runs.get("status"),
        }
    )
    for name in metric_names:
        column = f"metrics.{name}"
        if column in runs.columns:
            table[name] = runs[column].astype(float)

    param_columns = (
        [column for column in runs.columns if column.startswith("params.")]
        if params is None
        else [f"params.{name}" for name in params]
    )
    for column in param_columns:
        if column in runs.columns:
            table[column.split(".", 1)[1]] = runs[column]

    if "mae" in table.columns:
        table = table.sort_values("mae").reset_index(drop=True)
    return table


__all__ = [
    "DEFAULT_ARTIFACT_PATH",
    "DEFAULT_DB_PATH",
    "DEFAULT_EXPERIMENT",
    "MODEL_ARTIFACT_NAME",
    "SERIALIZATION_FORMAT",
    "compare_runs",
    "get_tracking_uri",
    "init_mlflow",
    "load_run_model",
    "log_training_run",
    "train_and_log",
]