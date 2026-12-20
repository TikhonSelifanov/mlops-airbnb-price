"""Тесты логирования в MLflow: локальная SQLite-база во временном каталоге.

Тесты не обращаются к S3 и не читают ``mlflow.db`` проекта: у каждого —
свой временный каталог, поэтому результаты прогона не смешиваются с настоящими
экспериментами.
"""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from airbnb_price import tracking
from airbnb_price.config import FEATURE_COLUMNS
from airbnb_price.model import evaluate, predict, split_train_test, train_model


@pytest.fixture
def tracking_env(tmp_path, monkeypatch):
    """Изолированное MLflow-хранилище: база и артефакты во временном каталоге."""
    # Переменная окружения имеет приоритет над путём по умолчанию, поэтому
    # убираем её, чтобы тест не унаследовал чужой tracking URI.
    monkeypatch.delenv(tracking.TRACKING_URI_ENV, raising=False)
    db_path = tmp_path / "mlflow.db"
    artifact_path = tmp_path / "mlartifacts"
    uri = tracking.init_mlflow(
        "test-experiment", db_path=db_path, artifact_path=artifact_path
    )
    yield {"db_path": db_path, "artifact_path": artifact_path, "uri": uri}
    mlflow.end_run()


@pytest.fixture
def train_test_frames(synthetic_frame):
    """Пара train/test, полученная тем же групповым разбиением, что в обучении."""
    return split_train_test(synthetic_frame, test_size=0.25, random_state=7)


def _log_small_run(synthetic_frame, *, run_name, max_iter=20, **kwargs):
    """Логирует короткий запуск на синтетических данных."""
    train_frame, test_frame = split_train_test(synthetic_frame, test_size=0.25, random_state=7)
    model = train_model(train_frame, model_params={"max_iter": max_iter, "random_state": 42})
    metrics = evaluate(model, test_frame)
    run_id = tracking.log_training_run(
        model,
        metrics,
        params={"max_iter": max_iter, "random_state": 42},
        run_name=run_name,
        test_frame=test_frame,
        **kwargs,
    )
    return run_id, model, metrics, test_frame


def test_get_tracking_uri_prefers_explicit_argument(tmp_path):
    explicit = f"sqlite:///{(tmp_path / 'explicit.db').as_posix()}"
    assert tracking.get_tracking_uri(tmp_path / "other.db", explicit) == explicit


def test_get_tracking_uri_reads_environment_when_no_path(tmp_path, monkeypatch):
    monkeypatch.setenv(tracking.TRACKING_URI_ENV, "sqlite:///custom.db")
    assert tracking.get_tracking_uri() == "sqlite:///custom.db"


def test_get_tracking_uri_prefers_explicit_db_path(tmp_path, monkeypatch):
    """Явный путь важнее переменной: set_tracking_uri сам пишет её в окружение,
    иначе второй вызов с другим db_path молча остался бы на старом хранилище."""
    monkeypatch.setenv(tracking.TRACKING_URI_ENV, "sqlite:///" + (tmp_path / "stale.db").as_posix())
    uri = tracking.get_tracking_uri(tmp_path / "fresh.db")
    assert uri.endswith("fresh.db")
    assert "stale" not in uri


def test_get_tracking_uri_falls_back_to_local_sqlite(monkeypatch):
    monkeypatch.delenv(tracking.TRACKING_URI_ENV, raising=False)
    uri = tracking.get_tracking_uri()
    assert uri.startswith("sqlite:///")
    assert uri.endswith("mlflow.db")


def test_init_mlflow_creates_database_and_experiment(tracking_env):
    assert tracking_env["db_path"].is_file()
    experiment = mlflow.get_experiment_by_name("test-experiment")
    assert experiment is not None
    assert experiment.artifact_location.startswith("file:")


def test_init_mlflow_is_idempotent(tracking_env, tmp_path):
    """Повторная инициализация не создаёт второй эксперимент и не теряет артефакты."""
    first = mlflow.get_experiment_by_name("test-experiment")
    tracking.init_mlflow(
        "test-experiment",
        db_path=tracking_env["db_path"],
        artifact_path=tmp_path / "another-location",
    )
    second = mlflow.get_experiment_by_name("test-experiment")
    assert first.experiment_id == second.experiment_id
    assert first.artifact_location == second.artifact_location


def test_log_run_stores_params_and_metrics(tracking_env, synthetic_frame):
    run_id, _, metrics, _ = _log_small_run(synthetic_frame, run_name="params")

    data = mlflow.MlflowClient().get_run(run_id).data
    assert data.params["max_iter"] == "20"
    assert set(data.metrics) == set(metrics.as_dict())
    assert data.metrics["mae"] == pytest.approx(metrics.mae)


def test_log_run_keeps_tags(tracking_env, synthetic_frame):
    run_id, *_ = _log_small_run(
        synthetic_frame, run_name="tagged", tags={"series": "hw2", "note": "проверка"}
    )
    tags = mlflow.MlflowClient().get_run(run_id).data.tags
    assert tags["series"] == "hw2"
    assert tags["note"] == "проверка"


def test_log_run_saves_model_artifact(tracking_env, synthetic_frame):
    run_id, *_ = _log_small_run(synthetic_frame, run_name="artifact")
    artifacts = [item.path for item in mlflow.MlflowClient().list_artifacts(run_id, "model")]
    assert "model/MLmodel" in artifacts
    assert "model/model.pkl" in artifacts


def test_log_run_without_model_skips_artifact(tracking_env, synthetic_frame):
    run_id, *_ = _log_small_run(synthetic_frame, run_name="no-model", log_model=False)
    assert mlflow.MlflowClient().list_artifacts(run_id, "model") == []


def test_log_run_saves_model_pkl_when_requested(tracking_env, synthetic_frame, tmp_path):
    model_path = tmp_path / "pickle" / "model.pkl"
    run_id, *_ = _log_small_run(synthetic_frame, run_name="pickle", model_path=model_path)
    assert model_path.is_file()
    artifacts = [item.path for item in mlflow.MlflowClient().list_artifacts(run_id, "pickle")]
    assert "pickle/model.pkl" in artifacts


def test_loaded_model_reproduces_predictions(tracking_env, synthetic_frame):
    """Модель из артефактов рана даёт те же предсказания, что обученная в памяти."""
    run_id, model, _, test_frame = _log_small_run(synthetic_frame, run_name="restore")
    restored = tracking.load_run_model(run_id)
    np.testing.assert_allclose(
        predict(restored, test_frame), predict(model, test_frame), rtol=1e-9
    )


def test_compare_runs_returns_table_sorted_by_mae(tracking_env, synthetic_frame):
    _log_small_run(synthetic_frame, run_name="weak", max_iter=3)
    _log_small_run(synthetic_frame, run_name="strong", max_iter=120)

    table = tracking.compare_runs("test-experiment")

    assert list(table.columns[:3]) == ["run_id", "run_name", "status"]
    assert {"mae", "mdape", "r2"}.issubset(table.columns)
    assert len(table) == 2
    assert table["mae"].is_monotonic_increasing
    assert set(table["run_name"]) == {"weak", "strong"}
    assert set(table["status"]) == {"FINISHED"}


def test_compare_runs_selects_requested_columns(tracking_env, synthetic_frame):
    _log_small_run(synthetic_frame, run_name="columns")
    table = tracking.compare_runs("test-experiment", metrics=["mae"], params=["max_iter"])
    assert "mae" in table.columns
    assert "rmse" not in table.columns
    assert "max_iter" in table.columns
    assert "learning_rate" not in table.columns


def test_compare_runs_returns_empty_frame_for_unknown_experiment(tracking_env):
    table = tracking.compare_runs("no-such-experiment")
    assert isinstance(table, pd.DataFrame)
    assert table.empty


def test_train_and_log_uses_group_split(tracking_env, synthetic_frame, tmp_path):
    """train_and_log логирует параметры разбиения и не пересекает train/test."""
    run_id = tracking.train_and_log(
        synthetic_frame,
        model_params={"max_iter": 20},
        run_name="full",
        test_size=0.25,
        random_state=7,
        db_path=tracking_env["db_path"],
        artifact_path=tmp_path / "artifacts",
    )

    params = mlflow.MlflowClient().get_run(run_id).data.params
    assert params["split"] == "group(listing_id)"
    assert params["test_size"] == "0.25"
    assert int(params["n_train"]) + int(params["n_test"]) == len(synthetic_frame)


def test_log_run_accepts_missing_test_frame(tracking_env, synthetic_frame):
    """Без тестовой выборки схема не выводится, но ран и метрики сохраняются."""
    model = train_model(synthetic_frame, model_params={"max_iter": 10})
    metrics = evaluate(model, synthetic_frame.head(40))
    run_id = tracking.log_training_run(
        model, metrics, params={"max_iter": 10}, run_name="no-signature"
    )
    assert mlflow.MlflowClient().get_run(run_id).data.metrics["mae"] > 0


def test_feature_columns_untouched_by_logging(tracking_env, synthetic_frame):
    """Логирование не меняет исходный DataFrame (иначе испортился бы вызов ниже)."""
    original = synthetic_frame[FEATURE_COLUMNS].copy()
    _log_small_run(synthetic_frame, run_name="dtypes")
    pd.testing.assert_frame_equal(synthetic_frame[FEATURE_COLUMNS], original)