"""Тесты Pipeline: преобразования, предсказания, сохранение и загрузка."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from airbnb_price.config import FEATURE_COLUMNS, NUMERIC_FEATURES, TARGET_COLUMN
from airbnb_price.features import build_pipeline, build_preprocessor
from airbnb_price.model import (
    compute_metrics,
    evaluate,
    load_model,
    predict,
    save_model,
    split_train_test,
    train_model,
)


def test_preprocessor_output_is_numeric_matrix(synthetic_frame):
    """ColumnTransformer возвращает числовую матрицу без пропусков."""
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(synthetic_frame[FEATURE_COLUMNS])

    assert transformed.shape[0] == len(synthetic_frame)
    assert transformed.shape[1] > len(NUMERIC_FEATURES)
    assert np.isfinite(transformed).all()


def test_imputer_learns_train_medians_only(synthetic_frame):
    """Медианы импутера совпадают с медианами переданных (тренировочных) данных."""
    preprocessor = build_preprocessor()
    subset = synthetic_frame.iloc[:120]
    preprocessor.fit(subset[FEATURE_COLUMNS])

    imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    expected = subset[NUMERIC_FEATURES].median().to_numpy()
    np.testing.assert_allclose(imputer.statistics_, expected)


def test_predictions_count_matches_rows(fitted_pipeline, synthetic_frame):
    """Число предсказаний равно числу строк."""
    predictions = predict(fitted_pipeline, synthetic_frame)
    assert predictions.shape == (len(synthetic_frame),)


def test_predictions_are_positive_and_finite(fitted_pipeline, synthetic_frame):
    predictions = predict(fitted_pipeline, synthetic_frame)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_pipeline_handles_missing_optional_fields(fitted_pipeline):
    """Пропуски в bathrooms/bedrooms/beds/minimum_nights заполняет импутер."""
    frame = pd.DataFrame(
        [
            {
                "latitude": 51.51,
                "longitude": -0.13,
                "accommodates": 3,
                "bathrooms": np.nan,
                "bedrooms": np.nan,
                "beds": np.nan,
                "minimum_nights": np.nan,
                "neighbourhood_cleansed": "Camden",
                "property_type": "Entire rental unit",
                "room_type": "Entire home/apt",
            }
        ]
    )
    predictions = predict(fitted_pipeline, frame)
    assert predictions.shape == (1,)
    assert np.isfinite(predictions[0])


def test_pipeline_handles_unseen_categories(fitted_pipeline, sample_listing):
    """Незнакомая категория не ломает инференс (handle_unknown='ignore')."""
    frame = pd.DataFrame([{**sample_listing, "neighbourhood_cleansed": "Atlantis"}])
    predictions = predict(fitted_pipeline, frame)
    assert np.isfinite(predictions[0])


def test_model_learns_signal(synthetic_frame, fitted_pipeline):
    """Модель на синтетике (где сигнал заложен явно) лучше константного прогноза."""
    metrics = evaluate(fitted_pipeline, synthetic_frame)
    assert metrics.r2 > 0.5
    assert metrics.mae > 0


def test_save_and_load_model_roundtrip(fitted_pipeline, synthetic_frame, tmp_path):
    """Сохранение/загрузка pickle даёт идентичные предсказания."""
    path = save_model(fitted_pipeline, tmp_path / "nested" / "model.pkl")
    assert path.is_file()

    restored = load_model(path)
    np.testing.assert_array_equal(
        predict(fitted_pipeline, synthetic_frame),
        predict(restored, synthetic_frame),
    )


def test_saved_artifact_is_plain_pickle(fitted_pipeline, tmp_path):
    """Файл читается стандартным pickle (без sklearn-специфичных обёрток)."""
    path = save_model(fitted_pipeline, tmp_path / "model.pkl")
    with path.open("rb") as handle:
        loaded = pickle.load(handle)
    assert hasattr(loaded, "predict")


def test_load_model_raises_for_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Сначала запустите обучение"):
        load_model(tmp_path / "absent.pkl")


def test_clone_and_refit_is_deterministic(synthetic_frame):
    """Повторное обучение с тем же random_state даёт те же предсказания."""
    first = train_model(synthetic_frame)
    second = train_model(synthetic_frame)
    np.testing.assert_allclose(
        predict(first, synthetic_frame), predict(second, synthetic_frame)
    )


def test_split_train_test_has_no_group_overlap(synthetic_frame):
    """Групповое разбиение не пересекает листинги между train и test."""
    train_frame, test_frame = split_train_test(synthetic_frame, test_size=0.25)
    assert len(train_frame) + len(test_frame) == len(synthetic_frame)
    assert not set(train_frame["listing_id"]) & set(test_frame["listing_id"])


def test_random_split_does_overlap_groups(synthetic_frame):
    """Случайное разбиение (для сравнения) действительно перемешивает листинги."""
    train_frame, test_frame = split_train_test(
        synthetic_frame, test_size=0.25, group_aware=False
    )
    assert set(train_frame["listing_id"]) & set(test_frame["listing_id"])


def test_compute_metrics_perfect_prediction():
    y_true = np.array([100.0, 200.0, 300.0])
    metrics = compute_metrics(y_true, y_true)
    assert metrics.mae == 0
    assert metrics.rmse == 0
    assert metrics.r2 == 1.0
    assert metrics.mdape == 0


def test_build_pipeline_returns_fresh_instances():
    """clone() не падает: все параметры соответствуют контракту sklearn."""
    pipeline = build_pipeline()
    cloned = clone(pipeline)
    assert cloned is not pipeline


def test_pipeline_requires_all_feature_columns(fitted_pipeline, synthetic_frame):
    """Без обязательного признака инференс падает явной ошибкой, а не молча."""
    broken = synthetic_frame[FEATURE_COLUMNS].iloc[:1].drop(columns=["room_type"])
    with pytest.raises((KeyError, ValueError)):
        predict(fitted_pipeline, broken)
