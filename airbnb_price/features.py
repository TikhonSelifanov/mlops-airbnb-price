"""Построение sklearn Pipeline: предобработка + модель.

Все обучаемые преобразования (медианы импутера, масштабы, one-hot словарь)
настраиваются внутри Pipeline только на тренировочной выборке, поэтому утечки
данных из теста нет.

ColumnTransformer здесь нужен: признаки разнотипные. Числовые колонки
заполняются медианой и масштабируются, категориальные — заполняются модой и
кодируются OneHotEncoder с ``handle_unknown="ignore"`` (API не падает на
невиданной категории). Пропуски в ``bedrooms``/``beds``/``bathrooms``
заполняются медианой именно тренировочной части.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

DEFAULT_RANDOM_STATE = 42


def build_preprocessor() -> ColumnTransformer:
    """ColumnTransformer для числовых и категориальных признаков."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    min_frequency=5,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_estimator(
    learning_rate: float = 0.05,
    max_iter: int = 500,
    max_leaf_nodes: int = 31,
    min_samples_leaf: int = 20,
    l2_regularization: float = 1.0,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> HistGradientBoostingRegressor:
    """Регрессор для предсказания цены."""
    return HistGradientBoostingRegressor(
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=random_state,
    )


def build_pipeline(
    *,
    learning_rate: float = 0.05,
    max_iter: int = 500,
    max_leaf_nodes: int = 31,
    min_samples_leaf: int = 20,
    l2_regularization: float = 1.0,
    random_state: int = DEFAULT_RANDOM_STATE,
    log_target: bool = True,
) -> TransformedTargetRegressor:
    """Собирает готовый к обучению Pipeline: предобработка + модель.

    Цена имеет сильный правый хвост (skew ≈ 27), поэтому по умолчанию модель
    обучается на ``log1p(price)``, а предсказания возвращаются в исходной шкале
    (``expm1``). Обе функции — ``FunctionTransformer`` внутри
    ``TransformedTargetRegressor``, то есть входят в тот же сериализуемый объект.
    """
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                build_estimator(
                    learning_rate=learning_rate,
                    max_iter=max_iter,
                    max_leaf_nodes=max_leaf_nodes,
                    min_samples_leaf=min_samples_leaf,
                    l2_regularization=l2_regularization,
                    random_state=random_state,
                ),
            ),
        ]
    )
    if not log_target:
        return TransformedTargetRegressor(regressor=pipeline)

    import numpy as np

    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )
