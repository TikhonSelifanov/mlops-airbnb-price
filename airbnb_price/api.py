"""FastAPI-приложение: инференс обученного Pipeline без обучения.

Модель загружается один раз при старте из Docker volume (``model.pkl``,
созданный сервисом ``train``). Приложение не ходит в S3 и ничего не обучает.

Запуск локально:
    uvicorn airbnb_price.api:app --reload
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, AsyncIterator

import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from .config import (
    CATEGORICAL_FEATURES,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
)
from .model import load_metadata, load_model

logger = logging.getLogger("airbnb_price.api")

MODEL_PATH_ENV = "MODEL_PATH"
METADATA_PATH_ENV = "METADATA_PATH"

# В новых версиях Starlette константа переименована; держим совместимость с обеими.
if hasattr(status, "HTTP_422_UNPROCESSABLE_CONTENT"):
    HTTP_422 = status.HTTP_422_UNPROCESSABLE_CONTENT
else:  # pragma: no cover - старые версии Starlette
    HTTP_422 = status.HTTP_422_UNPROCESSABLE_ENTITY


def resolve_model_path() -> Path:
    """Путь к ``model.pkl``: переменная окружения или значение по умолчанию."""
    return Path(os.getenv(MODEL_PATH_ENV, str(DEFAULT_MODEL_PATH)))


def resolve_metadata_path() -> Path:
    """Путь к JSON с метаданными обучения."""
    return Path(os.getenv(METADATA_PATH_ENV, str(DEFAULT_METADATA_PATH)))


class ListingFeatures(BaseModel):
    """Признаки одного объявления Airbnb (те же поля, что при обучении)."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "latitude": 51.5111,
                "longitude": -0.1983,
                "accommodates": 2,
                "bathrooms": 1.0,
                "bedrooms": 1.0,
                "beds": 1.0,
                "minimum_nights": 4.0,
                "neighbourhood_cleansed": "Kensington and Chelsea",
                "property_type": "Entire rental unit",
                "room_type": "Entire home/apt",
            }
        }
    )

    latitude: Annotated[float, Field(ge=-90, le=90, description="Широта")]
    longitude: Annotated[float, Field(ge=-180, le=180, description="Долгота")]
    accommodates: Annotated[int, Field(ge=1, le=50, description="Сколько гостей вмещает")]
    bathrooms: Annotated[float | None, Field(default=None, ge=0, le=50)] = None
    bedrooms: Annotated[float | None, Field(default=None, ge=0, le=50)] = None
    beds: Annotated[float | None, Field(default=None, ge=0, le=50)] = None
    minimum_nights: Annotated[float | None, Field(default=None, ge=0, le=3650)] = None
    neighbourhood_cleansed: str = Field(description="Район Лондона")
    property_type: str = Field(description="Тип жилья")
    room_type: str = Field(description="Тип комнаты")

    def to_frame(self) -> pd.DataFrame:
        """Преобразует объект в DataFrame с колонками в порядке обучения."""
        return pd.DataFrame([self.model_dump()])[FEATURE_COLUMNS]


class PredictionResponse(BaseModel):
    """Ответ с предсказанной ценой за ночь."""

    predicted_price: float = Field(description="Предсказанная цена за ночь, £")
    currency: str = "GBP"


class BatchPredictionResponse(BaseModel):
    """Ответ для пакетного запроса."""

    predictions: list[float]
    count: int
    currency: str = "GBP"


class HealthResponse(BaseModel):
    """Состояние сервиса и загруженной модели."""

    status: str
    model_path: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    """Информация об обученной модели."""

    model_path: str
    model_type: str
    features: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    metadata: dict[str, Any]


def load_model_or_raise(path: Path) -> Any:
    """Загружает Pipeline; при отсутствии файла сообщает понятную ошибку."""
    try:
        model = load_model(path)
    except FileNotFoundError as error:
        logger.error("%s", error)
        raise
    logger.info("Модель загружена из %s", path)
    return model


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Загружает модель при старте приложения (без обучения)."""
    model_path = resolve_model_path()
    app.state.model = load_model_or_raise(model_path)
    app.state.model_path = model_path
    app.state.metadata = load_metadata(resolve_metadata_path())
    yield
    app.state.model = None


app = FastAPI(
    title="Airbnb Price Prediction API",
    description=(
        "Инференс sklearn Pipeline, обученного на данных Inside Airbnb (Лондон). "
        "Модель загружается из общего Docker volume при старте."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


def _predict_frame(frame: pd.DataFrame) -> list[float]:
    """Внутренний вызов модели с обработкой ошибок инференса."""
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Модель не загружена. Сначала выполните обучение (сервис train).",
        )
    try:
        predictions = model.predict(frame[FEATURE_COLUMNS])
    except Exception as error:  # noqa: BLE001 - 500 с текстом причины
        logger.exception("Ошибка инференса")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка инференса: {error}",
        ) from error
    return [float(value) for value in predictions]


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    """Проверка живости сервиса и наличия модели в памяти."""
    model = getattr(app.state, "model", None)
    return HealthResponse(
        status="ok" if model is not None else "degraded",
        model_path=str(getattr(app.state, "model_path", resolve_model_path())),
        model_loaded=model is not None,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["service"])
def model_info() -> ModelInfoResponse:
    """Тип модели, список признаков и метрики обучения из metadata.json."""
    model = getattr(app.state, "model", None)
    return ModelInfoResponse(
        model_path=str(getattr(app.state, "model_path", resolve_model_path())),
        model_type=type(model).__name__ if model is not None else "not loaded",
        features=FEATURE_COLUMNS,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        metadata=getattr(app.state, "metadata", {}) or {},
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["prediction"],
    summary="Предсказать цену одного объявления",
)
def predict(listing: ListingFeatures) -> PredictionResponse:
    """Принимает JSON с признаками объявления и возвращает цену за ночь."""
    price = _predict_frame(listing.to_frame())[0]
    return PredictionResponse(predicted_price=round(price, 2))


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["prediction"],
    summary="Предсказать цену для списка объявлений",
)
def predict_batch(listings: list[ListingFeatures]) -> BatchPredictionResponse:
    """Пакетный инференс: список объявлений → список цен."""
    if not listings:
        raise HTTPException(
            status_code=HTTP_422,
            detail="Список объявлений пуст.",
        )
    frame = pd.concat([item.to_frame() for item in listings], ignore_index=True)
    prices = [round(value, 2) for value in _predict_frame(frame)]
    return BatchPredictionResponse(predictions=prices, count=len(prices))
