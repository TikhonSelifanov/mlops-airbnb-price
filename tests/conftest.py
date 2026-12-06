"""Общие фикстуры тестов: синтетический датасет и обученный Pipeline.

Тесты не обращаются к S3 и не выполняют полное обучение: используется маленькая
синтетическая таблица с той же схемой колонок, что и реальные данные.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from airbnb_price.config import FEATURE_COLUMNS, TARGET_COLUMN
from airbnb_price.model import train_model

NEIGHBOURHOODS = ["Westminster", "Camden", "Hackney"]
PROPERTY_TYPES = ["Entire rental unit", "Private room in home"]
ROOM_TYPES = ["Entire home/apt", "Private room"]


@pytest.fixture(scope="session")
def synthetic_frame() -> pd.DataFrame:
    """Небольшая синтетическая выборка с той же схемой, что и listings.csv."""
    rng = np.random.default_rng(42)
    n_rows = 240
    n_listings = 80

    listing_ids = np.repeat(np.arange(n_listings), n_rows // n_listings)
    neighbourhood = rng.choice(NEIGHBOURHOODS, size=n_rows)
    room_type = rng.choice(ROOM_TYPES, size=n_rows)
    accommodates = rng.integers(1, 7, size=n_rows)

    base_price = (
        60
        + 25 * accommodates
        + np.where(neighbourhood == "Westminster", 80, 0)
        + np.where(room_type == "Entire home/apt", 70, 0)
    )
    price = base_price + rng.normal(0, 15, size=n_rows)

    frame = pd.DataFrame(
        {
            "listing_id": listing_ids,
            "snapshot_date": "2026-03-21",
            "latitude": 51.5 + rng.normal(0, 0.03, size=n_rows),
            "longitude": -0.13 + rng.normal(0, 0.05, size=n_rows),
            "accommodates": accommodates,
            "bathrooms": rng.choice([1.0, 1.5, 2.0, np.nan], size=n_rows),
            "bedrooms": rng.choice([1.0, 2.0, 3.0, np.nan], size=n_rows),
            "beds": rng.choice([1.0, 2.0, 3.0, np.nan], size=n_rows),
            "minimum_nights": rng.choice([1.0, 2.0, 3.0, 30.0], size=n_rows),
            "neighbourhood_cleansed": neighbourhood,
            "property_type": rng.choice(PROPERTY_TYPES, size=n_rows),
            "room_type": room_type,
            "price": np.round(np.clip(price, 20, None), 2),
        }
    )
    return frame[["listing_id", "snapshot_date", *FEATURE_COLUMNS, TARGET_COLUMN]]


@pytest.fixture(scope="session")
def fitted_pipeline(synthetic_frame: pd.DataFrame):
    """Pipeline, обученный на синтетических данных (один раз на сессию)."""
    return train_model(synthetic_frame)


@pytest.fixture
def sample_listing() -> dict:
    """Один объект в формате запроса к API."""
    return {
        "latitude": 51.5111,
        "longitude": -0.1983,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 4.0,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
    }
