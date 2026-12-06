"""Настройки проекта: пути, параметры S3-хранилища и схема признаков.

Секреты не хранятся в репозитории. Ключи доступа читаются из переменных
окружения ``AWS_ACCESS_KEY_ID`` и ``AWS_SECRET_ACCESS_KEY`` (стандартные имена
boto3, поэтому они подхватываются автоматически). Для локального запуска
допускается запасной вариант — gitignored-файл ``secretkeys.py`` с переменными
``KEY_ID`` и ``ACCESS_KEY`` (он используется в семинарском ноутбуке).
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Локальная копия датасета: используется, если S3 недоступен.
LOCAL_DATA_PATH = DATA_DIR / "train.csv"
DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
DEFAULT_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

# --- Схема данных -----------------------------------------------------------

TARGET_COLUMN = "price"
# Один листинг встречается в нескольких снапшотах, поэтому группируем по нему.
GROUP_COLUMN = "listing_id"

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN, GROUP_COLUMN]

# --- S3 ---------------------------------------------------------------------

DEFAULT_S3_ENDPOINT_URL = "https://storage.yandexcloud.net"
DEFAULT_S3_REGION = "ru-central1"
DEFAULT_S3_BUCKET = "mlops26-course-bucket"
DEFAULT_S3_KEY = "prepared/listings.csv"

ACCESS_KEY_ENV = "AWS_ACCESS_KEY_ID"
SECRET_KEY_ENV = "AWS_SECRET_ACCESS_KEY"


@dataclass(frozen=True)
class S3Settings:
    """Параметры доступа к S3-совместимому хранилищу."""

    endpoint_url: str
    region_name: str
    bucket: str
    key: str
    access_key_id: str | None
    secret_key: str | None

    @property
    def has_credentials(self) -> bool:
        return bool(self.access_key_id and self.secret_key)

    def describe(self) -> str:
        """Строка для логов: без самих ключей."""
        source = "переменные окружения" if self.has_credentials else "не найдены"
        return (
            f"endpoint={self.endpoint_url} region={self.region_name} "
            f"bucket={self.bucket} key={self.key} credentials={source}"
        )


def _load_local_secrets() -> tuple[str | None, str | None]:
    """Запасной источник ключей для локальных запусков: ``secretkeys.py``.

    Файл лежит в корне проекта, добавлен в .gitignore и содержит переменные
    ``KEY_ID`` и ``ACCESS_KEY`` (как в семинарском ноутбуке). Если файла нет,
    возвращаются ``None`` — тогда boto3 работает только с переменными окружения.
    """
    path = PROJECT_ROOT / "secretkeys.py"
    if not path.is_file():
        return None, None

    spec = importlib.util.spec_from_file_location("_local_secretkeys", path)
    if spec is None or spec.loader is None:  # pragma: no cover - защитная ветка
        return None, None

    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:  # noqa: BLE001 - битый файл не должен ронять импорт
        return None, None

    return (
        getattr(module, "KEY_ID", None),
        getattr(module, "ACCESS_KEY", None),
    )


def get_s3_settings(
    bucket: str | None = None,
    key: str | None = None,
    *,
    endpoint_url: str | None = None,
    region_name: str | None = None,
) -> S3Settings:
    """Собирает настройки S3: аргументы → переменные окружения → значения по умолчанию."""
    access_key_id = os.getenv(ACCESS_KEY_ENV)
    secret_key = os.getenv(SECRET_KEY_ENV)

    if not (access_key_id and secret_key):
        file_key_id, file_secret = _load_local_secrets()
        access_key_id = access_key_id or file_key_id
        secret_key = secret_key or file_secret

    return S3Settings(
        endpoint_url=endpoint_url
        or os.getenv("S3_ENDPOINT_URL", DEFAULT_S3_ENDPOINT_URL),
        region_name=region_name or os.getenv("S3_REGION", DEFAULT_S3_REGION),
        bucket=bucket or os.getenv("S3_BUCKET", DEFAULT_S3_BUCKET),
        key=key or os.getenv("S3_KEY", DEFAULT_S3_KEY),
        access_key_id=access_key_id,
        secret_key=secret_key,
    )
