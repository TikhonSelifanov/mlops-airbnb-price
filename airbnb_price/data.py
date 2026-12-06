"""Чтение датасета из S3-совместимого хранилища с запасным локальным файлом.

Ручное скачивание CSV не требуется: данные читаются напрямую из бакета через
boto3. Локальная копия нужна только как fallback, когда S3 недоступен.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Iterable

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError

from .config import (
    REQUIRED_COLUMNS,
    S3Settings,
    get_s3_settings,
)

logger = logging.getLogger(__name__)

#: Ошибки доступа и сети, при которых имеет смысл перейти на локальную копию.
#: ``NoCredentialsError`` и ``EndpointConnectionError`` — наследники BotoCoreError.
S3_UNAVAILABLE_ERRORS = (BotoCoreError, ClientError, OSError)


def make_s3_client(settings: S3Settings):
    """Создаёт клиент boto3, настроенный на S3-совместимый endpoint."""
    return boto3.client(
        "s3",
        endpoint_url=settings.endpoint_url,
        region_name=settings.region_name,
        aws_access_key_id=settings.access_key_id,
        aws_secret_access_key=settings.secret_key,
    )


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """Разбирает ``s3://bucket/key`` на пару (bucket, key)."""
    if not uri.startswith("s3://"):
        raise ValueError(f"Ожидался URI вида s3://bucket/key, получено: {uri!r}")
    bucket, _, key = uri[len("s3://") :].partition("/")
    if not bucket or not key:
        raise ValueError(f"В URI нет bucket или key: {uri!r}")
    return bucket, key


def read_s3_csv(bucket: str, key: str, settings: S3Settings | None = None) -> pd.DataFrame:
    """Читает CSV-объект из S3 и возвращает DataFrame.

    Args:
        bucket: имя бакета, например ``mlops26-course-bucket``.
        key: полный ключ объекта, например ``prepared/listings.csv``.
        settings: настройки доступа; по умолчанию берутся из окружения.

    Raises:
        ClientError: объект не найден или нет прав доступа.
        BotoCoreError: ошибка сети/конфигурации клиента.
    """
    settings = settings or get_s3_settings(bucket=bucket, key=key)
    client = make_s3_client(settings)
    response = client.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])


def read_data(
    bucket: str | None = None,
    key: str | None = None,
    local_path: str | Path | None = None,
    *,
    settings: S3Settings | None = None,
    s3_uri: str | None = None,
) -> pd.DataFrame:
    """Пытается прочитать данные из S3, при сбое доступа или сети — локальную копию.

    Args:
        bucket: имя бакета.
        key: ключ объекта.
        local_path: путь к локальному CSV, используемому как fallback.
        settings: явные настройки S3.
        s3_uri: альтернатива паре bucket/key — ``s3://bucket/key``.

    Raises:
        BotoCoreError, ClientError, OSError: исходная ошибка S3, если
            ``local_path`` не передан.
        FileNotFoundError: локальный fallback-файл отсутствует.
        pandas.errors.ParserError: CSV повреждён (ошибки формата не скрываются).
    """
    if s3_uri is not None:
        bucket, key = parse_s3_uri(s3_uri)

    settings = settings or get_s3_settings(bucket=bucket, key=key)
    try:
        frame = read_s3_csv(settings.bucket, settings.key, settings=settings)
        logger.info(
            "Данные прочитаны из S3: s3://%s/%s (%d строк)",
            settings.bucket,
            settings.key,
            len(frame),
        )
        return frame
    except S3_UNAVAILABLE_ERRORS as error:
        if local_path is None:
            raise
        print(
            f"S3 недоступен ({type(error).__name__}: {error}). "
            f"Переключаюсь на локальный файл: {local_path}"
        )
        logger.warning("S3 недоступен, читаю локальную копию %s", local_path)
        return pd.read_csv(local_path)


def validate_schema(
    frame: pd.DataFrame,
    required: Iterable[str] = REQUIRED_COLUMNS,
) -> pd.DataFrame:
    """Проверяет наличие обязательных колонок и возвращает копию с приведёнными типами.

    Raises:
        ValueError: в таблице нет обязательных колонок.
    """
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            "В датасете отсутствуют обязательные колонки: " + ", ".join(missing)
        )
    frame = frame.copy()
    if "snapshot_date" in frame.columns:
        frame["snapshot_date"] = pd.to_datetime(frame["snapshot_date"], errors="coerce")
    return frame


def load_dataset(
    *,
    s3_uri: str | None = None,
    bucket: str | None = None,
    key: str | None = None,
    local_path: str | Path | None = None,
) -> pd.DataFrame:
    """Загружает и валидирует датасет (обёртка над :func:`read_data`)."""
    frame = read_data(bucket=bucket, key=key, local_path=local_path, s3_uri=s3_uri)
    return validate_schema(frame)


def dataframe_from_bytes(payload: bytes) -> pd.DataFrame:
    """Читает CSV из байтов — удобно для API и тестов."""
    return pd.read_csv(io.BytesIO(payload))
