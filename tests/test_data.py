"""Тесты чтения и подготовки данных (без S3)."""

from __future__ import annotations

import io

import pandas as pd
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from airbnb_price.config import FEATURE_COLUMNS, REQUIRED_COLUMNS
from airbnb_price.data import (
    dataframe_from_bytes,
    load_dataset,
    parse_s3_uri,
    read_data,
    validate_schema,
)


class _FakeBody:
    """Имитация StreamingBody из ответа boto3 (pandas вызывает read(size))."""

    def __init__(self, payload: bytes) -> None:
        self._buffer = io.BytesIO(payload)

    def read(self, size: int = -1) -> bytes:
        return self._buffer.read(size)

    def close(self) -> None:
        self._buffer.close()


class _FakeS3Client:
    """Минимальная замена boto3-клиента для тестов без сети."""

    def __init__(self, payload: bytes | Exception) -> None:
        self._payload = payload
        self.calls: list[tuple[str, str]] = []

    def get_object(self, Bucket: str, Key: str) -> dict:  # noqa: N803 - имена как в boto3
        self.calls.append((Bucket, Key))
        if isinstance(self._payload, Exception):
            raise self._payload
        return {"Body": _FakeBody(self._payload)}


def test_parse_s3_uri():
    assert parse_s3_uri("s3://bucket/path/to/file.csv") == ("bucket", "path/to/file.csv")


@pytest.mark.parametrize("bad_uri", ["bucket/key.csv", "s3://bucket", "s3:///key.csv"])
def test_parse_s3_uri_rejects_invalid(bad_uri: str):
    with pytest.raises(ValueError):
        parse_s3_uri(bad_uri)


def test_read_data_reads_from_s3_via_client(monkeypatch, synthetic_frame):
    """Успешное чтение: клиент возвращает CSV, локальный файл не используется."""
    payload = synthetic_frame.to_csv(index=False).encode("utf-8")
    fake_client = _FakeS3Client(payload)
    monkeypatch.setattr("airbnb_price.data.make_s3_client", lambda settings: fake_client)

    frame = read_data(bucket="test-bucket", key="prepared/listings.csv")

    assert fake_client.calls == [("test-bucket", "prepared/listings.csv")]
    assert frame.shape == synthetic_frame.shape
    assert list(frame.columns) == list(synthetic_frame.columns)


def test_read_data_falls_back_to_local_file(monkeypatch, synthetic_frame, tmp_path, capsys):
    """Сбой доступа к S3 → читается локальная копия, сообщение видно в выводе."""
    error = ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "GetObject")
    monkeypatch.setattr("airbnb_price.data.make_s3_client", lambda settings: _FakeS3Client(error))

    local_csv = tmp_path / "train.csv"
    synthetic_frame.to_csv(local_csv, index=False)

    frame = read_data(bucket="bucket", key="missing.csv", local_path=local_csv)

    assert frame.shape == synthetic_frame.shape
    captured = capsys.readouterr().out
    assert "ClientError" in captured
    assert str(local_csv) in captured


def test_read_data_reraises_when_no_local_path(monkeypatch):
    """Без local_path исходная ошибка S3 пробрасывается дальше."""
    error = EndpointConnectionError(endpoint_url="https://example.invalid")
    monkeypatch.setattr("airbnb_price.data.make_s3_client", lambda settings: _FakeS3Client(error))

    with pytest.raises(EndpointConnectionError):
        read_data(bucket="bucket", key="key.csv")


def test_read_data_raises_file_not_found_for_missing_local_copy(monkeypatch, tmp_path):
    """Нет S3 и нет локального файла → FileNotFoundError."""
    error = ClientError({"Error": {"Code": "403", "Message": "Forbidden"}}, "GetObject")
    monkeypatch.setattr("airbnb_price.data.make_s3_client", lambda settings: _FakeS3Client(error))

    with pytest.raises(FileNotFoundError):
        read_data(bucket="bucket", key="key.csv", local_path=tmp_path / "absent.csv")


def test_validate_schema_keeps_required_columns(synthetic_frame):
    validated = validate_schema(synthetic_frame)
    for column in REQUIRED_COLUMNS:
        assert column in validated.columns


def test_validate_schema_raises_on_missing_columns(synthetic_frame):
    broken = synthetic_frame.drop(columns=["room_type"])
    with pytest.raises(ValueError, match="room_type"):
        validate_schema(broken)


def test_load_dataset_uses_injected_client(monkeypatch, synthetic_frame):
    payload = synthetic_frame.to_csv(index=False).encode("utf-8")
    monkeypatch.setattr("airbnb_price.data.make_s3_client", lambda settings: _FakeS3Client(payload))

    frame = load_dataset(bucket="bucket", key="prepared/listings.csv")

    assert len(frame) == len(synthetic_frame)
    assert set(FEATURE_COLUMNS).issubset(frame.columns)


def test_dataframe_from_bytes_parses_csv(synthetic_frame):
    payload = synthetic_frame.head(5).to_csv(index=False).encode("utf-8")
    frame = dataframe_from_bytes(payload)
    assert len(frame) == 5


def test_dataframe_from_bytes_raises_on_broken_csv():
    with pytest.raises(pd.errors.ParserError):
        dataframe_from_bytes(b'"a","b"\n1,2,3,4,5,6\n"unclosed')
