"""Тесты API через FastAPI TestClient (без Docker и без S3)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from airbnb_price import api as api_module
from airbnb_price.model import save_model


@pytest.fixture
def client(fitted_pipeline, tmp_path, monkeypatch):
    """TestClient с моделью, сохранённой во временный файл."""
    model_path = save_model(fitted_pipeline, tmp_path / "model.pkl")
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("METADATA_PATH", str(tmp_path / "metadata.json"))
    with TestClient(api_module.app) as test_client:
        yield test_client


def test_health_reports_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True


def test_model_info_lists_features(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    payload = response.json()
    assert "latitude" in payload["features"]
    assert "room_type" in payload["categorical_features"]
    assert payload["model_type"] == "TransformedTargetRegressor"


def test_predict_returns_price(client, sample_listing):
    response = client.post("/predict", json=sample_listing)
    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {"predicted_price", "currency"}
    assert isinstance(payload["predicted_price"], float)
    assert payload["predicted_price"] > 0
    assert payload["currency"] == "GBP"


def test_predict_is_deterministic(client, sample_listing):
    first = client.post("/predict", json=sample_listing).json()["predicted_price"]
    second = client.post("/predict", json=sample_listing).json()["predicted_price"]
    assert first == second


def test_predict_different_inputs_differ(client, sample_listing):
    cheap = client.post("/predict", json=sample_listing).json()["predicted_price"]
    expensive = client.post(
        "/predict", json={**sample_listing, "accommodates": 8, "bedrooms": 4, "beds": 5}
    ).json()["predicted_price"]
    assert expensive > cheap


def test_predict_accepts_missing_optional_fields(client, sample_listing):
    payload = {
        key: value
        for key, value in sample_listing.items()
        if key not in {"bathrooms", "bedrooms", "beds", "minimum_nights"}
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200


def test_predict_rejects_invalid_values(client, sample_listing):
    response = client.post("/predict", json={**sample_listing, "accommodates": 0})
    assert response.status_code == 422


def test_predict_rejects_missing_required_field(client, sample_listing):
    payload = {k: v for k, v in sample_listing.items() if k != "room_type"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_handles_unseen_category(client, sample_listing):
    response = client.post(
        "/predict", json={**sample_listing, "neighbourhood_cleansed": "Atlantis"}
    )
    assert response.status_code == 200


def test_batch_predict_returns_one_price_per_listing(client, sample_listing):
    listings = [sample_listing, {**sample_listing, "room_type": "Private room"}]
    response = client.post("/predict/batch", json=listings)
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 2
    assert len(payload["predictions"]) == 2


def test_batch_predict_rejects_empty_list(client):
    response = client.post("/predict/batch", json=[])
    assert response.status_code == 422


def test_startup_fails_without_model(tmp_path, monkeypatch, fitted_pipeline):
    """Без model.pkl сервис не стартует — понятная ошибка вместо тихого отказа."""
    save_model(fitted_pipeline, tmp_path / "model.pkl")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "absent.pkl"))
    with pytest.raises(FileNotFoundError):
        with TestClient(api_module.app):
            pass
