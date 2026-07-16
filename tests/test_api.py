from fastapi.testclient import TestClient

from fare_prediction.api import main
from fare_prediction.model import FareModel


def test_prediction_endpoint(fake_artifact, monkeypatch):
    monkeypatch.setattr(main, "model_service", FareModel(fake_artifact))
    with TestClient(main.app) as client:
        response = client.post(
            "/predict",
            json={
                "search_date": "2022-07-01",
                "flight_date": "2022-07-22",
                "starting_airport": "LGA",
                "destination_airport": "DFW",
                "departure_hour_local": 9,
                "arrival_hour_local": 12,
                "travel_duration_minutes": 225,
                "total_travel_distance": 1389,
                "equipment_description": "Boeing 737-800",
                "is_basic_economy": False,
            },
        )
    assert response.status_code == 200
    assert response.json()["predicted_total_fare"] == 275.25
    assert response.json()["route"] == "LGA_DFW"


def test_api_rejects_non_dfw_route(fake_artifact, monkeypatch):
    monkeypatch.setattr(main, "model_service", FareModel(fake_artifact))
    with TestClient(main.app) as client:
        response = client.post(
            "/predict",
            json={
                "search_date": "2022-07-01",
                "flight_date": "2022-07-22",
                "starting_airport": "LGA",
                "destination_airport": "ORD",
                "departure_hour_local": 9,
                "arrival_hour_local": 12,
                "travel_duration_minutes": 225,
                "total_travel_distance": 733,
            },
        )
    assert response.status_code == 422
