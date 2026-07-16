from pathlib import Path

import joblib
import numpy as np
import pytest


class FakeRegressor:
    def predict(self, frame):
        return np.full(len(frame), 275.25)


@pytest.fixture
def fake_artifact(tmp_path: Path) -> Path:
    path = tmp_path / "model.joblib"
    bundle = {
        "model": FakeRegressor(),
        "encoder": None,
        "config": {
            "model": "FakeModel",
            "categorical_features": [
                "startingAirport",
                "destinationAirport",
                "ROUTE",
                "FLIGHT_MONTH",
                "FLIGHT_DAY_OF_WEEK",
                "SEARCH_DAY_OF_WEEK",
                "DEPARTURE_TIME_GROUP",
                "segmentsEquipmentDescription",
            ],
            "numeric_features": [
                "DAYS_UNTIL_DEPARTURE",
                "DEPARTURE_HOUR_LOCAL",
                "ARRIVAL_HOUR_LOCAL",
                "TRAVEL_DURATION_MINUTES",
                "totalTravelDistance",
                "isBasicEconomy",
                "IS_WEEKEND_DEPARTURE",
            ],
        },
    }
    joblib.dump(bundle, path)
    return path
