import pandas as pd

from fare_prediction.model import FareModel


def test_model_loads_once_and_clips_predictions(fake_artifact):
    service = FareModel(fake_artifact)
    frame = pd.DataFrame(
        [
            {
                "startingAirport": "LGA",
                "destinationAirport": "DFW",
                "ROUTE": "LGA_DFW",
                "FLIGHT_MONTH": "7",
                "FLIGHT_DAY_OF_WEEK": "Friday",
                "SEARCH_DAY_OF_WEEK": "Friday",
                "DEPARTURE_TIME_GROUP": "Morning",
                "segmentsEquipmentDescription": "Boeing 737-800",
                "DAYS_UNTIL_DEPARTURE": 21,
                "DEPARTURE_HOUR_LOCAL": 9,
                "ARRIVAL_HOUR_LOCAL": 12,
                "TRAVEL_DURATION_MINUTES": 225,
                "totalTravelDistance": 1389,
                "isBasicEconomy": 0,
                "IS_WEEKEND_DEPARTURE": 0,
            }
        ]
    )
    assert service.predict(frame).tolist() == [275.25]
    assert service.is_loaded
    assert service.model_name == "FakeModel"
