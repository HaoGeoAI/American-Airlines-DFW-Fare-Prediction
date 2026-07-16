from datetime import date

from fare_prediction.features import departure_time_group, request_to_frame
from fare_prediction.schemas import FareRequest


def test_departure_time_groups_cover_day():
    assert departure_time_group(2) == "Overnight"
    assert departure_time_group(8) == "Morning"
    assert departure_time_group(14) == "Afternoon"
    assert departure_time_group(20) == "Evening"


def test_request_to_frame_derives_training_features():
    request = FareRequest(
        search_date=date(2022, 7, 1),
        flight_date=date(2022, 7, 22),
        starting_airport="lga",
        destination_airport="dfw",
        departure_hour_local=9,
        arrival_hour_local=12,
        travel_duration_minutes=225,
        total_travel_distance=1389,
        equipment_description="Boeing 737-800",
        is_basic_economy=True,
    )
    frame = request_to_frame(request)
    assert frame.loc[0, "ROUTE"] == "LGA_DFW"
    assert frame.loc[0, "DAYS_UNTIL_DEPARTURE"] == 21
    assert frame.loc[0, "DEPARTURE_TIME_GROUP"] == "Morning"
    assert frame.loc[0, "isBasicEconomy"] == 1
