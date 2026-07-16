from datetime import date

import pytest
from pydantic import ValidationError

from fare_prediction.schemas import FareRequest


def valid_payload():
    return {
        "search_date": date(2022, 7, 1),
        "flight_date": date(2022, 7, 22),
        "starting_airport": "LGA",
        "destination_airport": "DFW",
        "departure_hour_local": 9,
        "arrival_hour_local": 12,
        "travel_duration_minutes": 225,
        "total_travel_distance": 1389,
    }


def test_request_rejects_route_outside_scope():
    payload = valid_payload()
    payload["destination_airport"] = "ORD"
    with pytest.raises(ValidationError, match="DFW"):
        FareRequest(**payload)


def test_request_rejects_flight_before_search():
    payload = valid_payload()
    payload["flight_date"] = date(2022, 6, 30)
    with pytest.raises(ValidationError, match="flight_date"):
        FareRequest(**payload)
