from collections.abc import Iterable

import pandas as pd

from fare_prediction.schemas import FareRequest

CATEGORICAL_FEATURES = [
    "startingAirport",
    "destinationAirport",
    "ROUTE",
    "FLIGHT_MONTH",
    "FLIGHT_DAY_OF_WEEK",
    "SEARCH_DAY_OF_WEEK",
    "DEPARTURE_TIME_GROUP",
    "segmentsEquipmentDescription",
]

NUMERIC_FEATURES = [
    "DAYS_UNTIL_DEPARTURE",
    "DEPARTURE_HOUR_LOCAL",
    "ARRIVAL_HOUR_LOCAL",
    "TRAVEL_DURATION_MINUTES",
    "totalTravelDistance",
    "isBasicEconomy",
    "IS_WEEKEND_DEPARTURE",
]

MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def departure_time_group(hour: int) -> str:
    if hour <= 5:
        return "Overnight"
    if hour <= 11:
        return "Morning"
    if hour <= 17:
        return "Afternoon"
    return "Evening"


def request_to_frame(request: FareRequest) -> pd.DataFrame:
    row = {
        "startingAirport": request.starting_airport,
        "destinationAirport": request.destination_airport,
        "ROUTE": f"{request.starting_airport}_{request.destination_airport}",
        "FLIGHT_MONTH": str(request.flight_date.month),
        "FLIGHT_DAY_OF_WEEK": request.flight_date.strftime("%A"),
        "SEARCH_DAY_OF_WEEK": request.search_date.strftime("%A"),
        "DEPARTURE_TIME_GROUP": departure_time_group(request.departure_hour_local),
        "segmentsEquipmentDescription": request.equipment_description,
        "DAYS_UNTIL_DEPARTURE": (request.flight_date - request.search_date).days,
        "DEPARTURE_HOUR_LOCAL": request.departure_hour_local,
        "ARRIVAL_HOUR_LOCAL": request.arrival_hour_local,
        "TRAVEL_DURATION_MINUTES": request.travel_duration_minutes,
        "totalTravelDistance": request.total_travel_distance,
        "isBasicEconomy": int(request.is_basic_economy),
        "IS_WEEKEND_DEPARTURE": int(request.flight_date.weekday() >= 5),
    }
    return pd.DataFrame([row], columns=MODEL_FEATURES)


def normalize_model_frame(
    frame: pd.DataFrame,
    categorical_features: Iterable[str],
) -> pd.DataFrame:
    result = frame.copy()
    for column in categorical_features:
        result[column] = result[column].fillna("UNKNOWN").astype(str)
    return result
