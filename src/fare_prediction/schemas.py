from datetime import date

from pydantic import BaseModel, Field, model_validator


class FareRequest(BaseModel):
    search_date: date
    flight_date: date
    starting_airport: str = Field(min_length=3, max_length=3)
    destination_airport: str = Field(min_length=3, max_length=3)
    departure_hour_local: int = Field(ge=0, le=23)
    arrival_hour_local: int = Field(ge=0, le=23)
    travel_duration_minutes: float = Field(gt=0, le=1440)
    total_travel_distance: float = Field(gt=0, le=10000)
    equipment_description: str = Field(default="UNKNOWN", min_length=1)
    is_basic_economy: bool = False

    @model_validator(mode="after")
    def validate_scope(self) -> "FareRequest":
        self.starting_airport = self.starting_airport.upper()
        self.destination_airport = self.destination_airport.upper()
        if self.flight_date < self.search_date:
            raise ValueError("flight_date must be on or after search_date")
        if "DFW" not in {self.starting_airport, self.destination_airport}:
            raise ValueError("The model supports only routes with DFW as an endpoint")
        if self.starting_airport == self.destination_airport:
            raise ValueError("starting_airport and destination_airport must differ")
        return self


class FarePrediction(BaseModel):
    predicted_total_fare: float
    currency: str = "USD"
    model_name: str
    route: str
    days_until_departure: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
