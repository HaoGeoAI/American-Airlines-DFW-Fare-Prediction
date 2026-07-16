import json
import urllib.request

payload = {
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
}

request = urllib.request.Request(
    "http://localhost:8000/predict",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)

with urllib.request.urlopen(request, timeout=30) as response:
    print(response.read().decode())
