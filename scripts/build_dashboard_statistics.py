from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "aa_dfw_model"
REPORT_DIR = PROJECT_ROOT / "reports" / "aa_dfw" / "eda"
OUTPUT_DIR = PROJECT_ROOT / "dashboard" / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

columns = [
    "FLIGHT_MONTH",
    "ROUTE",
    "segmentsEquipmentDescription",
    "totalFare",
]

parts = [
    pd.read_csv(DATA_DIR / filename, usecols=columns)
    for filename in ["train.csv", "validation.csv"]
]

development = pd.concat(parts, ignore_index=True)

monthly_route = (
    development.groupby(["FLIGHT_MONTH", "ROUTE"], as_index=False)
    .agg(
        quotes=("totalFare", "size"),
        median_fare=("totalFare", "median"),
        mean_fare=("totalFare", "mean"),
    )
    .sort_values(["FLIGHT_MONTH", "ROUTE"])
)

monthly_all = (
    development.groupby("FLIGHT_MONTH", as_index=False)
    .agg(
        quotes=("totalFare", "size"),
        median_fare=("totalFare", "median"),
        mean_fare=("totalFare", "mean"),
    )
    .assign(ROUTE="All routes")
)

monthly_statistics = pd.concat(
    [monthly_all, monthly_route],
    ignore_index=True,
)

aircraft_statistics = (
    development["segmentsEquipmentDescription"]
    .fillna("UNKNOWN")
    .value_counts()
    .rename_axis("aircraft")
    .reset_index(name="quotes")
)

monthly_statistics.to_csv(
    OUTPUT_DIR / "monthly_fare_statistics.csv",
    index=False,
)

aircraft_statistics.to_csv(
    OUTPUT_DIR / "aircraft_options.csv",
    index=False,
)

booking_horizon = pd.read_csv(
    REPORT_DIR / "fare_by_booking_horizon.csv"
)

booking_horizon.to_csv(
    OUTPUT_DIR / "fare_by_booking_horizon.csv",
    index=False,
)

print(f"Saved {len(monthly_statistics):,} monthly-route rows.")
print(f"Saved {len(aircraft_statistics):,} aircraft options.")
print(f"Saved {len(booking_horizon):,} booking-horizon rows.")
