# American Airlines DFW Fare Prediction

This project predicts quoted total fares for American Airlines nonstop coach itineraries involving DFW.

It includes notebooks, reusable ML pipelines, experiment tracking, tests, an API, a dashboard, and containers.

## Validated result

The frozen XGBoost artifact achieved MAE $33.27, RMSE $59.40, R² 0.671, and WAPE 13.1% on the chronological holdout.

The model represents Expedia quotes observed in 2022.

It is not a live fare feed.

## Results

| Metric | Final chronological holdout |
|---|---:|
| MAE | $33.27 |
| RMSE | $59.40 |
| R² | 0.671 |
| WAPE | 13.1% |

![Tree model validation MAE](docs/images/tree-model-validation-mae.png)

XGBoost produced the lowest validation MAE and advanced to final training.

![Fare by booking horizon](docs/images/fare-by-booking-horizon.png)

Fares were generally higher when searches occurred close to departure.

The chart is an aggregate historical relationship, not the price path of one flight.

## System architecture

```mermaid
flowchart LR
    A[Processed AA/DFW data] --> B[Training pipeline]
    B --> C[MLflow tracking]
    B --> D[Model artifact]
    D --> E[FastAPI service]
    E --> F[Streamlit dashboard]
    E --> G[Batch or API clients]
```

## Project layout

```text
artifacts/                 Saved model bundle
dashboard/                 Streamlit user interface
data/                      Raw, interim, and processed data
docs/                      Model card and operations guide
notebooks/                 Tested research workflow
reports/                   Metrics, configuration, and analysis
scripts/                   Utility and smoke-test scripts
src/fare_prediction/       Production Python package
tests/                     Unit and API tests
```

## Install

```powershell
uv sync --dev
```

## Test and lint

```powershell
uv run pytest
uv run ruff check src tests dashboard
```

## Run locally

Start the API:

```powershell
uv run uvicorn fare_prediction.api.main:app --reload
```

Open the interactive API documentation at `http://localhost:8000/docs`.

Start the dashboard in a second VS Code terminal:

```powershell
uv run streamlit run dashboard/app.py
```

Rebuild the dashboard statistics after changing the processed data:

```powershell
uv run python scripts/build_dashboard_statistics.py
```

Open the dashboard at `http://localhost:8501`.

Run the API smoke test:

```powershell
uv run python scripts/smoke_test_api.py
```

## MLflow

Start the tracking interface:

```powershell
uv run mlflow server --host 127.0.0.1 --port 5000 --workers 1
```

Open `http://localhost:5000`.

Local training logs to the MLflow server at port 5000 by default.

Train the frozen configuration:

```powershell
uv run fare-train
```

This command does not read the holdout.

The final authorized evaluation is explicit:

```powershell
uv run fare-train --evaluate-holdout
```

Do not repeatedly evaluate configurations on the holdout.

## Batch inference

The input CSV must contain the model-ready columns documented in `best_tree_config.json`.

```powershell
uv run fare-batch-predict input.csv predictions.csv
```

## Docker

Start the API, dashboard, and MLflow:

```powershell
docker compose up --build
```

Services:

- API: `http://localhost:8000`
- Dashboard: `http://localhost:8501`
- MLflow: `http://localhost:5000`

Stop the services:

```powershell
docker compose down
```

## API example

```json
{
  "search_date": "2022-07-01",
  "flight_date": "2022-07-22",
  "starting_airport": "LGA",
  "destination_airport": "DFW",
  "departure_hour_local": 9,
  "arrival_hour_local": 12,
  "travel_duration_minutes": 225,
  "total_travel_distance": 1389,
  "equipment_description": "Boeing 737-800",
  "is_basic_economy": false
}
```

See [the model card](docs/MODEL_CARD.md) for limitations.

See [the operations guide](docs/OPERATIONS.md) for monitoring, retraining, and rollback.
