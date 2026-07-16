# AA/DFW Fare Model Card

## Intended use

The model estimates an Expedia-style quoted total fare.

It covers American Airlines nonstop coach itineraries with DFW as one endpoint.

It supports benchmarking, demonstrations, and fare-planning experiments.

It is not a live American Airlines pricing system.

## Data

The source is the Kaggle Flight Prices dataset.

The selected observations cover Expedia searches from April through October 2022.

Data is split chronologically by search date.

The final holdout is read only during the authorized final evaluation.

## Target and features

The target is `totalFare` in US dollars.

Features describe route, search timing, flight timing, distance, duration, aircraft, and basic economy.

`baseFare` is excluded because it is a direct component of the target.

Identifiers and constant scope fields are excluded.

## Performance

The frozen XGBoost artifact achieved:

- MAE: $33.27
- RMSE: $59.40
- R²: 0.671
- WAPE: 13.1%

These values apply to the saved 2022 chronological holdout.

## Limitations

Prices may have changed materially since 2022.

The model does not observe live inventory, demand, loyalty status, promotions, or competitor prices.

It should not be used to guarantee a purchasable fare.

Monitor errors by route, booking horizon, and basic-economy status.

Retrain when current data or error monitoring shows meaningful drift.
