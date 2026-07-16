# Operations Guide

## Service checks

Use `/health` for a process-level check.

Use `/ready` to confirm that the model artifact can be loaded.

The API adds request ID and processing-time headers to each response.

Application logs record method, path, and response status.

## Monitoring

Track request count, failure count, and prediction latency.

Store inputs only under an approved privacy policy.

Monitor route frequency and numeric feature distributions for drift.

Monitor fare error when actual quoted fares become available.

Alert when the API is not ready or error rates exceed the agreed threshold.

## Retraining

Validate new data against the documented scope.

Create chronological train, validation, and holdout partitions.

Run tuning without reading the holdout.

Freeze the winning configuration.

Run `fare-train` to train on train plus validation data.

Use `--evaluate-holdout` only for the authorized final evaluation.

Review the MLflow run and model card before deployment.

## Rollback

Retain the previous joblib artifact and its MLflow run ID.

Replace the active artifact with the approved prior version.

Restart the API and verify `/ready`.

Run the smoke test before restoring traffic.
