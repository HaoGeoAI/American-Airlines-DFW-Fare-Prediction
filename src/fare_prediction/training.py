import argparse
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from fare_prediction.config import PROJECT_ROOT, settings
from fare_prediction.features import normalize_model_frame
from fare_prediction.metrics import regression_metrics


def build_model(model_name: str, parameters: dict):
    if model_name == "CatBoost":
        return CatBoostRegressor(
            **parameters,
            loss_function="MAE",
            random_seed=42,
            verbose=100,
            allow_writing_files=False,
        )
    if model_name == "XGBoost":
        return XGBRegressor(
            **parameters,
            objective="reg:absoluteerror",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
    if model_name == "LightGBM":
        return LGBMRegressor(
            **parameters,
            objective="l1",
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
    raise ValueError(f"Unsupported pipeline model: {model_name}")


def train(
    data_dir: Path,
    config_path: Path,
    artifact_path: Path,
    evaluate_holdout: bool = False,
) -> dict[str, float]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    categorical = config["categorical_features"]
    numeric = config["numeric_features"]
    features = categorical + numeric
    target = config["target"]

    train_frame = pd.read_csv(data_dir / "train.csv", low_memory=False)
    validation_frame = pd.read_csv(data_dir / "validation.csv", low_memory=False)
    development = pd.concat([train_frame, validation_frame], ignore_index=True)
    development = normalize_model_frame(development, categorical)

    encoder = None
    transformed = development[features]
    if config["model"] != "CatBoost":
        encoder = ColumnTransformer(
            [
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                    categorical,
                ),
                ("numeric", "passthrough", numeric),
            ]
        )
        transformed = encoder.fit_transform(development[features])
    model = build_model(config["model"], config["parameters"])

    mlflow.set_tracking_uri(settings.tracking_uri)
    mlflow.set_experiment(settings.experiment_name)
    with mlflow.start_run(run_name=f"final-{config['model'].lower()}") as run:
        mlflow.log_params(config["parameters"])
        mlflow.log_params({"model": config["model"], "scope": config["scope"]})
        fit_arguments = {}
        if config["model"] == "CatBoost":
            fit_arguments["cat_features"] = [features.index(column) for column in categorical]
        model.fit(transformed, development[target], **fit_arguments)
        metrics: dict[str, float] = {}

        if evaluate_holdout:
            holdout = pd.read_csv(data_dir / "holdout_untouched.csv", low_memory=False)
            holdout = normalize_model_frame(holdout, categorical)
            holdout_input = holdout[features]
            if encoder is not None:
                holdout_input = encoder.transform(holdout_input)
            predictions = model.predict(holdout_input)
            metrics = regression_metrics(holdout[target], predictions)
            mlflow.log_metrics(metrics)

        bundle = {"model": model, "encoder": encoder, "config": config}
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, artifact_path)
        mlflow.log_artifact(str(config_path), artifact_path="configuration")
        mlflow.log_artifact(str(artifact_path), artifact_path="model_bundle")
        mlflow.set_tag("holdout_evaluated", str(evaluate_holdout).lower())
        metrics["mlflow_run_id"] = run.info.run_id
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the frozen AA/DFW fare model.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "aa_dfw_model",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "reports" / "aa_dfw" / "models" / "best_tree_config.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "aa_dfw_fare_model.joblib",
    )
    parser.add_argument(
        "--evaluate-holdout",
        action="store_true",
        help="Read the final holdout. Use only for an authorized final evaluation.",
    )
    args = parser.parse_args()
    print(train(args.data_dir, args.config, args.output, args.evaluate_holdout))


if __name__ == "__main__":
    main()
