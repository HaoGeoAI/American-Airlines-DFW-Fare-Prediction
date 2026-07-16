from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def replace_cell(notebook, heading, source, cell_type=None):
    for cell in notebook.cells:
        if cell.source.lstrip().startswith(heading):
            cell.source = source.strip()
            if cell_type:
                cell.cell_type = cell_type
            return
    raise KeyError(f"Cell not found: {heading}")


path = NOTEBOOKS / "08_explainability_error_analysis.ipynb"
nb = nbformat.read(path, as_version=4)

replace_cell(
    nb,
    "# 08.",
    """
# 08. Explainability and Validation Error Analysis

Retrain the frozen winner using all training quotes.

Inspect feature importance and validation calibration.

Analyze errors by route, booking horizon, product type, weekday, and departure time.

This notebook does not load the holdout data.
""",
)

replace_cell(
    nb,
    "# 8.1",
    """
# 8.1 Load training, validation, and frozen configuration

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


PROJECT_ROOT = Path.cwd().resolve()

if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent

DATA = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "aa_dfw_model"
)

REPORTS = (
    PROJECT_ROOT
    / "reports"
    / "aa_dfw"
    / "models"
)

REPORTS.mkdir(
    parents=True,
    exist_ok=True,
)

train_full = pd.read_csv(
    DATA / "train.csv",
    low_memory=False,
)

validation = pd.read_csv(
    DATA / "validation.csv",
    low_memory=False,
)

with open(
    REPORTS / "best_tree_config.json",
    encoding="utf-8",
) as file:
    config = json.load(file)
""",
)

replace_cell(
    nb,
    "# 8.2",
    """
# 8.2 Fit the selected model and predict validation fares

categorical = config["categorical_features"]
numeric = config["numeric_features"]
features = categorical + numeric
parameters = config["parameters"]
encoder = None

for frame in [train_full, validation]:
    for column in categorical:
        frame[column] = (
            frame[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

if config["model"] == "CatBoost":
    categorical_indices = [
        features.index(column)
        for column in categorical
    ]

    model = CatBoostRegressor(
        **parameters,
        loss_function="MAE",
        random_seed=42,
        verbose=100,
        allow_writing_files=False,
    )

    model.fit(
        train_full[features],
        train_full["totalFare"],
        cat_features=categorical_indices,
    )

    prediction = model.predict(
        validation[features]
    )

    feature_names = features
    importance_values = (
        model.get_feature_importance()
    )

else:
    encoder = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
                categorical,
            ),
            (
                "numeric",
                "passthrough",
                numeric,
            ),
        ]
    )

    X_train = encoder.fit_transform(
        train_full[features]
    )

    X_validation = encoder.transform(
        validation[features]
    )

    if config["model"] == "XGBoost":
        model = XGBRegressor(
            **parameters,
            objective="reg:absoluteerror",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
    else:
        model = LGBMRegressor(
            **parameters,
            objective="l1",
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )

    model.fit(
        X_train,
        train_full["totalFare"],
    )

    prediction = model.predict(
        X_validation
    )

    feature_names = (
        encoder.get_feature_names_out()
    )

    importance_values = (
        model.feature_importances_
    )

validation["PREDICTION"] = np.clip(
    prediction,
    0,
    None,
)

validation["RESIDUAL"] = (
    validation["totalFare"]
    - validation["PREDICTION"]
)

validation["ABS_ERROR"] = (
    validation["RESIDUAL"].abs()
)
""",
)

replace_cell(
    nb,
    "# 8.3",
    """
# 8.3 Feature importance and calibration

importance_table = pd.DataFrame(
    {
        "feature": feature_names,
        "importance": importance_values,
    }
).sort_values(
    "importance",
    ascending=False,
)

display(
    importance_table.head(25)
)

importance_table.to_csv(
    REPORTS
    / "final_candidate_importance.csv",
    index=False,
)

validation["PREDICTION_DECILE"] = pd.qcut(
    validation["PREDICTION"],
    10,
    duplicates="drop",
)

calibration = (
    validation
    .groupby(
        "PREDICTION_DECILE",
        observed=True,
    )
    .agg(
        mean_prediction=(
            "PREDICTION",
            "mean",
        ),
        mean_actual=(
            "totalFare",
            "mean",
        ),
        quotes=(
            "legId",
            "size",
        ),
    )
    .reset_index()
)

display(calibration)

limit = max(
    calibration["mean_prediction"].max(),
    calibration["mean_actual"].max(),
)

plt.figure(figsize=(8, 6))

plt.plot(
    calibration["mean_prediction"],
    calibration["mean_actual"],
    marker="o",
)

plt.plot(
    [0, limit],
    [0, limit],
    linestyle="--",
    color="red",
)

plt.xlabel("Mean predicted fare ($)")
plt.ylabel("Mean observed fare ($)")
plt.title("Validation Calibration")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
""",
)

replace_cell(
    nb,
    "# 8.4",
    """
# 8.4 Segment error analysis

def segment_error(column):
    summary = (
        validation
        .groupby(
            column,
            observed=True,
        )
        .agg(
            quotes=(
                "legId",
                "size",
            ),
            mae=(
                "ABS_ERROR",
                "mean",
            ),
            bias=(
                "RESIDUAL",
                lambda values: -values.mean(),
            ),
        )
        .reset_index()
        .sort_values(
            "mae",
            ascending=False,
        )
    )

    return summary


segment_columns = [
    "ROUTE",
    "DAYS_UNTIL_DEPARTURE",
    "isBasicEconomy",
    "FLIGHT_DAY_OF_WEEK",
    "DEPARTURE_TIME_GROUP",
]

for column in segment_columns:
    print(column)

    display(
        segment_error(column).head(30)
    )

worst_quotes = validation.nlargest(
    100,
    "ABS_ERROR",
)

worst_quotes.to_csv(
    REPORTS
    / "worst_validation_quotes.csv",
    index=False,
)
""",
)

nbformat.write(nb, path)


path = NOTEBOOKS / "09_final_holdout.ipynb"
nb = nbformat.read(path, as_version=4)

replace_cell(
    nb,
    "# 09.",
    """
# 09. Final Untouched Holdout Evaluation

Run this notebook only after notebooks 00–08 are approved.

The latest search dates are opened once.

Do not tune the model after viewing the holdout metrics.
""",
)

replace_cell(
    nb,
    "# 9.1",
    """
# 9.1 Load frozen inputs

from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


PROJECT_ROOT = Path.cwd().resolve()

if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent

DATA = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "aa_dfw_model"
)

REPORTS = (
    PROJECT_ROOT
    / "reports"
    / "aa_dfw"
    / "models"
)

ARTIFACTS = (
    PROJECT_ROOT
    / "artifacts"
)

ARTIFACTS.mkdir(exist_ok=True)

train = pd.read_csv(
    DATA / "train.csv",
    low_memory=False,
)

validation = pd.read_csv(
    DATA / "validation.csv",
    low_memory=False,
)

holdout = pd.read_csv(
    DATA / "holdout_untouched.csv",
    low_memory=False,
)

development = pd.concat(
    [train, validation],
    ignore_index=True,
)

with open(
    REPORTS / "best_tree_config.json",
    encoding="utf-8",
) as file:
    config = json.load(file)
""",
)

replace_cell(
    nb,
    "# 9.2",
    """
# 9.2 Fit the frozen model and evaluate once

categorical = config["categorical_features"]
numeric = config["numeric_features"]
features = categorical + numeric
parameters = config["parameters"]
encoder = None

for frame in [development, holdout]:
    for column in categorical:
        frame[column] = (
            frame[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

if config["model"] == "CatBoost":
    categorical_indices = [
        features.index(column)
        for column in categorical
    ]

    model = CatBoostRegressor(
        **parameters,
        loss_function="MAE",
        random_seed=42,
        verbose=100,
        allow_writing_files=False,
    )

    model.fit(
        development[features],
        development["totalFare"],
        cat_features=categorical_indices,
    )

    prediction = model.predict(
        holdout[features]
    )

else:
    encoder = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
                categorical,
            ),
            (
                "numeric",
                "passthrough",
                numeric,
            ),
        ]
    )

    X_development = encoder.fit_transform(
        development[features]
    )

    X_holdout = encoder.transform(
        holdout[features]
    )

    if config["model"] == "XGBoost":
        model = XGBRegressor(
            **parameters,
            objective="reg:absoluteerror",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
    else:
        model = LGBMRegressor(
            **parameters,
            objective="l1",
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )

    model.fit(
        X_development,
        development["totalFare"],
    )

    prediction = model.predict(
        X_holdout
    )

prediction = np.clip(
    prediction,
    0,
    None,
)

metrics = {
    "model": config["model"],
    "mae": mean_absolute_error(
        holdout["totalFare"],
        prediction,
    ),
    "rmse": mean_squared_error(
        holdout["totalFare"],
        prediction,
        squared=False,
    ),
    "r2": r2_score(
        holdout["totalFare"],
        prediction,
    ),
    "wape": (
        np.abs(
            holdout["totalFare"]
            - prediction
        ).sum()
        / holdout["totalFare"].sum()
    ),
}

holdout_results = pd.DataFrame(
    [metrics]
)

display(holdout_results)

holdout_results.to_csv(
    REPORTS
    / "final_holdout_metrics.csv",
    index=False,
)

model_bundle = {
    "model": model,
    "encoder": encoder,
    "config": config,
}

joblib.dump(
    model_bundle,
    ARTIFACTS
    / "aa_dfw_fare_model.joblib",
)
""",
)

replace_cell(
    nb,
    "## 9.3",
    """
## 9.3 Decision rule

Approve deployment only if the frozen model beats the strongest baseline.

Confirm that calibration and segment errors are acceptable.

Do not reuse this holdout for tuning.
""",
)

nbformat.write(nb, path)


path = NOTEBOOKS / "10_aws_export.ipynb"
nb = nbformat.read(path, as_version=4)

replace_cell(
    nb,
    "# 10.",
    """
# 10. AWS Artifact Export

The notebook uses a safe dry run by default.

It packages only approved AA/DFW model artifacts.

It never uploads raw Expedia data.
""",
)

replace_cell(
    nb,
    "# 10.1",
    """
# 10.1 Configuration

from pathlib import Path
import hashlib


PROJECT_ROOT = Path.cwd().resolve()

if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent

AWS_BUCKET = "replace-with-your-bucket"
AWS_PREFIX = "aa-dfw-fare-model"
AWS_REGION = "us-east-1"
EXECUTE_UPLOAD = False
""",
)

replace_cell(
    nb,
    "# 10.2",
    """
# 10.2 Explicit artifact allowlist

candidates = [
    PROJECT_ROOT / "pyproject.toml",
    PROJECT_ROOT / "uv.lock",
    (
        PROJECT_ROOT
        / "reports"
        / "aa_dfw"
        / "models"
        / "best_tree_config.json"
    ),
    (
        PROJECT_ROOT
        / "reports"
        / "aa_dfw"
        / "models"
        / "final_holdout_metrics.csv"
    ),
    (
        PROJECT_ROOT
        / "artifacts"
        / "aa_dfw_fare_model.joblib"
    ),
]

artifacts = []

for path in candidates:
    if not path.exists():
        continue

    artifacts.append(
        {
            "path": path,
            "size_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest(),
        }
    )

artifact_display = [
    {
        **artifact,
        "path": str(
            artifact["path"].relative_to(
                PROJECT_ROOT
            )
        ),
    }
    for artifact in artifacts
]

display(artifact_display)
""",
)

replace_cell(
    nb,
    "# 10.3",
    """
# 10.3 Dry run or deliberate upload

if not EXECUTE_UPLOAD:
    print("DRY RUN: nothing uploaded.")

else:
    if AWS_BUCKET == "replace-with-your-bucket":
        raise ValueError(
            "Set AWS_BUCKET first."
        )

    import boto3

    s3 = boto3.client(
        "s3",
        region_name=AWS_REGION,
    )

    for artifact in artifacts:
        relative_path = (
            artifact["path"]
            .relative_to(PROJECT_ROOT)
        )

        key = (
            f"{AWS_PREFIX}/"
            f"{relative_path.as_posix()}"
        )

        s3.upload_file(
            str(artifact["path"]),
            AWS_BUCKET,
            key,
        )

        print(f"Uploaded: {key}")
""",
)

nbformat.write(nb, path)

print("Formatted notebooks 08, 09, and 10.")
