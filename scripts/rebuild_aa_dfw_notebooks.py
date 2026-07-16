from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
NB.mkdir(exist_ok=True)


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def write(name, cells):
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook["metadata"]["kernelspec"] = {
        "display_name": "airline-airfare-benchmarking",
        "language": "python",
        "name": "python3",
    }
    notebook["metadata"]["language_info"] = {"name": "python", "version": "3.11"}
    nbf.write(notebook, NB / name)


setup = '''
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
pd.set_option("display.max_columns", 100)
pd.set_option("display.float_format", lambda value: f"{value:,.3f}")
'''


write("00_extract_scope_split.ipynb", [
    md('''
# 00. Extract AA/DFW Nonstop Quotes and Split Chronologically

**Business scope:** Expedia quoted fares for nonstop, nonrefundable, coach American Airlines itineraries with DFW as the origin or destination.

**Prediction target:** `totalFare` in dollars.

This notebook scans the 4.75 GB source in chunks, applies only scope rules, and creates chronological raw partitions. It does not perform statistical cleaning or feature engineering. The latest search dates are assigned to an untouched holdout.
'''),
    code("# 0.1 Imports, paths, and immutable source\n" + setup + '''
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "non_stop_flights.csv"
SPLIT_DIR = PROJECT_ROOT / "data" / "interim" / "aa_dfw_raw_split"
REPORT_DIR = PROJECT_ROOT / "reports" / "aa_dfw" / "data_preparation"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
assert RAW_FILE.exists(), f"Missing source: {RAW_FILE}"
print(f"Source size: {RAW_FILE.stat().st_size / 1e9:.2f} GB")
'''),
    md('''
## 0.2 Scope and split definitions

- Airline is identified by `segmentsAirlineCode == "AA"`.
- DFW may be either endpoint.
- `isNonStop` must be true.
- Coach is retained because first class represents only a tiny minority.
- Search date—not flight date—is used for the chronological split because the prediction is made when a customer searches.
'''),
    code('''
# 0.3 Chunked extraction and chronological assignment
TRAIN_END = pd.Timestamp("2022-08-31")
VALIDATION_END = pd.Timestamp("2022-09-20")
CHUNK_SIZE = 500_000

for path in SPLIT_DIR.glob("*.csv"):
    path.unlink()

audit = {name: {"rows": 0, "min_search": None, "max_search": None} for name in ["train", "validation", "holdout"]}
headers = {name: True for name in audit}

for chunk_number, chunk in enumerate(pd.read_csv(RAW_FILE, chunksize=CHUNK_SIZE, low_memory=False), start=1):
    search_date = pd.to_datetime(chunk["searchDate"], errors="coerce")
    scope = (
        chunk["segmentsAirlineCode"].eq("AA")
        & (chunk["startingAirport"].eq("DFW") | chunk["destinationAirport"].eq("DFW"))
        & chunk["isNonStop"].eq(True)
        & chunk["segmentsCabinCode"].eq("coach")
    )
    selected = chunk.loc[scope].copy()
    selected["searchDate"] = pd.to_datetime(selected["searchDate"])
    selected["flightDate"] = pd.to_datetime(selected["flightDate"])

    assignments = {
        "train": selected["searchDate"].le(TRAIN_END),
        "validation": selected["searchDate"].gt(TRAIN_END) & selected["searchDate"].le(VALIDATION_END),
        "holdout": selected["searchDate"].gt(VALIDATION_END),
    }
    for split, mask in assignments.items():
        part = selected.loc[mask]
        if part.empty:
            continue
        output = SPLIT_DIR / f"{split}.csv"
        part.to_csv(output, mode="a", header=headers[split], index=False)
        headers[split] = False
        audit[split]["rows"] += len(part)
        current_min, current_max = part["searchDate"].min(), part["searchDate"].max()
        audit[split]["min_search"] = current_min if audit[split]["min_search"] is None else min(audit[split]["min_search"], current_min)
        audit[split]["max_search"] = current_max if audit[split]["max_search"] is None else max(audit[split]["max_search"], current_max)
    if chunk_number % 10 == 0:
        print(f"Processed {chunk_number * CHUNK_SIZE:,} source rows")

split_manifest = pd.DataFrame([{"split": split, **values} for split, values in audit.items()])
split_manifest.to_csv(REPORT_DIR / "raw_split_manifest.csv", index=False)
display(split_manifest)
assert split_manifest["rows"].sum() > 1_800_000
'''),
    code('''
# 0.4 Leakage and boundary assertions
train_header = pd.read_csv(SPLIT_DIR / "train.csv", nrows=0).columns
assert {"totalFare", "baseFare", "searchDate", "flightDate"}.issubset(train_header)
assert audit["train"]["max_search"] <= TRAIN_END
assert audit["validation"]["min_search"] > TRAIN_END
assert audit["validation"]["max_search"] <= VALIDATION_END
assert audit["holdout"]["min_search"] > VALIDATION_END
print("Chronological boundaries verified. Do not inspect holdout fare distributions.")
'''),
])


write("01_data_cleaning.ipynb", [
    md('''
# 01. Deterministic Data Cleaning

Cleaning rules are based on field validity and deployment scope, not on validation or holdout target distributions. Each split is processed independently and saved as CSV.
'''),
    code("# 1.1 Imports and paths\n" + setup + '''
INPUT_DIR = PROJECT_ROOT / "data" / "interim" / "aa_dfw_raw_split"
OUTPUT_DIR = PROJECT_ROOT / "data" / "interim" / "aa_dfw_cleaned"
REPORT_DIR = PROJECT_ROOT / "reports" / "aa_dfw" / "data_preparation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
'''),
    md('''
## 1.2 Cleaning policy

Keep records with valid dates, a 1–60 day booking horizon, positive fares, correct airline/airport/scope fields, and no exact duplicate quote. Do not remove high fares merely because they are unusual. `baseFare` is retained only for auditing and will be excluded from model features.
'''),
    code('''
# 1.3 Clean each chronological partition
audit_rows = []
for split in ["train", "validation", "holdout"]:
    frame = pd.read_csv(INPUT_DIR / f"{split}.csv", low_memory=False)
    before = len(frame)
    frame["searchDate"] = pd.to_datetime(frame["searchDate"], errors="coerce")
    frame["flightDate"] = pd.to_datetime(frame["flightDate"], errors="coerce")
    frame["DAYS_UNTIL_DEPARTURE"] = (frame["flightDate"] - frame["searchDate"]).dt.days
    valid = (
        frame["searchDate"].notna() & frame["flightDate"].notna()
        & frame["DAYS_UNTIL_DEPARTURE"].between(1, 60)
        & frame["totalFare"].gt(0) & frame["baseFare"].ge(0)
        & frame["baseFare"].le(frame["totalFare"])
        & frame["segmentsAirlineCode"].eq("AA")
        & (frame["startingAirport"].eq("DFW") | frame["destinationAirport"].eq("DFW"))
        & frame["isNonStop"].eq(True)
        & frame["segmentsCabinCode"].eq("coach")
    )
    invalid_rows = int((~valid).sum())
    frame = frame.loc[valid].drop_duplicates().copy()
    removed_duplicates = before - invalid_rows - len(frame)
    frame.to_csv(OUTPUT_DIR / f"{split}.csv", index=False)
    audit_rows.append({"split": split, "input_rows": before, "invalid_rows": invalid_rows, "duplicate_rows": removed_duplicates, "output_rows": len(frame)})

cleaning_audit = pd.DataFrame(audit_rows)
cleaning_audit.to_csv(REPORT_DIR / "cleaning_audit.csv", index=False)
display(cleaning_audit)
'''),
    code('''
# 1.4 Training-only quality report
train = pd.read_csv(OUTPUT_DIR / "train.csv", low_memory=False)
quality = pd.DataFrame({
    "dtype": train.dtypes.astype(str),
    "missing_rate": train.isna().mean(),
    "unique_values": train.nunique(dropna=False),
}).sort_values("missing_rate", ascending=False)
display(quality)
quality.to_csv(REPORT_DIR / "training_quality_report.csv")
assert train["isRefundable"].nunique() == 1
assert train["isNonStop"].nunique() == 1
'''),
])


write("02_detailed_eda.ipynb", [
    md('''
# 02. Detailed Training-Only EDA

This notebook answers business questions using only the training search dates. Validation and holdout are not used to choose transformations or routes.

Questions include fare behavior by booking horizon, route, departure time, weekday, basic economy, equipment, displayed availability, and search date.
'''),
    code("# 2.1 Imports and training data\n" + setup + '''
import matplotlib.pyplot as plt
import seaborn as sns
DATA = PROJECT_ROOT / "data" / "interim" / "aa_dfw_cleaned"
REPORT_DIR = PROJECT_ROOT / "reports" / "aa_dfw" / "eda"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
train = pd.read_csv(DATA / "train.csv", low_memory=False, parse_dates=["searchDate", "flightDate"])
train["ROUTE"] = train["startingAirport"] + "_" + train["destinationAirport"]
print(f"Training quotes: {len(train):,}")
'''),
    code('''
# 2.2 Target distribution
display(train["totalFare"].describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).to_frame())
sample = train.sample(min(150_000, len(train)), random_state=42)
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.histplot(sample["totalFare"].clip(upper=sample["totalFare"].quantile(.99)), bins=70, ax=axes[0])
sns.histplot(np.log1p(sample["totalFare"]), bins=70, ax=axes[1])
axes[0].set_title("Total fare, capped at training 99th percentile"); axes[1].set_title("log1p(total fare)")
plt.tight_layout(); plt.show()
'''),
    code('''
# 2.3 Fare by days until departure
horizon = train.groupby("DAYS_UNTIL_DEPARTURE", as_index=False).agg(quotes=("legId","size"), median_fare=("totalFare","median"), mean_fare=("totalFare","mean"))
display(horizon.head())
plt.figure(figsize=(13,5)); plt.plot(horizon.DAYS_UNTIL_DEPARTURE,horizon.median_fare,label="Median"); plt.plot(horizon.DAYS_UNTIL_DEPARTURE,horizon.mean_fare,label="Mean"); plt.xlabel("Days until departure"); plt.ylabel("Fare ($)"); plt.title("AA/DFW nonstop fare by booking horizon"); plt.legend(); plt.show()
'''),
    code('''
# 2.4 Route coverage and fares
route_summary = train.groupby("ROUTE",as_index=False).agg(quotes=("legId","size"),unique_legs=("legId","nunique"),median_fare=("totalFare","median"),mean_fare=("totalFare","mean"),median_distance=("totalTravelDistance","median")).sort_values("quotes",ascending=False)
display(route_summary)
'''),
    code('''
# 2.5 Product, availability, and equipment
for field in ["isBasicEconomy","seatsRemaining","segmentsEquipmentDescription","segmentsCabinCode"]:
    summary=train.groupby(field,dropna=False).agg(quotes=("legId","size"),median_fare=("totalFare","median"),mean_fare=("totalFare","mean")).sort_values("quotes",ascending=False)
    print(field); display(summary.head(20))
'''),
    code('''
# 2.6 Search/flight calendar and local departure hour
train["FLIGHT_DAY_OF_WEEK"] = train["flightDate"].dt.day_name()
train["FLIGHT_MONTH"] = train["flightDate"].dt.month
train["DEPARTURE_HOUR_LOCAL"] = pd.to_numeric(train["segmentsDepartureTimeRaw"].str.slice(11,13),errors="coerce")
calendar = train.groupby(["FLIGHT_DAY_OF_WEEK","DEPARTURE_HOUR_LOCAL"],as_index=False).agg(quotes=("legId","size"),median_fare=("totalFare","median"))
display(calendar.head())
'''),
    code('''
# 2.7 Save EDA reports and conclusions
horizon.to_csv(REPORT_DIR / "fare_by_booking_horizon.csv",index=False)
route_summary.to_csv(REPORT_DIR / "route_summary.csv",index=False)
calendar.to_csv(REPORT_DIR / "fare_by_weekday_departure_hour.csv",index=False)
print("Conclusions to verify from displayed outputs:")
print("1. Booking horizon replaces quarter as the central temporal predictor.")
print("2. Route, local departure time, product type, duration, and equipment are available before pricing.")
print("3. baseFare is target leakage for totalFare; legId is an identifier.")
print("4. isNonStop, isRefundable, airline, and coach cabin are constants after scoping.")
'''),
])


write("03_feature_engineering_encoding.ipynb", [
    md('''
# 03. Feature Engineering and Leakage Audit

All transformations are explicit. Route-distance imputation and rare-category rules are learned from training only, then applied unchanged to validation and holdout.
'''),
    code("# 3.1 Imports and data\n" + setup + '''
INPUT = PROJECT_ROOT / "data" / "interim" / "aa_dfw_cleaned"
OUTPUT = PROJECT_ROOT / "data" / "processed" / "aa_dfw_model"
REPORT_DIR = PROJECT_ROOT / "reports" / "aa_dfw" / "features"
OUTPUT.mkdir(parents=True,exist_ok=True); REPORT_DIR.mkdir(parents=True,exist_ok=True)
train=pd.read_csv(INPUT/"train.csv",low_memory=False,parse_dates=["searchDate","flightDate"])
validation=pd.read_csv(INPUT/"validation.csv",low_memory=False,parse_dates=["searchDate","flightDate"])
holdout=pd.read_csv(INPUT/"holdout.csv",low_memory=False,parse_dates=["searchDate","flightDate"])
'''),
    code('''
# 3.2 Self-contained feature construction
def add_features(frame):
    result=frame.copy()
    result["ROUTE"]=result["startingAirport"]+"_"+result["destinationAirport"]
    result["DAYS_UNTIL_DEPARTURE"]=(result["flightDate"]-result["searchDate"]).dt.days
    result["FLIGHT_MONTH"]=result["flightDate"].dt.month.astype(str)
    result["FLIGHT_DAY_OF_WEEK"]=result["flightDate"].dt.day_name()
    result["SEARCH_DAY_OF_WEEK"]=result["searchDate"].dt.day_name()
    result["DEPARTURE_HOUR_LOCAL"]=pd.to_numeric(result["segmentsDepartureTimeRaw"].str.slice(11,13),errors="coerce")
    result["ARRIVAL_HOUR_LOCAL"]=pd.to_numeric(result["segmentsArrivalTimeRaw"].str.slice(11,13),errors="coerce")
    result["DEPARTURE_TIME_GROUP"]=pd.cut(result["DEPARTURE_HOUR_LOCAL"],[-1,5,11,17,23],labels=["Overnight","Morning","Afternoon","Evening"]).astype(str)
    result["IS_WEEKEND_DEPARTURE"]=result["flightDate"].dt.dayofweek.ge(5).astype(int)
    result["TRAVEL_DURATION_MINUTES"]=pd.to_timedelta(result["travelDuration"]).dt.total_seconds()/60
    return result
train=add_features(train); validation=add_features(validation); holdout=add_features(holdout)
'''),
    code('''
# 3.3 Training-only imputation and route-volume scope
route_distance=train.groupby("ROUTE")["totalTravelDistance"].median()
global_distance=train["totalTravelDistance"].median()
equipment_fill="UNKNOWN"
route_counts=train["ROUTE"].value_counts()
retained_routes=route_counts[route_counts>=1_000].index
for frame in [train,validation,holdout]:
    frame["totalTravelDistance"]=frame["totalTravelDistance"].fillna(frame["ROUTE"].map(route_distance)).fillna(global_distance)
    frame["segmentsEquipmentDescription"]=frame["segmentsEquipmentDescription"].fillna(equipment_fill)
    frame["ROUTE"]=frame["ROUTE"].where(frame["ROUTE"].isin(retained_routes),"OTHER_ROUTE")
'''),
    code('''
# 3.4 Define deployable, optional offer-detail, target, and excluded fields
categorical_features=["startingAirport","destinationAirport","ROUTE","FLIGHT_MONTH","FLIGHT_DAY_OF_WEEK","SEARCH_DAY_OF_WEEK","DEPARTURE_TIME_GROUP","segmentsEquipmentDescription"]
numeric_features=["DAYS_UNTIL_DEPARTURE","DEPARTURE_HOUR_LOCAL","ARRIVAL_HOUR_LOCAL","TRAVEL_DURATION_MINUTES","totalTravelDistance"]
binary_features=["isBasicEconomy","IS_WEEKEND_DEPARTURE"]
optional_offer_features=["fareBasisCode","seatsRemaining"]
target="totalFare"
excluded_columns=["baseFare","totalFare","legId","isNonStop","isRefundable","segmentsAirlineCode","segmentsAirlineName","segmentsCabinCode","elapsedDays"]
model_features=categorical_features+numeric_features+binary_features
assert not set(excluded_columns).intersection(model_features)
print("Core deployable features:",model_features)
print("Optional offer-detail experiment:",optional_offer_features)
'''),
    code('''
# 3.5 Correlation, constants, missingness, and leakage audit
correlation=train[numeric_features+[target]].corr()
constants=train.nunique(dropna=False).loc[lambda s:s<=1]
missing=train[model_features+[target]].isna().mean().sort_values(ascending=False)
leakage_audit=pd.DataFrame([
 {"column":"totalFare","classification":"target","action":"never include in X"},
 {"column":"baseFare","classification":"direct component of totalFare","action":"exclude"},
 {"column":"legId","classification":"identifier repeated across searches","action":"exclude"},
 {"column":"fareBasisCode","classification":"offer detail unavailable to ordinary user","action":"optional enriched model only"},
 {"column":"seatsRemaining","classification":"displayed availability, often capped","action":"optional enriched model only"},
 {"column":"isNonStop/isRefundable/airline/cabin","classification":"constant after scope","action":"exclude"},
])
display(correlation.round(3)); display(constants); display(missing.to_frame("missing_rate")); display(leakage_audit)
assert missing.sum()==0
correlation.to_csv(REPORT_DIR/"numeric_correlation.csv")
leakage_audit.to_csv(REPORT_DIR/"leakage_audit.csv",index=False)
'''),
    code('''
# 3.6 Save model-ready chronological CSVs
output_columns=["searchDate","flightDate","legId"]+model_features+optional_offer_features+[target]
train[output_columns].to_csv(OUTPUT/"train.csv",index=False)
validation[output_columns].to_csv(OUTPUT/"validation.csv",index=False)
holdout[output_columns].to_csv(OUTPUT/"holdout_untouched.csv",index=False)
pd.DataFrame({"feature":model_features}).to_csv(REPORT_DIR/"core_model_features.csv",index=False)
print(len(train),len(validation),len(holdout))
'''),
])


model_setup = '''
from pathlib import Path
import time, json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
PROJECT_ROOT=Path.cwd().resolve(); PROJECT_ROOT=PROJECT_ROOT.parent if PROJECT_ROOT.name=="notebooks" else PROJECT_ROOT
DATA=PROJECT_ROOT/"data"/"processed"/"aa_dfw_model"
REPORTS=PROJECT_ROOT/"reports"/"aa_dfw"/"models"; REPORTS.mkdir(parents=True,exist_ok=True)
train_full=pd.read_csv(DATA/"train.csv",low_memory=False)
validation=pd.read_csv(DATA/"validation.csv",low_memory=False)
'''


write("04_business_baselines.ipynb", [
    md('''# 04. Business Baselines

Simple medians establish whether machine learning adds value. All lookup tables are learned from training only and use global fallback for unseen validation combinations.'''),
    code("# 4.1 Imports and data\n"+model_setup),
    code('''
# 4.2 Evaluation helper
y=validation.totalFare
def evaluate(name,prediction):
    p=np.clip(np.asarray(prediction),0,None)
    return {"model":name,"mae":mean_absolute_error(y,p),"rmse":mean_squared_error(y,p,squared=False),"r2":r2_score(y,p),"wape":np.abs(y-p).sum()/y.sum()}
results=[]
'''),
    code('''
# 4.3 Global training median
global_median=train_full.totalFare.median()
results.append(evaluate("Global median",np.repeat(global_median,len(validation))))
'''),
    code('''
# 4.4 Route median
route_median=train_full.groupby("ROUTE").totalFare.median()
pred=validation.ROUTE.map(route_median).fillna(global_median)
results.append(evaluate("Route median",pred))
'''),
    code('''
# 4.5 Booking-horizon median
day_median=train_full.groupby("DAYS_UNTIL_DEPARTURE").totalFare.median()
pred=validation.DAYS_UNTIL_DEPARTURE.map(day_median).fillna(global_median)
results.append(evaluate("Days-ahead median",pred))
'''),
    code('''
# 4.6 Route × booking-week median with hierarchical fallback
train_full["BOOKING_WEEK"]=(train_full.DAYS_UNTIL_DEPARTURE.sub(1)//7).astype(int)
validation["BOOKING_WEEK"]=(validation.DAYS_UNTIL_DEPARTURE.sub(1)//7).astype(int)
lookup=train_full.groupby(["ROUTE","BOOKING_WEEK"]).totalFare.median()
keys=pd.MultiIndex.from_frame(validation[["ROUTE","BOOKING_WEEK"]])
pred=pd.Series(lookup.reindex(keys).to_numpy(),index=validation.index).fillna(validation.ROUTE.map(route_median)).fillna(global_median)
results.append(evaluate("Route × booking-week median",pred))
baseline_results=pd.DataFrame(results).sort_values("mae")
display(baseline_results); baseline_results.to_csv(REPORTS/"baseline_validation_metrics.csv",index=False)
'''),
])


write("05_linear_regression_regularization.ipynb", [
    md('''# 05. Linear Regression and Regularization

These transparent models are benchmarks. Development sampling is explicit; validation remains complete. Raw- and log-target models are separate experiments.'''),
    code("# 5.1 Imports and data\n"+model_setup+'''\nfrom sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge,SGDRegressor
'''),
    code('''
# 5.2 Deterministic development sample and features
max_rows=500_000
train=train_full.sample(min(max_rows,len(train_full)),random_state=42).copy()
categorical=["ROUTE","FLIGHT_MONTH","FLIGHT_DAY_OF_WEEK","SEARCH_DAY_OF_WEEK","DEPARTURE_TIME_GROUP","segmentsEquipmentDescription"]
numeric=["DAYS_UNTIL_DEPARTURE","DEPARTURE_HOUR_LOCAL","ARRIVAL_HOUR_LOCAL","TRAVEL_DURATION_MINUTES","totalTravelDistance","isBasicEconomy","IS_WEEKEND_DEPARTURE"]
features=categorical+numeric
preprocessor=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=True),categorical),("num",StandardScaler(),numeric)])
X_train=preprocessor.fit_transform(train[features]); X_val=preprocessor.transform(validation[features])
y_train=train.totalFare; y_val=validation.totalFare
print(X_train.shape,X_val.shape)
'''),
    code('''
# 5.3 Evaluation and Ridge on dollar target
results=[]; predictions={}
def evaluate(name,p):
    p=np.clip(np.asarray(p),0,None); predictions[name]=p
    results.append({"model":name,"mae":mean_absolute_error(y_val,p),"rmse":mean_squared_error(y_val,p,squared=False),"r2":r2_score(y_val,p)})
ridge=Ridge(alpha=10,solver="lsqr"); started=time.perf_counter(); ridge.fit(X_train,y_train); evaluate("Ridge dollars",ridge.predict(X_val)); print(time.perf_counter()-started)
'''),
    code('''
# 5.4 Ridge on log target
ridge_log=Ridge(alpha=10,solver="lsqr"); started=time.perf_counter(); ridge_log.fit(X_train,np.log1p(y_train)); evaluate("Ridge log target",np.expm1(ridge_log.predict(X_val))); print(time.perf_counter()-started)
'''),
    code('''
# 5.5 Robust stochastic linear model
sgd=SGDRegressor(loss="huber",alpha=1e-5,max_iter=1000,early_stopping=True,random_state=42); started=time.perf_counter(); sgd.fit(X_train,y_train); evaluate("SGD Huber",sgd.predict(X_val)); print(time.perf_counter()-started)
linear_results=pd.DataFrame(results).sort_values("mae"); display(linear_results); linear_results.to_csv(REPORTS/"linear_validation_metrics.csv",index=False)
'''),
])


write("06_tree_based_regression.ipynb", [
    md('''# 06. Tree-Based Model Comparison

CatBoost, XGBoost, and LightGBM are trained one at a time in separate cells. All use the same deployable feature set, chronological validation data, MAE-oriented objectives, early stopping, prediction calibration plots, and model-specific importance.'''),
    code("# 6.1 Imports and data\n"+model_setup+'''\nimport matplotlib.pyplot as plt
from catboost import CatBoostRegressor,Pool
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor,early_stopping,log_evaluation
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
'''),
    code('''
# 6.2 Development sample, features, and shared evaluation
max_rows=1_000_000
train=train_full.sample(min(max_rows,len(train_full)),random_state=42).copy()
categorical=["startingAirport","destinationAirport","ROUTE","FLIGHT_MONTH","FLIGHT_DAY_OF_WEEK","SEARCH_DAY_OF_WEEK","DEPARTURE_TIME_GROUP","segmentsEquipmentDescription"]
numeric=["DAYS_UNTIL_DEPARTURE","DEPARTURE_HOUR_LOCAL","ARRIVAL_HOUR_LOCAL","TRAVEL_DURATION_MINUTES","totalTravelDistance","isBasicEconomy","IS_WEEKEND_DEPARTURE"]
features=categorical+numeric
for frame in [train,validation]:
    for column in categorical: frame[column]=frame[column].fillna("UNKNOWN").astype(str)
X_train=train[features]; X_val=validation[features]; y_train=train.totalFare; y_val=validation.totalFare
results=[]; predictions={}; models={}
def evaluate(name,p,runtime,best_iteration):
    p=np.clip(np.asarray(p),0,None); predictions[name]=p
    row={"model":name,"mae":mean_absolute_error(y_val,p),"rmse":mean_squared_error(y_val,p,squared=False),"r2":r2_score(y_val,p),"runtime_seconds":runtime,"best_iteration":best_iteration}; results.append(row); return row
'''),
    code('''
# 6.3 Train CatBoost
cat_indices=[features.index(c) for c in categorical]
train_pool=Pool(X_train,y_train,cat_features=cat_indices); validation_pool=Pool(X_val,y_val,cat_features=cat_indices)
catboost=CatBoostRegressor(iterations=1500,depth=9,learning_rate=.05,loss_function="MAE",eval_metric="MAE",random_seed=42,allow_writing_files=False)
started=time.perf_counter(); catboost.fit(train_pool,eval_set=validation_pool,early_stopping_rounds=100,verbose=100)
display(pd.DataFrame([evaluate("CatBoost",catboost.predict(validation_pool),time.perf_counter()-started,catboost.get_best_iteration())])); models["CatBoost"]=catboost
'''),
    code('''
# 6.4 Encode categories for XGBoost and LightGBM
encoder=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=True),categorical),("num","passthrough",numeric)])
X_train_encoded=encoder.fit_transform(X_train); X_val_encoded=encoder.transform(X_val)
print(X_train_encoded.shape,X_val_encoded.shape)
'''),
    code('''
# 6.5 Train XGBoost
xgboost=XGBRegressor(n_estimators=1800,learning_rate=.05,max_depth=9,min_child_weight=20,subsample=.85,colsample_bytree=.85,objective="reg:absoluteerror",eval_metric="mae",tree_method="hist",early_stopping_rounds=100,random_state=42,n_jobs=-1)
started=time.perf_counter(); xgboost.fit(X_train_encoded,y_train,eval_set=[(X_val_encoded,y_val)],verbose=100)
display(pd.DataFrame([evaluate("XGBoost",xgboost.predict(X_val_encoded),time.perf_counter()-started,xgboost.best_iteration)])); models["XGBoost"]=xgboost
'''),
    code('''
# 6.6 Train LightGBM
lightgbm=LGBMRegressor(n_estimators=1800,learning_rate=.05,num_leaves=127,min_child_samples=100,subsample=.85,colsample_bytree=.85,objective="l1",random_state=42,n_jobs=-1,verbosity=-1)
started=time.perf_counter(); lightgbm.fit(X_train_encoded,y_train,eval_set=[(X_val_encoded,y_val)],eval_metric="l1",callbacks=[early_stopping(100),log_evaluation(100)])
display(pd.DataFrame([evaluate("LightGBM",lightgbm.predict(X_val_encoded),time.perf_counter()-started,lightgbm.best_iteration_)])); models["LightGBM"]=lightgbm
'''),
    code('''
# 6.7 Compare validation metrics and calibration
tree_results=pd.DataFrame(results).sort_values("mae").reset_index(drop=True); display(tree_results); tree_results.to_csv(REPORTS/"tree_validation_metrics.csv",index=False)
fig,axes=plt.subplots(1,len(predictions),figsize=(6*len(predictions),5),sharex=True,sharey=True,constrained_layout=True)
fig.patch.set_facecolor("white")
plot_positions=np.random.default_rng(42).choice(len(validation),size=min(100_000,len(validation)),replace=False)
limit=np.quantile(y_val.iloc[plot_positions],.99)
for axis,(name,pred) in zip(np.atleast_1d(axes),predictions.items()):
    axis.set_facecolor("#F7F9FC")
    density=axis.hexbin(y_val.iloc[plot_positions],pred[plot_positions],gridsize=48,mincnt=1,bins="log",cmap="Blues",linewidths=0,alpha=.95)
    axis.plot([0,limit],[0,limit],color="#D55E00",linestyle="--",linewidth=1.8,label="Perfect prediction")
    axis.set(xlim=(0,limit),ylim=(0,limit),title=name,xlabel="Observed fare ($)",ylabel="Predicted fare ($)")
    axis.grid(color="#D9E2EC",linewidth=.7,alpha=.55)
    axis.legend(loc="upper left",frameon=True,facecolor="white")
fig.colorbar(density,ax=np.atleast_1d(axes),label="Log quote density",shrink=.82,pad=.02)
plt.show()
'''),
    code('''
# 6.8 Feature importance and winner
encoded_names=encoder.get_feature_names_out()
tables={"CatBoost":pd.DataFrame({"feature":features,"importance":catboost.get_feature_importance()}),"XGBoost":pd.DataFrame({"feature":encoded_names,"importance":xgboost.feature_importances_}),"LightGBM":pd.DataFrame({"feature":encoded_names,"importance":lightgbm.feature_importances_})}
for name,table in tables.items():
    table.sort_values("importance",ascending=False).to_csv(REPORTS/f"{name.lower()}_feature_importance.csv",index=False)
    print(name); display(table.nlargest(15,"importance"))
winner=tree_results.iloc[0].to_dict()
selection={"selected_model":winner["model"],"metric":"validation MAE","mae":float(winner["mae"]),"best_iteration":int(winner["best_iteration"]),"features":features,"holdout_used":False}
with open(REPORTS/"selected_tree_model.json","w",encoding="utf-8") as f: json.dump(selection,f,indent=2)
print(json.dumps(selection,indent=2))
'''),
])


write("07_hyperparameter_tuning.ipynb", [
    md('''# 07. Winner-Only Hyperparameter Tuning

Read notebook 06's winner and tune only that algorithm with a small auditable search. Do not use the holdout.'''),
    code("# 7.1 Imports, data, and frozen winner\n"+model_setup+'''\nfrom catboost import CatBoostRegressor,Pool
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor,early_stopping,log_evaluation
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
with open(REPORTS/"selected_tree_model.json",encoding="utf-8") as f: selection=json.load(f)
selected=selection["selected_model"]; print("Tuning",selected)
'''),
    code('''
# 7.2 Features and model-specific search spaces
categorical=["startingAirport","destinationAirport","ROUTE","FLIGHT_MONTH","FLIGHT_DAY_OF_WEEK","SEARCH_DAY_OF_WEEK","DEPARTURE_TIME_GROUP","segmentsEquipmentDescription"]
numeric=["DAYS_UNTIL_DEPARTURE","DEPARTURE_HOUR_LOCAL","ARRIVAL_HOUR_LOCAL","TRAVEL_DURATION_MINUTES","totalTravelDistance","isBasicEconomy","IS_WEEKEND_DEPARTURE"]
features=categorical+numeric
train=train_full.sample(min(1_200_000,len(train_full)),random_state=42).copy()
for frame in [train,validation]:
    for c in categorical: frame[c]=frame[c].fillna("UNKNOWN").astype(str)
spaces={"CatBoost":[{"depth":7,"learning_rate":.06},{"depth":9,"learning_rate":.04},{"depth":10,"learning_rate":.03}],"XGBoost":[{"max_depth":7,"learning_rate":.06,"min_child_weight":20},{"max_depth":9,"learning_rate":.04,"min_child_weight":40},{"max_depth":11,"learning_rate":.03,"min_child_weight":60}],"LightGBM":[{"num_leaves":63,"learning_rate":.06},{"num_leaves":127,"learning_rate":.04},{"num_leaves":255,"learning_rate":.03}]}
encoder=None
if selected!="CatBoost":
    encoder=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=True),categorical),("num","passthrough",numeric)])
    Xt=encoder.fit_transform(train[features]); Xv=encoder.transform(validation[features])
'''),
    code('''
# 7.3 Manual chronological validation search
rows=[]
for params in spaces[selected]:
    started=time.perf_counter()
    if selected=="CatBoost":
        ci=[features.index(c) for c in categorical]; tr=Pool(train[features],train.totalFare,cat_features=ci); va=Pool(validation[features],validation.totalFare,cat_features=ci)
        model=CatBoostRegressor(iterations=1800,loss_function="MAE",random_seed=42,allow_writing_files=False,**params); model.fit(tr,eval_set=va,early_stopping_rounds=100,verbose=False); pred=model.predict(va); best=model.get_best_iteration()
    elif selected=="XGBoost":
        model=XGBRegressor(n_estimators=2000,objective="reg:absoluteerror",tree_method="hist",subsample=.85,colsample_bytree=.85,early_stopping_rounds=100,random_state=42,n_jobs=-1,**params); model.fit(Xt,train.totalFare,eval_set=[(Xv,validation.totalFare)],verbose=False); pred=model.predict(Xv); best=model.best_iteration
    else:
        model=LGBMRegressor(n_estimators=2000,objective="l1",random_state=42,n_jobs=-1,verbosity=-1,**params); model.fit(Xt,train.totalFare,eval_set=[(Xv,validation.totalFare)],callbacks=[early_stopping(100,verbose=False),log_evaluation(0)]); pred=model.predict(Xv); best=model.best_iteration_
    rows.append({**params,"mae":mean_absolute_error(validation.totalFare,np.clip(pred,0,None)),"best_iteration":best,"runtime_seconds":time.perf_counter()-started})
tuning=pd.DataFrame(rows).sort_values("mae"); display(tuning); tuning.to_csv(REPORTS/f"{selected.lower()}_tuning.csv",index=False)
'''),
    code('''
# 7.4 Freeze configuration
best=tuning.iloc[0].to_dict()
parameter_names=list(spaces[selected][0])
integer_parameters={"depth","max_depth","min_child_weight","num_leaves"}
params={k:(int(best[k]) if k in integer_parameters else float(best[k])) for k in parameter_names}
final_tree_count=int(best["best_iteration"])+1
params["iterations" if selected=="CatBoost" else "n_estimators"]=final_tree_count
config={"model":selected,"parameters":params,"categorical_features":categorical,"numeric_features":numeric,"target":"totalFare","scope":"AA DFW nonstop coach","holdout_used":False}
with open(REPORTS/"best_tree_config.json","w",encoding="utf-8") as f: json.dump(config,f,indent=2)
print(f"Selected validation MAE: ${best['mae']:.2f}")
print(f"Best zero-based iteration: {int(best['best_iteration'])}")
print(f"Trees saved for final training: {final_tree_count}")
print(json.dumps(config,indent=2))
'''),
])


write("08_explainability_error_analysis.ipynb", [
    md('''# 08. Explainability and Validation Error Analysis

Retrain the frozen winner on all training quotes, inspect global importance, calibration, and errors by route, booking horizon, basic economy, weekday, and departure time. This notebook still does not load holdout.'''),
    code("# 8.1 Load training, validation, and frozen config\n"+model_setup+'''\nimport matplotlib.pyplot as plt
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
with open(REPORTS/"best_tree_config.json",encoding="utf-8") as f: config=json.load(f)
'''),
    code('''
# 8.2 Fit selected model and predict validation
categorical=config["categorical_features"]; numeric=config["numeric_features"]; features=categorical+numeric; encoder=None
for frame in [train_full,validation]:
    for c in categorical: frame[c]=frame[c].fillna("UNKNOWN").astype(str)
p=config["parameters"]
if config["model"]=="CatBoost":
    ci=[features.index(c) for c in categorical]; model=CatBoostRegressor(**p,loss_function="MAE",random_seed=42,verbose=100,allow_writing_files=False); model.fit(train_full[features],train_full.totalFare,cat_features=ci); pred=model.predict(validation[features]); names=features; importance=model.get_feature_importance()
else:
    encoder=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=True),categorical),("num","passthrough",numeric)]); Xt=encoder.fit_transform(train_full[features]); Xv=encoder.transform(validation[features])
    model=XGBRegressor(**p,objective="reg:absoluteerror",tree_method="hist",random_state=42,n_jobs=-1) if config["model"]=="XGBoost" else LGBMRegressor(**p,objective="l1",random_state=42,n_jobs=-1,verbosity=-1)
    model.fit(Xt,train_full.totalFare); pred=model.predict(Xv); names=encoder.get_feature_names_out(); importance=model.feature_importances_
validation["PREDICTION"]=np.clip(pred,0,None); validation["RESIDUAL"]=validation.totalFare-validation.PREDICTION; validation["ABS_ERROR"]=validation.RESIDUAL.abs()
'''),
    code('''
# 8.3 Importance and calibration
importance_table=pd.DataFrame({"feature":names,"importance":importance}).sort_values("importance",ascending=False); display(importance_table.head(25)); importance_table.to_csv(REPORTS/"final_candidate_importance.csv",index=False)
validation["PREDICTION_DECILE"]=pd.qcut(validation.PREDICTION,10,duplicates="drop")
calibration=validation.groupby("PREDICTION_DECILE",observed=True).agg(mean_prediction=("PREDICTION","mean"),mean_actual=("totalFare","mean"),quotes=("legId","size")).reset_index(); display(calibration)
plt.plot(calibration.mean_prediction,calibration.mean_actual,"o-"); limit=max(calibration.mean_prediction.max(),calibration.mean_actual.max()); plt.plot([0,limit],[0,limit],"r--"); plt.xlabel("Mean predicted fare"); plt.ylabel("Mean observed fare"); plt.title("Validation calibration"); plt.show()
'''),
    code('''
# 8.4 Segment errors
def segment_error(column):
    return validation.groupby(column,observed=True).agg(quotes=("legId","size"),mae=("ABS_ERROR","mean"),bias=("RESIDUAL",lambda x:-x.mean())).reset_index().sort_values("mae",ascending=False)
for field in ["ROUTE","DAYS_UNTIL_DEPARTURE","isBasicEconomy","FLIGHT_DAY_OF_WEEK","DEPARTURE_TIME_GROUP"]:
    print(field); display(segment_error(field).head(30))
validation.nlargest(100,"ABS_ERROR").to_csv(REPORTS/"worst_validation_quotes.csv",index=False)
'''),
])


write("09_final_holdout.ipynb", [
    md('''# 09. Final Untouched Holdout Evaluation

Run only after notebooks 00–08 are approved. The latest search dates are opened once. Do not tune after viewing these metrics.'''),
    code('''
# 9.1 Imports and frozen inputs
from pathlib import Path
import json,joblib
import numpy as np,pandas as pd
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
PROJECT_ROOT=Path.cwd().resolve(); PROJECT_ROOT=PROJECT_ROOT.parent if PROJECT_ROOT.name=="notebooks" else PROJECT_ROOT
DATA=PROJECT_ROOT/"data"/"processed"/"aa_dfw_model"; REPORTS=PROJECT_ROOT/"reports"/"aa_dfw"/"models"; ARTIFACTS=PROJECT_ROOT/"artifacts"; ARTIFACTS.mkdir(exist_ok=True)
train=pd.read_csv(DATA/"train.csv",low_memory=False); validation=pd.read_csv(DATA/"validation.csv",low_memory=False); holdout=pd.read_csv(DATA/"holdout_untouched.csv",low_memory=False)
development=pd.concat([train,validation],ignore_index=True)
with open(REPORTS/"best_tree_config.json",encoding="utf-8") as f: config=json.load(f)
'''),
    code('''
# 9.2 Fit frozen model and evaluate once
categorical=config["categorical_features"]; numeric=config["numeric_features"]; features=categorical+numeric; encoder=None
for frame in [development,holdout]:
    for c in categorical: frame[c]=frame[c].fillna("UNKNOWN").astype(str)
p=config["parameters"]
if config["model"]=="CatBoost":
    ci=[features.index(c) for c in categorical]; model=CatBoostRegressor(**p,loss_function="MAE",random_seed=42,verbose=100,allow_writing_files=False); model.fit(development[features],development.totalFare,cat_features=ci); pred=model.predict(holdout[features])
else:
    encoder=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=True),categorical),("num","passthrough",numeric)]); Xd=encoder.fit_transform(development[features]); Xh=encoder.transform(holdout[features])
    model=XGBRegressor(**p,objective="reg:absoluteerror",tree_method="hist",random_state=42,n_jobs=-1) if config["model"]=="XGBoost" else LGBMRegressor(**p,objective="l1",random_state=42,n_jobs=-1,verbosity=-1)
    model.fit(Xd,development.totalFare); pred=model.predict(Xh)
pred=np.clip(pred,0,None)
metrics={"model":config["model"],"mae":mean_absolute_error(holdout.totalFare,pred),"rmse":mean_squared_error(holdout.totalFare,pred,squared=False),"r2":r2_score(holdout.totalFare,pred),"wape":np.abs(holdout.totalFare-pred).sum()/holdout.totalFare.sum()}
display(pd.DataFrame([metrics])); pd.DataFrame([metrics]).to_csv(REPORTS/"final_holdout_metrics.csv",index=False)
joblib.dump({"model":model,"encoder":encoder,"config":config},ARTIFACTS/"aa_dfw_fare_model.joblib")
'''),
    md('''## 9.3 Decision rule

Approve deployment only if the frozen model beats the strongest baseline and has acceptable calibration and route/horizon stability. Otherwise document rejection; never reuse this holdout for tuning.'''),
])


write("10_aws_export.ipynb", [
    md('''# 10. AWS Artifact Export

Safe dry run by default. It packages only the new AA/DFW model artifacts and never uploads raw Expedia data.'''),
    code('''
# 10.1 Configuration
from pathlib import Path
import hashlib,json
PROJECT_ROOT=Path.cwd().resolve(); PROJECT_ROOT=PROJECT_ROOT.parent if PROJECT_ROOT.name=="notebooks" else PROJECT_ROOT
AWS_BUCKET="replace-with-your-bucket"; AWS_PREFIX="aa-dfw-fare-model"; AWS_REGION="us-east-1"; EXECUTE_UPLOAD=False
'''),
    code('''
# 10.2 Explicit allowlist
candidates=[PROJECT_ROOT/"pyproject.toml",PROJECT_ROOT/"uv.lock",PROJECT_ROOT/"reports"/"aa_dfw"/"models"/"best_tree_config.json",PROJECT_ROOT/"reports"/"aa_dfw"/"models"/"final_holdout_metrics.csv",PROJECT_ROOT/"artifacts"/"aa_dfw_fare_model.joblib"]
artifacts=[{"path":p,"size_bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in candidates if p.exists()]
display([{**a,"path":str(a["path"].relative_to(PROJECT_ROOT))} for a in artifacts])
'''),
    code('''
# 10.3 Dry run or deliberate upload
if not EXECUTE_UPLOAD:
    print("DRY RUN: nothing uploaded.")
else:
    if AWS_BUCKET=="replace-with-your-bucket": raise ValueError("Set AWS_BUCKET first")
    import boto3
    s3=boto3.client("s3",region_name=AWS_REGION)
    for artifact in artifacts:
        key=f"{AWS_PREFIX}/{artifact['path'].relative_to(PROJECT_ROOT).as_posix()}"; s3.upload_file(str(artifact["path"]),AWS_BUCKET,key); print(key)
'''),
])

print("Rebuilt notebooks 00-10 for the AA/DFW Expedia fare project.")
