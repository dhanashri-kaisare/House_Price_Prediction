import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_DATA_CANDIDATES = [
    Path("Bengaluru_House_Data.csv"),
    Path("data/Bengaluru_House_Data.csv"),
]
CLEANED_DATA_PATH = Path("data/cleaned_bengaluru_housing.csv")
MODEL_ARTIFACT_PATH = Path("artifacts/model_bundle.joblib")
METRICS_PATH = Path("artifacts/metrics.json")

def find_raw_csv() -> Path:
    matches = sorted(Path(".").glob("Bengaluru_House_Data*.csv")) + sorted(
        Path("data").glob("Bengaluru_House_Data*.csv")
    )
    if matches:
        return matches[0]
    raise FileNotFoundError(
        "Could not find any Bengaluru_House_Data*.csv file in root or data/ directory."
    )


def parse_total_sqft(val) -> float | None:
    """Safely parse single numbers or 'min - max' ranges into float sq ft."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if "-" in s:
        parts = s.split("-")
        if len(parts) == 2:
            try:
                return (float(parts[0].strip()) + float(parts[1].strip())) / 2.0
            except ValueError:
                return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def remove_pps_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Keep listings within 1 standard deviation of locality price_per_sqft."""
    cleaned_chunks = []
    for _, subdf in df.groupby("location"):
        mean_pps = subdf["price_per_sqft"].mean()
        std_pps = subdf["price_per_sqft"].std()
        if pd.isna(std_pps) or std_pps == 0:
            cleaned_chunks.append(subdf)
        else:
            filtered = subdf[
                (subdf["price_per_sqft"] > (mean_pps - std_pps))
                & (subdf["price_per_sqft"] <= (mean_pps + std_pps))
            ]
            cleaned_chunks.append(filtered)
    return pd.concat(cleaned_chunks, ignore_index=True)


def remove_bhk_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove properties where n-BHK price_per_sqft is below (n-1)-BHK locality mean."""
    exclude_indices = []
    for _, location_df in df.groupby("location"):
        bhk_stats = {}
        for bhk, bhk_df in location_df.groupby("bhk"):
            bhk_stats[bhk] = {
                "mean": bhk_df["price_per_sqft"].mean(),
                "count": bhk_df.shape[0],
            }
        for bhk, bhk_df in location_df.groupby("bhk"):
            prev_stats = bhk_stats.get(bhk - 1)
            if prev_stats and prev_stats["count"] > 5:
                bad_rows = bhk_df[bhk_df["price_per_sqft"] < prev_stats["mean"]]
                exclude_indices.extend(bad_rows.index.tolist())
    return df.drop(exclude_indices, axis="index").reset_index(drop=True)


def clean_housing_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df = df.dropna(subset=["location", "size", "total_sqft", "bath", "price"]).copy()

    # Extract numeric BHK
    df["bhk"] = df["size"].apply(lambda x: int(str(x).split()[0]))
    df["total_sqft"] = df["total_sqft"].apply(parse_total_sqft)
    df = df.dropna(subset=["total_sqft"]).copy()

    # Group rare localities (<= 10 listings) into 'other'
    df["location"] = df["location"].astype(str).str.strip()
    location_counts = df["location"].value_counts()
    rare_locations = location_counts[location_counts <= 10].index
    df["location"] = df["location"].apply(
        lambda loc: "other" if loc in rare_locations else loc
    )

    # Remove domain anomalies (< 300 sq ft per BHK)
    df = df[(df["total_sqft"] / df["bhk"]) >= 300].copy()

    # Compute price_per_sqft (price is in INR Lakhs)
    df["price_per_sqft"] = (df["price"] * 100000.0) / df["total_sqft"]

    # Statistical & BHK pricing outlier filtering
    df = remove_pps_outliers(df)
    df = remove_bhk_outliers(df)

    # Remove extreme bathroom counts (bath > bhk + 2)
    df = df[df["bath"] < (df["bhk"] + 2)].reset_index(drop=True)
    return df


def build_pipeline(estimator) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "loc",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["location"],
            ),
            ("num", StandardScaler(), ["total_sqft", "bath", "bhk"]),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def main() -> None:
    raw_path = find_raw_csv()
    raw_df = pd.read_csv(raw_path)
    cleaned_df = clean_housing_data(raw_df)

    CLEANED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(CLEANED_DATA_PATH, index=False)

    features = ["location", "total_sqft", "bath", "bhk"]
    X = cleaned_df[features]
    y = cleaned_df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Baseline (Mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, max_depth=18, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.08, max_depth=4, random_state=42
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    trained_pipelines = {}

    print(f"Raw rows: {len(raw_df)} | Cleaned rows: {len(cleaned_df)}")
    print("-" * 72)
    print(f"{'Model':<22} {'CV R²':>10} {'Holdout R²':>12} {'MAE (₹L)':>12} {'RMSE (₹L)':>12}")
    print("-" * 72)

    for name, est in candidates.items():
        pipe = build_pipeline(est)
        cv_scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=("r2", "neg_mean_absolute_error")
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        holdout_r2 = float(r2_score(y_test, preds))
        holdout_mae = float(mean_absolute_error(y_test, preds))
        holdout_rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        cv_r2 = float(np.mean(cv_scores["test_r2"]))

        results[name] = {
            "cv_r2": round(cv_r2, 4),
            "holdout_r2": round(holdout_r2, 4),
            "mae_lakhs": round(holdout_mae, 2),
            "rmse_lakhs": round(holdout_rmse, 2),
        }
        trained_pipelines[name] = pipe
        print(
            f"{name:<22} {cv_r2:>10.4f} {holdout_r2:>12.4f} {holdout_mae:>12.2f} {holdout_rmse:>12.2f}"
        )

    # Pick highest CV R² among real models, and also save Random Forest for tree-interval estimation
    real_models = {k: v for k, v in results.items() if k != "Baseline (Mean)"}
    best_model_name = max(real_models, key=lambda k: real_models[k]["cv_r2"])

    locality_stats = (
        cleaned_df.groupby("location")
        .agg(
            listing_count=("price", "count"),
            median_price_lakhs=("price", "median"),
            median_pps=("price_per_sqft", "median"),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    bundle = {
        "best_model_name": best_model_name,
        "best_pipeline": trained_pipelines[best_model_name],
        "rf_pipeline": trained_pipelines["Random Forest"],
        "locations": sorted(cleaned_df["location"].unique().tolist()),
        "locality_stats": locality_stats,
        "metrics": results,
        "raw_row_count": int(len(raw_df)),
        "cleaned_row_count": int(len(cleaned_df)),
    }
    joblib.dump(bundle, MODEL_ARTIFACT_PATH)
    METRICS_PATH.write_text(json.dumps(results, indent=2))
    print("-" * 72)
    print(f"Saved best model ({best_model_name}) + RF interval estimator to {MODEL_ARTIFACT_PATH}")


if __name__ == "__main__":
    main()