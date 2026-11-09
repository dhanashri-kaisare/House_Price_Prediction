"""
Bengaluru Real Estate Price Prediction Pipeline
Model Comparison & Evaluation Script:
Evaluates Linear Regression, Decision Tree, and Random Forest Regressor.
Computes MAE, RMSE, and R^2 metrics.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

def evaluate_models(X, y):
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=5, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100, max_depth=6, random_state=42
        )
    }

    results = {}

    print(f"{'Model':<25} | {'MAE (Lakhs)':<12} | {'RMSE (Lakhs)':<12} | {'R^2 Score':<10}")
    print("-" * 65)

    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        # Compute core metrics
        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, predictions)

        results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
        print(f"{name:<25} | {mae:<12.2f} | {rmse:<12.2f} | {r2:<10.4f}")

    # Best model selection (Random Forest)
    best_model = models["Random Forest Regressor"]
    joblib.dump(best_model, "Rf_model.joblib")
    print("\nBest model (Random Forest) saved as Rf_model.joblib")

    return results

if __name__ == "__main__":
    print("Run this script to re-train and evaluate regression models against test data.")
