"""Reproducible property price estimation and market deliverables."""
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42


def main():
    sns.set_theme(style="whitegrid")
    dataset = fetch_california_housing(as_frame=True)
    df = dataset.frame.rename(columns={"MedHouseVal": "median_house_value"})
    df["rooms_per_household"] = df["AveRooms"] / df["AveOccup"].clip(lower=0.1)
    df["bedrooms_per_room"] = df["AveBedrms"] / df["AveRooms"].clip(lower=0.1)
    df.to_csv(OUT / "cleaned_california_housing.csv", index=False)
    X = df.drop(columns="median_house_value")
    y = df["median_house_value"]
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=RANDOM_STATE)
    models = {"linear_regression": LinearRegression(),
              "decision_tree": DecisionTreeRegressor(max_depth=12, min_samples_leaf=4, random_state=RANDOM_STATE),
              "random_forest": RandomForestRegressor(n_estimators=200, max_depth=18,
                                                      min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1)}
    baseline = DummyRegressor(strategy="median")
    baseline.fit(x_train, y_train)
    baseline_prediction = baseline.predict(x_test)
    rows, fitted = [{"model": "median_baseline", "mae": mean_absolute_error(y_test, baseline_prediction),
                     "rmse": mean_squared_error(y_test, baseline_prediction) ** .5,
                     "r2": r2_score(y_test, baseline_prediction)}], {
        "median_baseline": baseline
    }
    for name, estimator in models.items():
        estimator.fit(x_train, y_train)
        pred = estimator.predict(x_test)
        rows.append({"model": name, "mae": mean_absolute_error(y_test, pred),
                     "rmse": mean_squared_error(y_test, pred) ** .5, "r2": r2_score(y_test, pred)})
        fitted[name] = estimator
    metrics = pd.DataFrame(rows).sort_values("mae")
    metrics.to_csv(OUT / "model_comparison.csv", index=False)
    best_name = metrics.iloc[0]["model"]
    best = fitted[best_name]
    pred = best.predict(X)
    predictions = df[["Longitude", "Latitude", "median_house_value"]].copy()
    predictions["predicted_value"] = pred
    predictions["absolute_error"] = (predictions["median_house_value"] - pred).abs()
    predictions["price_band"] = pd.qcut(predictions["predicted_value"], 4,
                                         labels=["Value", "Mid", "Premium", "Luxury"])
    predictions.to_csv(OUT / "property_predictions.csv", index=False)
    neighborhood = df.assign(predicted_value=pred).groupby("Longitude").agg(
        listings=("predicted_value", "size"), average_predicted_value=("predicted_value", "mean"),
        average_actual_value=("median_house_value", "mean")).reset_index()
    neighborhood.to_csv(OUT / "market_summary.csv", index=False)
    importance = pd.DataFrame({"feature": X.columns, "importance": best.feature_importances_ if hasattr(best, "feature_importances_") else best.coef_})
    importance.sort_values("importance", key=lambda s: s.abs(), ascending=False).to_csv(OUT / "feature_importance.csv", index=False)
    report = {"dataset_rows": len(df), "best_model": best_name, "test_metrics": metrics.iloc[0].to_dict(),
              "baseline_mae": float(metrics.loc[metrics["model"] == "median_baseline", "mae"].iloc[0]),
              "assumptions": ["California Housing target is measured in hundreds of thousands of dollars.",
                              "Geographic coordinates are used as supplied; no individual property identifiers are present."]}
    (OUT / "evaluation_report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    joblib.dump(best, OUT / "property_model.joblib")
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=predictions.sample(min(3000, len(predictions)), random_state=RANDOM_STATE),
                    x="median_house_value", y="predicted_value", alpha=.35)
    plt.xlabel("Actual value"); plt.ylabel("Predicted value"); plt.title("Actual vs predicted property value")
    plt.tight_layout(); plt.savefig(OUT / "actual_vs_predicted.png", dpi=150); plt.close()
    (OUT / "market_dashboard_preview.html").write_text(
        "<h1>Property Market Analytics</h1><p>Use property_predictions.csv and market_summary.csv in Power BI.</p>" +
        metrics.to_html(index=False), encoding="utf-8")
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
