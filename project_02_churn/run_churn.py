"""Reproducible customer churn analysis and retention deliverables."""
from pathlib import Path
import json
import urllib.request
import zipfile

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
DATA_URL = "https://www.kaggle.com/api/v1/datasets/download/blastchar/telco-customer-churn"
DATA_PATH = OUT / "telco_churn_raw.csv"
RANDOM_STATE = 42


def load_data():
    if not DATA_PATH.exists():
        archive = OUT / "telco_dataset.zip"
        urllib.request.urlretrieve(DATA_URL, archive)
        with zipfile.ZipFile(archive) as zipped:
            source = zipped.extract("WA_Fn-UseC_-Telco-Customer-Churn.csv", OUT)
        Path(source).replace(DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    df = df.drop_duplicates("customerID").reset_index(drop=True)
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    return df


def main():
    sns.set_theme(style="whitegrid")
    df = load_data()
    df.to_csv(OUT / "cleaned_customer_churn.csv", index=False)
    X = df.drop(columns=["Churn", "ChurnFlag", "customerID"])
    y = df["ChurnFlag"]
    categorical = X.select_dtypes(include="object").columns.tolist()
    numeric = X.select_dtypes(exclude="object").columns.tolist()
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "decision_tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(n_estimators=250, max_depth=10,
                                                  class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "neural_network": MLPClassifier(hidden_layer_sizes=(32, 16), early_stopping=True,
                                        max_iter=300, random_state=RANDOM_STATE),
    }
    rows, fitted = [], {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        pipe.fit(x_train, y_train)
        proba = pipe.predict_proba(x_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append({"model": name, "precision": precision_score(y_test, pred),
                     "recall": recall_score(y_test, pred),
                     "f1": f1_score(y_test, pred),
                     "roc_auc": roc_auc_score(y_test, proba),
                     "pr_auc": average_precision_score(y_test, proba)})
        fitted[name] = pipe
    metrics = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    metrics.to_csv(OUT / "model_comparison.csv", index=False)
    best_name = metrics.iloc[0]["model"]
    best = fitted[best_name]
    test_proba = best.predict_proba(x_test)[:, 1]
    thresholds = np.arange(0.20, 0.81, 0.01)
    threshold_rows = []
    for threshold in thresholds:
        pred = (test_proba >= threshold).astype(int)
        threshold_rows.append({"threshold": threshold, "precision": precision_score(y_test, pred, zero_division=0),
                               "recall": recall_score(y_test, pred), "f1": f1_score(y_test, pred)})
    threshold_df = pd.DataFrame(threshold_rows)
    selected = threshold_df.loc[(threshold_df["recall"] >= 0.70)].sort_values(
        ["f1", "threshold"], ascending=[False, True]).iloc[0]
    selected_threshold = float(selected["threshold"])
    flagged = (best.predict_proba(X)[:, 1] >= selected_threshold).astype(int)
    scores = df[["customerID", "tenure", "Contract", "MonthlyCharges", "Churn"]].copy()
    scores["churn_probability"] = best.predict_proba(X)[:, 1]
    scores["risk_segment"] = pd.cut(scores["churn_probability"], [-1, .30, .60, 1.01],
                                     labels=["Low", "Medium", "High"])
    scores["retention_flag"] = flagged
    scores.sort_values("churn_probability", ascending=False).to_csv(OUT / "ranked_churn_risk.csv", index=False)
    segment = scores.groupby("risk_segment", observed=False).agg(
        customers=("customerID", "count"), average_probability=("churn_probability", "mean"),
        average_monthly_charges=("MonthlyCharges", "mean"), retention_flags=("retention_flag", "sum")
    ).reset_index()
    segment.to_csv(OUT / "retention_segments.csv", index=False)
    report = {"dataset_rows": len(df), "churn_rate": float(y.mean()), "best_model": best_name,
              "selected_threshold": selected_threshold, "flagged_customers": int(flagged.sum()),
              "test_confusion_matrix": confusion_matrix(y_test, (test_proba >= selected_threshold).astype(int)).tolist(),
              "test_metrics_at_threshold": selected.to_dict()}
    (OUT / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    joblib.dump(best, OUT / "churn_model.joblib")
    plt.figure(figsize=(8, 5))
    sns.barplot(data=segment, x="risk_segment", y="customers", hue="risk_segment", legend=False)
    plt.title("Customers by churn-risk segment")
    plt.tight_layout()
    plt.savefig(OUT / "risk_segments.png", dpi=150)
    plt.close()
    html = segment.to_html(index=False, float_format=lambda x: f"{x:.3f}")
    (OUT / "retention_dashboard_preview.html").write_text(
        "<h1>Retention Intelligence</h1><p>Use ranked_churn_risk.csv in Power BI.</p>" + html,
        encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
