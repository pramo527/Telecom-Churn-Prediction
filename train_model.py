"""Train and evaluate the telecom churn model using the UCI Iranian Churn dataset."""
from pathlib import Path
import json
import re

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "iranian_churn.csv"
ARTIFACTS = ROOT / "artifacts"

TARGET = "churn"
FEATURES = [
    "call_failure", "complains", "subscription_length", "charge_amount",
    "seconds_of_use", "frequency_of_use", "frequency_of_sms",
    "distinct_called_numbers", "age_group", "tariff_plan", "status",
    "age", "customer_value",
]


def normalize_column_name(name: object) -> str:
    """Normalize UCI headers, including headers containing repeated underscores."""
    value = str(name).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return re.sub(r"_+", "_", value).strip("_")


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists() or DATA_PATH.stat().st_size == 0:
        print("Dataset file is missing. Downloading it now...")
        from download_dataset import main as download_dataset
        download_dataset()

    if not DATA_PATH.exists() or DATA_PATH.stat().st_size == 0:
        raise FileNotFoundError(
            f"Dataset was not downloaded. Expected file: {DATA_PATH}. "
            "Run: python download_dataset.py"
        )

    df = pd.read_csv(DATA_PATH)
    if df.empty:
        raise ValueError("The downloaded CSV is empty. Delete it and run python download_dataset.py again.")

    original_columns = list(df.columns)
    df.columns = [normalize_column_name(column) for column in df.columns]

    # Defensive handling if two source headers normalize to the same name.
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate columns after header cleanup: {duplicates}. Original headers: {original_columns}")

    missing = [column for column in FEATURES + [TARGET] if column not in df.columns]
    if missing:
        raise ValueError(
            "Dataset columns are different from the expected UCI dataset.\n"
            f"Missing columns after cleanup: {missing}\n"
            f"Columns found: {list(df.columns)}\n"
            "Check that data/iranian_churn.csv is the UCI Iranian Churn CSV."
        )

    df = df[FEATURES + [TARGET]].copy()
    for column in FEATURES + [TARGET]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=[TARGET]).copy()
    if df.empty:
        raise ValueError("No rows have a valid churn target in the dataset.")

    # The UCI task is binary classification: 0 = no churn, 1 = churn.
    target_values = set(df[TARGET].dropna().unique().tolist())
    if not target_values.issubset({0, 1}):
        raise ValueError(f"Expected churn target values 0 and 1, but found: {sorted(target_values)}")
    df[TARGET] = df[TARGET].astype(int)

    if df[TARGET].nunique() != 2 or df[TARGET].value_counts().min() < 2:
        raise ValueError("The dataset must contain at least two examples of each churn class.")

    return df


def calculate_metrics(y_true, y_pred, y_probability=None):
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_probability is not None and len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, y_probability))
    return result


def save_charts(y, y_test, predictions, baseline_metrics, model_metrics):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    counts = y.value_counts().reindex([0, 1], fill_value=0)
    ax.bar(["No churn", "Churn"], counts.values)
    ax.set_title("Target distribution")
    ax.set_ylabel("Number of customers")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "target_distribution.png", dpi=150)
    plt.close(fig)

    metric_names = ["accuracy", "precision", "recall", "f1"]
    positions = np.arange(len(metric_names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(positions - width / 2, [baseline_metrics[k] for k in metric_names], width, label="Baseline")
    ax.bar(positions + width / 2, [model_metrics[k] for k in metric_names], width, label="Random Forest")
    ax.set_xticks(positions, [name.upper() for name in metric_names])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Held-out test metrics")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "metrics_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=[0, 1], display_labels=["No churn", "Churn"], ax=ax
    )
    ax.set_title("Random Forest confusion matrix")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main():
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)
    baseline_metrics = calculate_metrics(y_test, baseline_predictions)

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            min_samples_leaf=2,
            n_jobs=-1,
        )),
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    class_one_index = list(pipeline.named_steps["model"].classes_).index(1)
    probabilities = pipeline.predict_proba(X_test)[:, class_one_index]
    model_metrics = calculate_metrics(y_test, predictions, probabilities)

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ARTIFACTS / "churn_pipeline.joblib")

    metadata = {
        "dataset": "Iranian Churn (UCI Machine Learning Repository)",
        "dataset_url": "https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset",
        "target": TARGET,
        "features": FEATURES,
        "rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_distribution": {str(int(k)): int(v) for k, v in y.value_counts().sort_index().items()},
        "baseline_metrics": baseline_metrics,
        "model_metrics": model_metrics,
        "random_state": 42,
        "test_size": 0.20,
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    save_charts(y, y_test, predictions, baseline_metrics, model_metrics)

    print("\nTRAINING COMPLETED SUCCESSFULLY")
    print(f"Rows: {len(df)} | Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print("Baseline metrics:", baseline_metrics)
    print("Random Forest metrics:", model_metrics)
    print(f"Saved model, metrics and charts to: {ARTIFACTS}")
    print("Next step: streamlit run app.py")


if __name__ == "__main__":
    main()
