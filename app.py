from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "churn_pipeline.joblib"
METRICS_PATH = ARTIFACTS / "metrics.json"

st.set_page_config(page_title="Telecom Churn Predictor", page_icon="📡", layout="wide")
st.title("📡 Telecom Customer Churn Prediction")
st.caption("Interactive machine learning project | Iranian Churn dataset (UCI)")

FEATURES = [
    "call_failure", "complains", "subscription_length", "charge_amount",
    "seconds_of_use", "frequency_of_use", "frequency_of_sms",
    "distinct_called_numbers", "age_group", "tariff_plan", "status",
    "age", "customer_value"
]
LABELS = {
    "call_failure": "Call failures (count)",
    "complains": "Has complaint? (0 = No, 1 = Yes)",
    "subscription_length": "Subscription length (months)",
    "charge_amount": "Charge amount (ordinal 0–9)",
    "seconds_of_use": "Seconds of use (seconds)",
    "frequency_of_use": "Frequency of use (calls)",
    "frequency_of_sms": "Frequency of SMS (messages)",
    "distinct_called_numbers": "Distinct called numbers (count)",
    "age_group": "Age group (1 = youngest, 5 = oldest)",
    "tariff_plan": "Tariff plan (1 = pay as you go, 2 = contract)",
    "status": "Status (1 = active, 2 = non-active)",
    "age": "Age (years)",
    "customer_value": "Customer value (dataset units)"
}
DEFAULTS = {
    "call_failure": 5, "complains": 0, "subscription_length": 30,
    "charge_amount": 1, "seconds_of_use": 3000, "frequency_of_use": 50,
    "frequency_of_sms": 20, "distinct_called_numbers": 20, "age_group": 3,
    "tariff_plan": 1, "status": 1, "age": 30, "customer_value": 200.0
}

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

def show_pipeline():
    st.subheader("1. Dataset")
    st.write(
        "Each row represents one customer of an Iranian telecommunications company. "
        "The 13 input attributes summarize customer activity during the first nine months. "
        "The churn label records customer status at the end of month twelve."
    )
    st.markdown(
        "**Source:** [UCI Iranian Churn dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset)  \n"
        "**Citation:** Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. "
        "[https://doi.org/10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z)  \n"
        "**Reuse terms:** Creative Commons Attribution 4.0 International (CC BY 4.0)."
    )
    if not METRICS_PATH.exists():
        st.warning("Model artifacts are missing. Run `python train_model.py` first.")
        return
    meta = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    c1, c2, c3 = st.columns(3)
    c1.metric("Dataset rows", f"{meta['rows']:,}")
    c2.metric("Training rows", f"{meta['train_rows']:,}")
    c3.metric("Test rows", f"{meta['test_rows']:,}")
    st.subheader("2. Preparation")
    st.write(
        "The data is split into 80% training and 20% held-out test data using a "
        "stratified random split (random_state=42). Missing feature values, if any, "
        "are replaced with training-set medians using SimpleImputer inside the fitted "
        "pipeline. The imputer is fitted only on training data."
    )
    st.subheader("3. Training")
    st.write(
        "**Baseline:** DummyClassifier using the most frequent class. "
        "**Trained model:** RandomForestClassifier with 300 trees and balanced class weights. "
        "The Random Forest is selected because it can model non-linear relationships "
        "between numeric customer-usage features and churn."
    )
    st.write("The fitted pipeline contains the median imputer and Random Forest model.")
    st.subheader("4. Evaluation")
    b = meta["baseline_metrics"]
    m = meta["model_metrics"]
    metric_df = pd.DataFrame([
        {"Metric": k.upper(), "Baseline": b.get(k), "Random Forest": m.get(k)}
        for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]
        if k in b or k in m
    ])
    st.dataframe(metric_df, use_container_width=True, hide_index=True)
    for image_name, caption in [
        ("target_distribution.png", "Target class distribution"),
        ("metrics_comparison.png", "Baseline and Random Forest metrics"),
        ("confusion_matrix.png", "Random Forest confusion matrix")
    ]:
        image_path = ARTIFACTS / image_name
        if image_path.exists():
            st.image(str(image_path), caption=caption, use_container_width=True)
    st.info(
        "Example of an error: a false negative occurs when the actual label is churn "
        "but the model predicts no churn. Such a customer may be missed by a retention team."
    )
    st.caption(
        "Limitation: this is a benchmark dataset from one telecom company and historical "
        "period. Results may not generalize to other companies or current customers."
    )

tab1, tab2, tab3 = st.tabs(["Overview & pipeline", "Try a prediction", "Architecture"])
with tab1:
    show_pipeline()

with tab2:
    st.subheader("Enter customer information")
    st.write("Use the sample values or change them to test the trained model.")
    if not MODEL_PATH.exists():
        st.error("The trained model is not available yet. Run `python train_model.py`.")
    else:
        with st.form("prediction_form"):
            left, right = st.columns(2)
            values = {}
            for i, feature in enumerate(FEATURES):
                parent = left if i % 2 == 0 else right
                with parent:
                    if feature in ("complains",):
                        values[feature] = st.selectbox(LABELS[feature], [0, 1], index=0)
                    elif feature == "tariff_plan":
                        values[feature] = st.selectbox(LABELS[feature], [1, 2], index=0)
                    elif feature == "status":
                        values[feature] = st.selectbox(LABELS[feature], [1, 2], index=0)
                    elif feature == "age_group":
                        values[feature] = st.selectbox(LABELS[feature], [1, 2, 3, 4, 5], index=2)
                    elif feature == "charge_amount":
                        values[feature] = st.number_input(LABELS[feature], min_value=0, max_value=9, value=1, step=1)
                    elif feature in ("customer_value",):
                        values[feature] = st.number_input(LABELS[feature], min_value=0.0, value=float(DEFAULTS[feature]), step=10.0)
                    else:
                        values[feature] = st.number_input(LABELS[feature], min_value=0, value=int(DEFAULTS[feature]), step=1)
            submitted = st.form_submit_button("Predict churn")
        if submitted:
            try:
                row = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
                model = load_model()
                prediction = int(model.predict(row)[0])
                probability = float(model.predict_proba(row)[0][1])
                if prediction == 1:
                    st.error(f"Prediction: Likely to churn (class 1). Estimated churn probability: {probability:.1%}")
                else:
                    st.success(f"Prediction: Not predicted to churn (class 0). Estimated churn probability: {probability:.1%}")
                st.progress(min(max(probability, 0.0), 1.0))
                st.caption("Probability is a model estimate, not a guarantee or a causal explanation.")
            except Exception as exc:
                st.error(f"Could not create prediction. Check the entered values. Details: {exc}")

with tab3:
    st.subheader("UML activity diagram")
    st.markdown("""
```mermaid
flowchart TD
    A([Start]) --> B[Load UCI dataset]
    B --> C[Select features and churn target]
    C --> D[Split: 80% train / 20% test]
    D --> E[Fit median imputer on training data]
    E --> F[Train Random Forest]
    F --> G[Evaluate baseline and model on held-out test data]
    G --> H[Save fitted preprocessing + model pipeline]
    H --> I([Training complete])
    J([Visitor opens app]) --> K[Enter customer feature values]
    K --> L{Input valid?}
    L -- No --> M[Show validation message]
    M --> K
    L -- Yes --> N[Load same fitted pipeline]
    N --> O[Predict class and probability]
    O --> P[Display prediction]
    P --> Q([End])
```
    """)
    st.write(
        "Training and prediction share the same saved fitted pipeline: the median "
        "imputer and Random Forest model. The live form sends the 13 input features "
        "to that pipeline."
    )
