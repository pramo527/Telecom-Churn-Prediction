# Telecom Customer Churn Prediction

An interactive Streamlit machine-learning project that predicts whether a telecom customer will churn, using the Iranian Churn dataset from the UCI Machine Learning Repository.

## Project files

- `app.py` — Streamlit website, project explanation, evaluation results, and interactive prediction form.
- `train_model.py` — dataset validation, preprocessing, baseline/model training, evaluation, and chart generation.
- `download_dataset.py` — downloads the original UCI dataset into `data/iranian_churn.csv`.
- `architecture.md` — UML activity flow.
- `requirements.txt` — Python packages.
- `data/` — downloaded dataset is created here.
- `artifacts/` — saved trained pipeline, metrics, and charts are created here after training.

## Dataset and attribution

Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5JW3Z

Dataset page: https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset  
License: Creative Commons Attribution 4.0 International (CC BY 4.0). Attribute UCI when reusing the dataset.

Each row represents one telecom customer. The input attributes summarize customer activity; `Churn` is the binary prediction target (0 = no churn, 1 = churn).

## Run on Windows using VS Code / PowerShell

Open the folder that contains `app.py` and `requirements.txt` in VS Code. In the VS Code terminal, run these commands one at a time:

```powershell
python -m pip install -r requirements.txt
python download_dataset.py
python train_model.py
streamlit run app.py
```

If you do not already have an active virtual environment, create one first:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

When Streamlit starts, open the local URL it prints (normally http://localhost:8501).

**Important:** Run `python train_model.py` successfully before starting the app. Training creates the `artifacts` folder used by the app. The dataset itself is downloaded from UCI, so internet access is required for the first download.

## Machine-learning pipeline

1. Download the original UCI CSV.
2. Normalize the column headers. The loader collapses repeated underscores, so source headers such as `call__failure` correctly become `call_failure`.
3. Select 13 input features and the `churn` target.
4. Split the data into 80% training and 20% held-out test data using stratification and `random_state=42`.
5. Evaluate a `DummyClassifier(strategy="most_frequent")` baseline.
6. Fit a median `SimpleImputer` and `RandomForestClassifier` together in one scikit-learn pipeline. The imputer is fitted only on training data.
7. Compare accuracy, precision, recall, F1, and ROC-AUC on held-out data.
8. Save the fitted pipeline, metrics, target distribution chart, metric comparison chart, and confusion matrix under `artifacts/`.

## Input features

| Feature | Meaning | Unit / codes |
|---|---|---|
| Call Failure | Number of call failures | count |
| Complains | Whether the customer complained | 0 = no, 1 = yes |
| Subscription Length | Subscription duration | months |
| Charge Amount | Charge category | ordinal 0–9 |
| Seconds of Use | Total call usage | seconds |
| Frequency of Use | Number of calls | count |
| Frequency of SMS | Number of text messages | count |
| Distinct Called Numbers | Distinct numbers called | count |
| Age Group | Age category | 1 = youngest to 5 = oldest |
| Tariff Plan | Service plan | 1 = pay-as-you-go, 2 = contract |
| Status | Activity status | dataset code |
| Age | Age | years |
| Customer Value | Dataset customer-value measure | dataset units |

## Limitations

The model estimates churn from historical patterns; it does not prove why a customer leaves. The dataset represents one telecom operator and a particular historical period, so performance may not generalize to other companies or current customers. A false negative means a customer who churns is predicted as not churning, potentially causing a retention opportunity to be missed.

## Public deployment

The app can be deployed to Streamlit Community Cloud. Upload the source files and the trained `artifacts/` folder to a GitHub repository, then configure `app.py` as the app entry point. Test the HTTPS link in a signed-out browser and test both normal and invalid form values. Do not claim a public deployment until it has actually been completed and tested.
