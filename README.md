# Credit Card Fraud Detection System

> **Core Design Goal:** Maximize fraud capture under a strict alert budget (**at most 10 false positives on validation**) on an extreme `0.17%`-fraud dataset—reporting **Accuracy**, **Precision**, **Recall**, **F1-Score**, **ROC-AUC**, and **PR-AUC** transparently.

| Project Attribute | Details |
| :--- | :--- |
| **Author** | **Raghuveer Singh** |
| **Roll No.** | `2301420038` |
| **GitHub Repository** | [`raghu4350/credit-card-threat`](https://github.com/raghu4350/credit-card-threat.git) |
| **Dataset** | `data/creditcard.csv` via Git LFS (`284,807` raw rows, `30` features; [Kaggle source](https://www.kaggle.com/datasets/saurabhbadole/credit-card-dataset)) |
| **Production Model** | Early-Stopping `XGBClassifier` (`CreditCardFraudXGBoost` v1 in MLflow) |
| **Frozen Threshold** | `0.0913` (`0.091337...`) |
| **Serving Stack** | `FastAPI` · `Uvicorn` · `XGBoost` · `Streamlit` · `Joblib` |
| **Project Report** | [`Credit_Card_Fraud_Detection_Report.pdf`](./Credit_Card_Fraud_Detection_Report.pdf) (8-page task-aligned report) |

---

## Repository Structure

| File / Folder | Role |
| :--- | :--- |
| `README.md` | Project documentation, verified accuracy/metrics, and setup guide |
| `Credit_Card_Fraud_Detection_Report.pdf` | Showcase project report structured across Tasks 1–4 |
| `Credit_card_fraud_prediction.ipynb` | 182-cell notebook covering EDA, splitting, ML, DL, AutoML, drift, and MLflow |
| `app.py` | FastAPI inference server (`GET /health`, `POST /predict`, `GET /docs`) |
| `streamlit_app.py` | Interactive Streamlit UI with demo fraud and legitimate presets |
| `requirements.txt` | Pinned serving dependencies (`fastapi`, `uvicorn`, `numpy`, `pandas`, `scikit-learn`, `xgboost`, `joblib`, `streamlit`) |
| `data/creditcard.csv` | Raw transaction dataset (`150.8 MB`, tracked via Git LFS in `.gitattributes`) |
| `models/final_fraud_xgboost_model.json` | Native XGBoost JSON model (`best_iteration = 100`) |
| `models/final_fraud_scaler.pkl` | `StandardScaler` fit strictly on the training split |
| `models/final_fraud_threshold.pkl` | Frozen classification threshold (`0.09133733808994293`) |
| `.gitignore` & `.gitattributes` | Ignores cache/venv/scratch logs (`catboost_info/`); tracks `data/*.csv` via Git LFS |

---

## Problem Statement & Operating Constraint

Credit card transaction streams are severely imbalanced (`492` frauds in `284,807` raw rows = `0.1727%`; `473` frauds in `283,726` deduplicated rows = `0.1667%`). Because a naive classifier that labels every transaction as legitimate reaches `99.83%` accuracy while detecting `0%` of fraud, **Accuracy alone is insufficient**—models are selected and evaluated using **PR-AUC**, **Recall**, **Precision**, **F1-Score**, and **ROC-AUC**.

- **Input:** `Time`, PCA-transformed anonymized components `V1`–`V28`, and `Amount`.
- **Output:** `fraud_probability`, frozen `threshold`, binary `prediction` (`0` / `1`), and `prediction_label` (`Legitimate` / `Fraud`).
- **Selection Criterion:** Maximize fraud **Recall** subject to **`False Positives ≤ 10`** on the validation window (`42,559` transactions).

---

## Dataset & Chronological Split Strategy

Rather than randomly shuffling transactions—which leaks future behavior into past predictions and inflates offline metrics—records are deduplicated (`1,081` duplicates removed), sorted chronologically by `Time` (`0` to `172,792` seconds / ~48 hours), and partitioned sequentially:

| Partition | Share | Rows | Fraud Cases | Fraud Rate | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | 70% | 198,608 | 366 | 0.1843% | Model fitting, `log1p(Amount)`, & `StandardScaler` fitting |
| **Validation** | 15% | 42,559 | 55 | 0.1292% | Early stopping, model selection & threshold tuning (`FP ≤ 10`) |
| **Test** | 15% | 42,559 | 52 | 0.1222% | Strictly held-out final generalization estimate |

---

## Training & Thresholding Pipeline

```mermaid
flowchart TD
    D["Raw Dataset (284,807 rows -> 283,726 unique)"] --> S["Sort Chronologically by Time & Split 70 / 15 / 15"]
    S --> P["Apply log1p(Amount) & Fit StandardScaler on Train Only"]
    P --> C["Benchmark Tree, AutoML, Sampling & Neural Models"]
    C --> T["Select Decision Threshold on Validation (Max Recall, FP ≤ 10)"]
    T --> F["Freeze Early-Stopping XGBoost + Scaler + Threshold"]
    F --> E["Evaluate Once on Untouched Test Split"]
```

---

## Model Evaluation & Benchmarks

### Final Production Model Performance (Reproduced Locally on `data/creditcard.csv`)

- **Model Configuration:** `XGBClassifier` with early stopping (`best_iteration = 100`, `max_depth = 6`, `learning_rate = 0.05`, `subsample = 0.9`, `colsample_bytree = 0.9`, `min_child_weight = 3`, `gamma = 0.1`, `eval_metric = "aucpr"`, `random_state = 42`).
- **Decision Boundary:** `0.0913` (`0.09133733808994293`), stored separately in `models/final_fraud_threshold.pkl`.

| Split | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TP | FP | FN | TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** *(tuning & selection)* | 99.96% | 0.8571 | 0.8727 | 0.8649 | 0.9835 | 0.8855 | 48 | 8 | 7 | 42,496 |
| **Test** *(unseen future window)* | **99.94%** | **0.7647** | **0.7500** | **0.7573** | **0.9730** | **0.7620** | **39** | **12** | **13** | **42,495** |

> Because early stopping and threshold calibration both used the validation partition, the **Test** row represents the realistic estimate on unseen future transactions.

### Candidate Comparison (Validation @ `FP ≤ 10`)

| Candidate Model | Accuracy | PR-AUC | Recall | Precision | FP | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost + Early Stopping (Selected)** | **99.96%** | **0.8855** | **0.8727** | 0.8571 | 8 | **6.27 s**\* |
| Blend: 90% XGBoost + 10% Focal DL | 99.96% | 0.8830 | 0.8545 | 0.8246 | 10 | — |
| Weighted Ensemble (80% XGB / 10% RF / 10% CatBoost) | 99.97% | 0.8763 | 0.8182 | 0.9375 | 3 | — |
| Neural Net (BatchNorm + Focal Loss) | 99.96% | 0.8606 | 0.7818 | 0.8776 | 6 | 21.88 s\* |
| XGBoost + SMOTE (`sampling_strategy=0.1`) | 99.96% | 0.8540 | 0.7818 | 0.8600 | 7 | — |
| H2O AutoML (`XRT` leader, 10 models) | 99.96% | 0.8536 | 0.8182 | 0.8654 | 7 | ~6 min 20 s† |
| Neural Net (MLP + Class Weights) | 99.96% | 0.8518 | 0.7818 | 0.9149 | 4 | 18.71 s\* |
| XGBoost + Random Undersampling (`0.1`) | 99.95% | 0.8414 | 0.7818 | 0.8113 | 10 | — |
| Autoencoder (Unsupervised, MSE) | 99.85% | — | 0.0000 | 0.0000 | 10 | — |

*\*Timed in the Colab notebook with `time.perf_counter()` (CPU runtime). †Approximate runtime observed during the Colab H2O AutoML run.*

### Post-Selection Test Benchmark (ML vs. Deep Learning)

Run solely for comparison after freezing XGBoost, using each network's validation-selected threshold:

| Model | Accuracy | Precision | Recall | F1-Score | PR-AUC | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Production)** | 99.94% | 0.7647 | 0.7500 | 0.7573 | 0.7620 | 12 | 13 |
| Neural Net (BatchNorm + Focal Loss) | 99.96% | 0.8667 | 0.7500 | 0.8041 | 0.7585 | 6 | 13 |
| Neural Net (MLP + Class Weights) | 99.95% | 0.8372 | 0.6923 | 0.7579 | 0.7694 | 7 | 16 |

---

## Key Analytical Insights

1. **Rule-Based Model Selection:** Early-stopping XGBoost caught the most fraud on validation (`48 / 55` vs. `43 / 55` for both neural networks in the consolidated comparison) while training roughly `3×` faster (`6.27 s` vs. `18.71–21.88 s`).
2. **Small-Sample Sensitivity on Test:** The focal-loss network matched XGBoost's `0.7500` recall with half the false positives (`6` vs. `12`). With only `52` test frauds, a single transaction shifts recall by `~1.9` percentage points, putting small differences within sampling noise.
3. **Ineffective Complexity:** Resampling (`SMOTE`, `SMOTETomek`, random undersampling), probability blending, and the unsupervised autoencoder (`0 / 55` detections under `FP ≤ 10`) did not improve the operating point.
4. **Feature Drift vs. Core Drivers:** Substantial Population Stability Index (`PSI > 0.25`) drift appears between train and test on `Time` (`8.28`), `V1` (`1.01`), `V3` (`0.75`), `V28` (`0.53`), `V11` (`0.34`), and `V25` (`0.29`), while the top XGBoost gain drivers `V10` (`0.0325`) and `V14` (`0.0789`) shifted minimally.
5. **Reproducibility:** TensorFlow runs without a fixed seed varied across notebook re-runs (e.g., MLP validation PR-AUC `0.709` vs. `0.852`; re-run test metrics for Focal Loss: `99.95%` accuracy, `0.7959` precision, `0.7500` recall, `FP = 10`; MLP: `99.96%` accuracy, `0.9048` precision, `0.7308` recall, `FP = 4`), whereas XGBoost reproduced deterministically.

---

## System Architecture, Artifacts & API

```mermaid
sequenceDiagram
    participant User as Streamlit Frontend
    participant API as FastAPI Service (/predict)
    participant Prep as log1p(Amount) + StandardScaler
    participant Model as XGBoost + Threshold (0.0913)

    User->>API: POST JSON (Time, V1–V28, Amount)
    API->>Prep: Transform & Scale 30 Features
    Prep->>Model: Compute P(Fraud) & Compare >= 0.0913
    Model-->>API: Probability + Binary Label
    API-->>User: 200 OK JSON Response
```

- **Native XGBoost JSON (`models/final_fraud_xgboost_model.json`):** Used instead of pickle because pickle deserialization failed across environments (`input stream corrupted`) despite matching SHA-256 checksums.
- **MLflow Registry:** Logged under experiment `Credit Card Fraud Detection` and registered as `CreditCardFraudXGBoost` (version `1`).

### API Reference

| Method & Route | Description |
| :--- | :--- |
| `GET /health` | Returns `{"status": "healthy", "model": "CreditCardFraudXGBoost", "version": "1"}` |
| `POST /predict` | Accepts `Time`, `V1`–`V28`, and `Amount`; returns probability, threshold, prediction, and label |
| `GET /docs` | Interactive OpenAPI / Swagger documentation |

**Verified `POST /predict` Response (`FRAUD_EXAMPLE`, row `541` of `creditcard.csv`):**

```json
{
  "fraud_probability": 0.9572,
  "threshold": 0.0913,
  "prediction": 1,
  "prediction_label": "Fraud"
}
```

---

## Setup & Local Execution

### 1. Clone Repository (with Git LFS for `data/creditcard.csv`)

```bash
git lfs install
git clone https://github.com/raghu4350/credit-card-threat.git
cd credit-card-threat
```

### 2. Install Dependencies

```bash
# Serving dependencies (FastAPI, Uvicorn, XGBoost, Scikit-learn, Streamlit)
pip install -r requirements.txt

# Optional: additional experiment libraries used in the notebook
pip install catboost mlflow
```

### 3. Run API & Frontend Locally

```bash
# Terminal 1 — Start FastAPI inference backend (http://127.0.0.1:8000/docs)
uvicorn app:app --port 8000

# Terminal 2 — Launch Streamlit UI (http://localhost:8501)
streamlit run streamlit_app.py
```

> **Note:** `streamlit_app.py` defaults to the hosted Render API URL (`https://fraud-detection-j5nt.onrender.com/predict` and `/health`). To test against your local `uvicorn` instance on port `8000`, update `API_URL` and `HEALTH_URL` in `streamlit_app.py` to `http://127.0.0.1:8000/predict` and `http://127.0.0.1:8000/health`.

---

## Limitations & Roadmap

- **Current Constraints:** Only `52` fraud samples exist in the test split; test metrics drop relative to validation alongside feature drift; neural-net metrics reflect single unseeded runs; the API is demonstration-grade (no authentication, negative-`Amount` Pydantic guard, or automated `pytest` suite).
- **Planned Improvements:** Fix random seeds and average multi-run deep learning benchmarks; add automated PSI drift alerting; replace raw elapsed `Time` with cyclic time-of-day features; add input bounds validation and automated API tests.

---

## Author

- **Name:** Raghuveer Singh
- **Roll No.:** `2301420038`

*Fraud detection is fundamentally a trade-off between missed threats and analyst fatigue—this project makes that operating boundary explicit.*
