# Credit Card Fraud Detection System

> **Core Design Goal:** Catch the maximum number of fraudulent transactions under a strict operational alert budget — **at most 10 false positives on validation** — instead of optimizing misleading accuracy on a 0.17% positive-rate dataset.

| Project Attribute | Details |
| :--- | :--- |
| **Author** | **Raghuveer Singh** |
| **Roll No.** | `2301420038` |
| **Dataset** | [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/datasets/saurabhbadole/credit-card-dataset) (`284,807` raw rows, `30` features) |
| **Production Model** | Early-Stopping `XGBClassifier` (`CreditCardFraudXGBoost` v1 in MLflow) |
| **Frozen Threshold** | `0.0913` (`0.091337...`) |
| **Serving Stack** | `FastAPI` · `Uvicorn` · `XGBoost` · `Streamlit` · `Docker` · `Render` |

---

## Problem Statement & Operating Constraint

Credit card transaction streams are severely imbalanced (~0.17% fraud). A trivial all-legitimate classifier scores >99.8% accuracy while catching zero fraud, whereas aggressive thresholds overwhelm fraud analysts with false alarms.

This system frames fraud detection around an explicit review-capacity constraint:

- **Input:** A single transaction with `Time`, PCA-transformed anonymized components `V1`–`V28`, and `Amount`.
- **Output:** Calibrated `fraud_probability`, frozen `threshold`, binary `prediction` (`0` / `1`), and human-readable `prediction_label` (`Legitimate` / `Fraud`).
- **Selection Criterion:** Maximize fraud **Recall** subject to **`False Positives ≤ 10`** on the validation window.

---

## Dataset & Chronological Split Strategy

Rather than randomly shuffling transactions—which leaks future behavior into past predictions and inflates offline scores—transactions are sorted chronologically by `Time` and partitioned sequentially after deduplication (`283,726` unique rows from `284,807` raw records):

| Partition | Share | Rows | Fraud Cases | Role |
| :--- | :---: | :---: | :---: | :--- |
| **Train** | 70% | 198,608 | 366 | Model fitting & `StandardScaler` parameter estimation |
| **Validation** | 15% | 42,559 | 55 | Early stopping, model selection & threshold tuning (`FP ≤ 10`) |
| **Test** | 15% | 42,559 | 52 | Strictly held-out final generalization estimate |

---

## Training & Thresholding Pipeline

```mermaid
flowchart TD
    D["Raw Dataset (284,807 rows)"] --> S["Sort Chronologically by Time & Split 70 / 15 / 15"]
    S --> P["Apply log1p(Amount) & Fit StandardScaler on Train Only"]
    P --> C["Benchmark Tree, AutoML, Sampling & Neural Models"]
    C --> T["Select Decision Threshold on Validation (Max Recall, FP ≤ 10)"]
    T --> F["Freeze Early-Stopping XGBoost + Scaler + Threshold"]
    F --> E["Evaluate Once on Untouched Test Split"]
```

---

## Model Evaluation & Benchmarks

### Candidate Comparison (Validation @ `FP ≤ 10`)

| Candidate Model | PR-AUC | Recall | False Positives | Training Time |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost + Early Stopping (Selected)** | **0.885** | **0.873** | 8 | **6.3 s** |
| Blend: 90% XGBoost + 10% Neural Net | 0.883 | 0.855 | 10 | — |
| Weighted Ensemble (XGBoost / RF / CatBoost) | 0.876 | 0.818 | 3 | — |
| Neural Net (BatchNorm + Focal Loss) | 0.861 | 0.782 | 6 | 21.9 s\* |
| H2O AutoML (`XRT` leader) | 0.854 | 0.818 | 7 | 6 min 20 s† |
| XGBoost + SMOTE | 0.854 | 0.782 | 7 | — |
| Neural Net (Class Weights) | 0.852 | 0.782 | 4 | 18.7 s\* |
| XGBoost + Random Undersampling | 0.841 | 0.782 | 10 | — |
| Autoencoder (Unsupervised) | — | 0.000 | 10 | — |

### Final Production Model Performance

- **Model Configuration:** `XGBClassifier` with early stopping (`best_iteration = 100`, `max_depth = 6`, `learning_rate = 0.05`, `random_state = 42`)
- **Decision Boundary:** `0.0913` (stored independently from model weights so policy adjustments require no retraining)

| Split | Precision | Recall | F1-Score | PR-AUC | False Positives | False Negatives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** *(tuning & selection)* | 0.857 | 0.873 | 0.865 | 0.885 | 8 | 7 |
| **Test** *(unseen future window)* | **0.765** | **0.750** | **0.757** | **0.762** | **12** | **13** |

> Because early stopping and threshold calibration both used the validation partition, the **Test** row represents the realistic expectation for unseen transactions.

### Post-Selection Test Benchmark (Neural Networks)

Run solely for comparison after freezing XGBoost, using each network's validation-selected threshold:

| Model | Precision | Recall | F1-Score | PR-AUC | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| XGBoost (Production) | 0.765 | 0.750 | 0.757 | 0.762 | 12 | 13 |
| Neural Net (Focal Loss) | 0.867 | 0.750 | 0.804 | 0.759 | 6 | 13 |
| Neural Net (Class Weights) | 0.837 | 0.692 | 0.758 | 0.769 | 7 | 16 |

---

## Key Analytical Insights

1. **Rule-Based Model Selection:** Early-stopping XGBoost caught the highest number of validation frauds (`48 / 55` vs. `43 / 55` for both neural networks) while training roughly `3×` faster.
2. **Small-Sample Sensitivity on Test:** The focal-loss network matched XGBoost's `0.750` recall with half the false positives (`6` vs. `12`). However, with only `52` test frauds, a single transaction shifts recall by `~1.9` percentage points, putting small gaps within sampling noise.
3. **Ineffective Complexity:** Resampling (`SMOTE`, random undersampling), tree/NN probability blending, and the unsupervised autoencoder (`0 / 55` detections under `FP ≤ 10`) failed to outperform the tuned gradient-boosted baseline.
4. **Feature Drift vs. Core Drivers:** Substantial Population Stability Index (`PSI > 0.25`) drift appears between train and test on `Time`, `V1`, `V3`, `V28`, and `V11`, yet the primary predictive drivers (`V10`, `V14`) shifted minimally. Post-deployment drift monitoring remains essential.
5. **Reproducibility:** TensorFlow runs lacked a fixed seed—a notebook re-execution shifted MLP validation PR-AUC from `0.852` to `0.709`—whereas XGBoost reproduced deterministically.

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

### Persisted Artifacts (`models/`)

| Artifact | Purpose | Notes |
| :--- | :--- | :--- |
| `final_fraud_xgboost_model.json` | Trained XGBoost booster | Saved in native XGBoost JSON; pickle serialization failed cross-environment loading (`input stream corrupted`) despite matching SHA-256 checksums |
| `final_fraud_scaler.pkl` | Fitted `StandardScaler` | Transform pipeline applied consistently at training and serving |
| `final_fraud_threshold.pkl` | Frozen threshold (`0.0913`) | Decoupled from model weights for threshold-only updates |

Experiments are logged under the MLflow experiment `Credit Card Fraud Detection`, with the production model registered as `CreditCardFraudXGBoost` (version `1`).

### API Reference

| Method & Route | Description |
| :--- | :--- |
| `GET /health` | Returns service health, active model name, and version |
| `POST /predict` | Accepts `Time`, `V1`–`V28`, and `Amount`; returns prediction payload |
| `GET /docs` | Interactive OpenAPI / Swagger documentation |

**Sample `POST /predict` Response:**

```json
{
  "fraud_probability": 0.9572,
  "threshold": 0.0913,
  "prediction": 1,
  "prediction_label": "Fraud"
}
```

---

## Setup, Containers & Deployment

### Local Execution

```bash
pip install -r requirements.txt

# Terminal 1 — Start FastAPI inference backend (http://localhost:8000/docs)
uvicorn app:app --port 8000

# Terminal 2 — Launch Streamlit UI (http://localhost:8501)
streamlit run streamlit_app.py
```

### Docker Workflow

```bash
docker build -t fraud-detection-api -f Dockerfile .
docker build -t fraud-detection-ui  -f Dockerfile.ui .
docker network create fraud-network
docker run -d --network fraud-network -p 8000:8000 fraud-detection-api
docker run -d --network fraud-network -p 8501:8501 fraud-detection-ui
```

### CI/CD Pipeline

- **GitHub Actions:** Triggered on pushes and pull requests to `main`; validates application imports, builds both Docker images, and pushes them to Docker Hub (`<dockerhub-username>/fraud-detection-api` and `<dockerhub-username>/fraud-detection-ui` using repository secrets `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`).
- **Hosting:** Deployed on Render; service redeploys are triggered manually (no automated deploy webhook configured).

---

## Limitations & Roadmap

- **Current Constraints:** Only `52` fraud samples exist in the test split; test metrics drop noticeably relative to validation alongside feature drift; neural-net metrics reflect a single unseeded run and partial timing logs; the service is demonstration-grade (no API authentication, load testing, automated endpoint tests, or live financial records).
- **Planned Improvements:** Fix random seeds and average multi-run deep learning benchmarks; add automated drift alerting; integrate API integration tests into CI; enable webhook-triggered automated deployment.

---

## Author

- **Name:** Raghuveer Singh
- **Roll No.:** `2301420038`

*Fraud detection is fundamentally a trade-off between missed threats and analyst fatigue—this project makes that operating boundary explicit.*
