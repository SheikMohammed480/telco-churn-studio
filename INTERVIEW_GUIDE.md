# Interview Guide — Telco Customer Churn Prediction

Use this with [FLOW_DOCUMENT.md](FLOW_DOCUMENT.md) (diagrams) and [DEVELOPER.md](DEVELOPER.md) (how to run).
Every number below comes from this project's own outputs (`assets/eda/eda_summary.json`, `utils/models/model_registry.json`).

---

## 1. The 60-second pitch

> "I built an end-to-end churn prediction system for a telecom company. It takes a customer's profile — gender, senior citizen, partner, tenure, contract, monthly charges, payment method — and predicts whether they will leave, with a probability and a Low/Medium/High risk tier. The pipeline cleans the data, engineers features, balances classes with SMOTE, trains and compares three models, picks the best by ROC-AUC, and registers it. It is served two ways: a FastAPI REST API and a Gradio web app. Every prediction is logged to SQLite, and the app can retrain and switch models without a restart."

---

## 2. The business problem

- **Churn** = a customer cancels their service. Winning a new customer costs far more than keeping one, so a retention team wants to know *who is likely to leave* and contact them first.
- **Task type:** supervised **binary classification** (`Churn` = Yes / No).
- **Output used by the business:** the *probability* (to rank customers) and the *risk tier* (to decide action).

---

## 3. The data

| Item | Value |
| :--- | :--- |
| Source file | `data/customer_data.csv` |
| Raw rows | 3,999 |
| After cleaning | 3,974 (25 duplicates removed) |
| Churn rate | **26.37%** (1,048 churned vs 2,926 retained) → **imbalanced** |
| Input features (7) | gender, SeniorCitizen, Partner, tenure, Contract, MonthlyCharges, PaymentMethod |
| Target | Churn (Yes→1, No→0) |
| Tenure | 0–72 months, mean 32.2 |
| Monthly charges | 18.25–118.65, mean 65.18 |

**Key EDA findings (say these in the interview — they show you understood the data):**
- **Contract is the strongest signal:** churn is 42.9% for month-to-month, 11.0% for one-year, 2.0% for two-year.
- **Payment method matters:** electronic check customers churn 45.1%, versus 14–18% for the other methods (automatic payments are the stickiest).
- New customers (short tenure) churn more; long-tenure customers stay.

---

## 4. Pipeline step by step — and *why*

### 4.1 Data cleaning (`utils/preprocess_utils.py → clean_dataframe`)
- Drops `customerID` (an identifier, no predictive meaning) and `timestamp`.
- Removes rows with missing values and **duplicates**; casts numeric types.
- Maps `Churn` Yes/No → 1/0.
- **Why:** duplicates inflate certain patterns and can leak across train/test; missing values break most sklearn models.

### 4.2 Feature engineering (`engineer_features`)
| Feature | Formula | Why |
| :--- | :--- | :--- |
| `EstimatedTotalSpend` | tenure × MonthlyCharges | approximates lifetime value (the dataset has no clean TotalCharges) |
| `ChargesPerTenure` | MonthlyCharges / (tenure + 1) | high charge on a new customer = price shock; `+1` avoids divide-by-zero for tenure 0 |
| `IsLongTermContract` | 1 if One/Two year | collapses the strongest signal into one clear flag |
| `IsAutoPay` | 1 if payment contains "automatic" | automatic payers churn far less |
| `TenureGroup` | 0-12m, 13-24m, 25-48m, 49m+ | lets linear models capture a non-linear tenure effect |

### 4.3 Encoding
`pd.get_dummies(drop_first=True)` one-hot encodes categoricals. `drop_first` avoids the dummy-variable trap (perfect collinearity), which matters for Logistic Regression.

### 4.4 Train/test split
- **80/20, stratified, `random_state=42`.**
- **Stratified** keeps the 26% churn ratio in both sets, so evaluation is fair. A fixed seed makes results reproducible.
- Test set = 795 customers (585 retained + 210 churned).

### 4.5 SMOTE (class balancing)
- **Problem:** only ~26% churn, so a model can score ~74% accuracy by always predicting "No" and still be useless.
- **SMOTE** creates synthetic minority (churn) examples by interpolating between real neighbours, so the model learns the churn pattern.
- **Applied only to the training set, after the split.** If you oversample before splitting, synthetic copies of test rows leak into training and the metrics become falsely optimistic (**data leakage**). The test set stays real and imbalanced, so metrics reflect real life.
- It is optional in the UI (checkbox) so you can compare with/without.

### 4.6 Models compared (each inside a `Pipeline(StandardScaler + classifier)`)
| Model | Why include it |
| :--- | :--- |
| **Logistic Regression** | simple, fast, interpretable baseline; coefficients explain direction of effect |
| **Random Forest** (200 trees, depth 10) | handles non-linearity and interactions; depth limit controls overfitting |
| **Gradient Boosting** (150 trees, lr 0.08) | usually the strongest on tabular data; builds trees sequentially fixing previous errors |

- **`StandardScaler` inside the Pipeline:** scaling is saved *with* the model, so at inference the raw input is scaled identically — no training/serving mismatch. Scaling matters for Logistic Regression; tree models don't need it but it does no harm.

### 4.7 Evaluation metrics — why not just accuracy?
- **Accuracy** misleads on imbalanced data.
- **Precision:** of the customers we flag, how many really churn (cost of wasted retention offers).
- **Recall:** of the customers who really churn, how many we catch (cost of missed churners).
- **F1:** balance of precision and recall.
- **ROC-AUC:** how well the model *ranks* churners above non-churners, independent of a threshold. It is the primary selection metric.
- **Confusion matrix:** the actual counts of right/wrong calls.

### 4.8 Model selection
Best model = highest **ROC-AUC**, with **F1** as tie-breaker. Reason: the business needs good *ranking* of risk, and ROC-AUC is robust to imbalance and to the choice of threshold.

### 4.9 Model registry (`utils/models/model_registry.json`)
- Each trained model is saved as a `.pkl` containing `(pipeline, feature_cols)` and recorded with its metrics, SMOTE flag and timestamp.
- `active_model` says which one serves predictions. You can switch it in the UI without redeploying; the app reloads the active model on each prediction.
- **Why save `feature_cols`:** at inference the input is rebuilt and aligned to exactly these columns (missing dummy columns are filled with 0) so the model always sees the same shape.

---

## 5. Results (latest training run)

Test set of 795 customers, SMOTE on:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 0.7648 | 0.5434 | 0.6857 | 0.6063 | 0.8249 |
| Random Forest | 0.7673 | 0.5483 | 0.6762 | 0.6055 | 0.8229 |
| **Gradient Boosting (winner)** | **0.7673** | 0.5458 | **0.7095** | **0.6170** | **0.8284** |

Winner's confusion matrix: 461 true "No", 124 false alarms, 61 missed churners, **149 caught churners** (recall ≈ 71%).

**How to talk about it honestly:**
- ROC-AUC ≈ 0.83 means a randomly chosen churner is scored above a randomly chosen loyal customer ~83% of the time — good, not perfect.
- The three models are **very close** (differences are in the 3rd decimal). Say so: the data has only 7 simple features, so the limit is the information in the data, not the algorithm. That is a mature observation.
- Precision (~55%) is moderate by design: SMOTE trades precision for recall. For churn, catching more churners is usually worth a few wasted offers.

---

## 6. Serving the model

### 6.1 FastAPI (`api.py`)
| Endpoint | Purpose |
| :--- | :--- |
| `GET /health` | is the API up, which model is active |
| `GET /model/info` | active model metadata |
| `POST /predict` | one customer → prediction, probability, risk tier |
| `POST /predict/batch` | many customers at once (not logged) |
| `GET /predictions/history` | paginated, filterable history |
| `POST /train` | retrain from the dataset |

- **Pydantic** validates input types and ranges (e.g. tenure 0–120, `Literal` for categories) and returns clear 422 errors — bad data never reaches the model.
- **Risk tiers:** probability ≥ 0.70 High, ≥ 0.40 Medium, else Low. These thresholds are a business choice and can be tuned.
- **Auto docs:** FastAPI generates Swagger at `/docs`.

### 6.2 Gradio app (`app.py`)
Five tabs: **Predict**, **History**, **Data**, **Models**, **Insights**.
- Predict: form → result card with risk gauge. Validates tenure/charges against the ranges seen in the data.
- History: paginated and filterable log of predictions.
- Data: upload a CSV, add a record, edit/delete rows.
- Models: train a model, view the registry, switch the active model.
- Insights: feature-importance / coefficient charts for the active model.

### 6.3 Why both API and UI?
The API is how other systems (CRM, website) would integrate; the UI is for analysts and demos. **Both call the same `prepare_inference_dataframe()`**, which removes *training–serving skew* (the classic bug where production preprocessing differs from training).

### 6.4 Storage (SQLite — `churn_predictions.db`)
- `prediction_history`: every prediction with its probability and timestamp.
- `customer_data`: the customer records table used by the Data tab.
- **Why SQLite:** zero setup, single file, perfect for a demo/single-user app. For production I'd move to PostgreSQL.

---

## 7. Likely interview questions and answers

**Q1. Why is accuracy not enough here?**
Only 26% of customers churn, so "always predict No" gets ~74% accuracy while catching nobody. I used recall, precision, F1 and ROC-AUC.

**Q2. What is SMOTE and why only on training data?**
It generates synthetic minority examples by interpolating between neighbours. Doing it before the split would put synthetic neighbours of test rows into training — data leakage — so I split first, then oversample the training set only.

**Q3. Why Gradient Boosting won, and why are the models so close?**
It had the highest ROC-AUC and recall. They are close because the dataset has few features; most of the signal (contract, payment, tenure) is simple and even Logistic Regression captures it. More informative features would help more than a fancier algorithm.

**Q4. Why ROC-AUC for model selection?**
It measures ranking quality across all thresholds and is robust to imbalance. The business uses probability to prioritise who to call, so ranking is what matters.

**Q5. What is data leakage and where did you guard against it?**
Information from the test set influencing training. Guards: split before SMOTE; scaler is fitted inside the pipeline on training data only; duplicates removed before splitting.

**Q6. What is training–serving skew and how did you prevent it?**
When production preprocessing differs from training. I use one shared function for feature engineering and column alignment, and the scaler is saved inside the pipeline.

**Q7. Why scale features if tree models don't need it?**
Logistic Regression is sensitive to scale, and putting the scaler in the pipeline keeps one consistent flow for all three models.

**Q8. Why one-hot encoding with `drop_first=True`?**
Categories have no natural order, so one-hot avoids implying one. Dropping the first level avoids the dummy-variable trap (perfect collinearity).

**Q9. How do you handle a category or column missing at inference?**
`prepare_inference_dataframe` builds the same dummy columns, then adds any missing columns as 0 and orders them exactly as `feature_cols`.

**Q10. How would you choose the threshold?**
Currently 0.5 for the class label and 0.40/0.70 for risk tiers. In production I would pick it from the precision-recall trade-off and the real cost of a retention offer versus a lost customer.

**Q11. How do you avoid overfitting?**
Hold-out test set, limited tree depth, modest number of estimators, and comparing against a simple baseline. A next step would be cross-validation.

**Q12. How is the model versioned and rolled back?**
Every training run saves a timestamped `.pkl` and a registry entry with metrics. Switching `active_model` changes the served model instantly, so rollback is one click.

**Q13. How would you deploy this?**
Containerise the FastAPI service with Docker, run it behind a gateway, store models in object storage, use PostgreSQL instead of SQLite, add authentication and monitoring.

**Q14. How would you monitor it in production?**
Track input drift (feature distributions vs training), prediction drift, and — once real outcomes arrive — recall/precision over time; retrain when they degrade.

**Q15. How do you explain a prediction to a business user?**
The Insights tab shows feature importances / coefficients, and the EDA shows contract type and payment method drive churn. SHAP would give per-customer explanations as a next step.

---

## 8. Known limitations (say them before you're asked)

1. **Small, simple feature set** (7 inputs): no usage, support-call, or billing-dispute data. This is the main cap on accuracy.
2. **Training uses the CSV, not the database.** Records added or uploaded in the app are stored but are *not* included when retraining.
3. **Predictions are saved as customer records.** Each prediction also writes a row into `customer_data` with the *predicted* label as `Churn`. That is not a true outcome, so these rows must not be treated as ground truth if you later retrain on the database.
4. **No cross-validation or hyper-parameter search** — fixed, sensible parameters and one split.
5. **Default 0.5 threshold** and fixed risk bands, not cost-optimised.
6. **SQLite and no authentication** — fine for a demo, not for multi-user production.
7. **No automated tests** yet.

## 9. What I would do next
Cross-validation and hyper-parameter tuning (GridSearch/Optuna) · threshold tuning from business cost · SHAP explanations · train from the database with true outcomes only · drift monitoring · Docker + CI/CD · unit tests for preprocessing and the API.

---

## 10. Quick glossary
- **Churn:** customer leaves.
- **Imbalanced data:** one class much rarer than the other.
- **SMOTE:** Synthetic Minority Over-sampling Technique.
- **Pipeline:** chained preprocessing + model saved as one object.
- **ROC-AUC:** probability a random churner is ranked above a random non-churner.
- **Training–serving skew:** preprocessing differs between training and production.
- **Data leakage:** test information leaking into training.
