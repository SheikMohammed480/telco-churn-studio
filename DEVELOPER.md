# Developer Guide — Telco Customer Churn Prediction

A complete walkthrough of the project: what each file does, how data moves through it, the concepts behind each step, and how to run, extend and debug it.

Related documents:
- [FLOW_DOCUMENT.md](FLOW_DOCUMENT.md) — diagrams of the architecture and flows.
- [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md) — why each technique was used, results, and interview Q&A.

**Contents**
1. [What the project does](#1-what-the-project-does)
2. [Technology stack](#2-technology-stack)
3. [Project structure](#3-project-structure)
4. [Setup and running](#4-setup-and-running)
5. [Data: the dataset and the database](#5-data-the-dataset-and-the-database)
6. [Module-by-module reference](#6-module-by-module-reference)
7. [End-to-end flows, step by step](#7-end-to-end-flows-step-by-step)
8. [ML concepts used, and why](#8-ml-concepts-used-and-why)
9. [The model registry](#9-the-model-registry)
10. [FastAPI reference](#10-fastapi-reference)
11. [Gradio app reference](#11-gradio-app-reference)
12. [Design decisions and gotchas](#12-design-decisions-and-gotchas)
13. [Troubleshooting](#13-troubleshooting)
14. [How to extend the project](#14-how-to-extend-the-project)
15. [Known limitations](#15-known-limitations)

---

## 1. What the project does

**Goal:** predict whether a telecom customer will **churn** (cancel their service), so a retention team can contact the riskiest customers first.

**Input (7 fields):** `gender`, `SeniorCitizen`, `Partner`, `tenure` (months), `Contract`, `MonthlyCharges`, `PaymentMethod`.

**Output:** a Yes/No prediction, a churn **probability** (0–1) and a **risk tier** (Low / Medium / High).

**The system has four parts:**
| Part | Purpose |
| :--- | :--- |
| Training pipeline | clean data → engineer features → balance classes → train and compare 3 models → register the best |
| Model registry | keeps every trained model plus its metrics, and records which one is *active* |
| FastAPI service | REST API so other systems can request predictions |
| Gradio app | web UI for predictions, history, data management, training and insights |

Predictions from both the API and the UI are stored in a SQLite database.

---

## 2. Technology stack

Versions installed in `venv`:

| Library | Version | Used for |
| :--- | :--- | :--- |
| Python | 3.10 | language |
| pandas | 2.3.3 | tabular data, one-hot encoding |
| scikit-learn | 1.7.2 | models, Pipeline, StandardScaler, metrics, train/test split |
| imbalanced-learn | 0.14.2 | SMOTE oversampling |
| joblib | — | saving/loading trained models (`.pkl`) |
| matplotlib + seaborn | — | EDA and evaluation charts |
| FastAPI | 0.162.5 | REST API (with Pydantic validation, auto docs) |
| uvicorn | — | ASGI server that runs FastAPI |
| Gradio | 6.33.1 | web UI |
| SQLite (`sqlite3`) | built in | storing predictions and customer records |
| Pillow | — | converting matplotlib figures to images for the UI |

Full list: `requirements.txt` (unpinned minimum versions).

---

## 3. Project structure

```
telco_churn_gradio_app/
├── api.py                      FastAPI service (REST endpoints)
├── app.py                      Gradio web app (5 tabs)
├── requirements.txt            Python dependencies
├── DEVELOPER.md                this guide
├── FLOW_DOCUMENT.md            architecture & flow diagrams
├── INTERVIEW_GUIDE.md          reasoning, results, interview Q&A
├── churn_predictions.db        SQLite database (live data)
├── data/
│   └── customer_data.csv       training dataset (3,999 raw rows)
├── assets/eda/                 generated charts + eda_summary.json
├── utils/
│   ├── preprocess_utils.py     cleaning, feature engineering, inference alignment
│   ├── eda_utils.py            exploratory data analysis
│   ├── train_model.py          training, comparison, evaluation, registry I/O
│   ├── visuals_utils.py        feature-importance dashboard for the UI
│   ├── db_utils.py             SQLite access + registry helpers used by the UI
│   └── models/
│       ├── model_registry.json registry of trained models + active_model
│       └── *.pkl               saved (pipeline, feature_cols) tuples
├── _archive/                   old files moved out of the way (safe to delete)
└── venv/                       virtual environment
```

> `utils/models/` contains older `.pkl` files from 2025 (before the current pipeline) and the newer `telco_gradientboosting_*.pkl` files. Only entries listed in the registry can be activated.

---

## 4. Setup and running

**Requirements:** Python 3.10+.

```powershell
cd D:\telco_churn_gradio_app
py -3.10 -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

> **Always run commands from the project root** (`D:\telco_churn_gradio_app`). The database path `churn_predictions.db` and some registry paths are *relative*, so running from another folder will create an empty second database or fail to find files. See [Gotchas](#12-design-decisions-and-gotchas).

### Step 1 — EDA (optional, regenerates the charts)
```powershell
.\venv\Scripts\python.exe -m utils.eda_utils
```
Writes four charts and `eda_summary.json` into `assets/eda/`.

### Step 2 — Train and compare models
```powershell
.\venv\Scripts\python.exe -m utils.train_model
```
Trains the three models, writes `model_comparison.png` and `roc_and_confusion_matrix.png`, saves a timestamped `.pkl`, and makes it the active model in the registry. Each run *adds* a new registry entry.

### Step 3 — Start the API
```powershell
.\venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```
Swagger UI: http://127.0.0.1:8000/docs · ReDoc: http://127.0.0.1:8000/redoc

### Step 4 — Start the web app
```powershell
.\venv\Scripts\python.exe app.py
```
Opens at http://127.0.0.1:7860. Startup can take 20–30 seconds because scikit-learn, pandas and Gradio are slow to import on some machines (see [Troubleshooting](#13-troubleshooting)).

The API and the web app are independent processes; you can run either or both. They share the same database and registry files.

---

## 5. Data: the dataset and the database

### 5.1 The training dataset — `data/customer_data.csv`
| Column | Type | Meaning |
| :--- | :--- | :--- |
| `gender` | text | Male / Female |
| `SeniorCitizen` | 0/1 | senior citizen flag |
| `Partner` | text | Yes / No |
| `tenure` | int | months as a customer (0–72) |
| `Contract` | text | Month-to-month / One year / Two year |
| `MonthlyCharges` | float | monthly bill (18.25–118.65) |
| `PaymentMethod` | text | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) |
| `Churn` | text | **target**: Yes / No |
| `timestamp` | text | load time (dropped during cleaning) |

**Facts from the EDA** (`assets/eda/eda_summary.json`):
- 3,999 raw rows → 3,974 after cleaning (25 removed as duplicates or invalid).
- Churn rate **26.37%** (1,048 Yes / 2,926 No) — an **imbalanced** problem.
- Churn by contract: Month-to-month 42.9%, One year 11.0%, Two year 2.0%.
- Churn by payment: Electronic check 45.1%, Mailed check 18.4%, Bank transfer 17.6%, Credit card 14.4%.

### 5.2 The SQLite database — `churn_predictions.db`
Two tables, created automatically when `utils/db_utils.py` is imported:

**`prediction_history`** — one row per prediction made by the API or UI.
| Column | Notes |
| :--- | :--- |
| `id` | auto-increment primary key |
| `gender, SeniorCitizen, Partner, tenure, Contract, MonthlyCharges, PaymentMethod` | the input |
| `prediction` | "Yes" / "No" |
| `probability` | churn probability (0–1) |
| `timestamp` | when predicted |

**`customer_data`** — the customer records table shown in the **Data** tab.
Same input columns, plus `Churn` (text) and `timestamp`. It was seeded from the CSV and grows from CSV uploads, manual additions and (see below) predictions.

**What gets written when:**
| Action | `prediction_history` | `customer_data` |
| :--- | :--- | :--- |
| `POST /predict` (log_to_db=true) or UI Predict | ✔ new row | ✔ new row (with `Churn` = predicted label) |
| `POST /predict/batch` | ✖ not logged | ✖ |
| UI Data → upload CSV | ✖ | ✔ rows appended |
| UI Data → add customer | ✖ | ✔ |
| UI Data → save / delete | ✖ | ✔ updated / deleted |

> The tenure and monthly-charge **valid ranges** used by the UI form come from `SELECT MIN/MAX` on `customer_data` (`get_numeric_ranges`). That is why the form shows 0–72 and 18.25–118.65.

---

## 6. Module-by-module reference

### 6.1 `utils/preprocess_utils.py` — the heart of consistency
Shared by training **and** serving. Keeping this logic in one place is what prevents *training–serving skew*.

| Function | What it does |
| :--- | :--- |
| `clean_dataframe(df, require_target)` | drops `customerID`/`timestamp`; removes blank `TotalCharges` rows if present; keeps only the 7 core features (+ `Churn`); drops nulls and duplicates; casts types; maps `Churn` Yes/No → 1/0 |
| `engineer_features(df)` | adds `EstimatedTotalSpend`, `ChargesPerTenure`, `IsLongTermContract`, `IsAutoPay`, `TenureGroup` |
| `preprocess_for_training(df)` | clean → engineer → `pd.get_dummies(drop_first=True)`; returns the feature matrix with `Churn` |
| `prepare_inference_dataframe(input_dict, feature_cols)` | for ONE customer: build a one-row DataFrame, engineer features, one-hot encode, **add any missing columns as 0, and reorder to exactly `feature_cols`** |

Constants: `BASE_DIR` (project root, computed from the file location, so it is correct from anywhere), `DEFAULT_CSV_PATH`, `CORE_FEATURES`.

**Feature definitions**
| Feature | Formula | Intuition |
| :--- | :--- | :--- |
| `EstimatedTotalSpend` | `tenure × MonthlyCharges` | approximate lifetime value |
| `ChargesPerTenure` | `MonthlyCharges / (tenure + 1)` | price shock for new customers (`+1` avoids dividing by 0) |
| `IsLongTermContract` | 1 if One/Two year | collapses the strongest signal into a flag |
| `IsAutoPay` | 1 if payment contains "automatic" | automatic payers churn less |
| `TenureGroup` | 0-12m, 13-24m, 25-48m, 49m+ | lets linear models capture non-linear tenure effects |

**Why `prepare_inference_dataframe` needs the alignment step:** `pd.get_dummies` on one row only creates columns for the categories *present in that row*. The model was trained on many more columns, so the missing ones are filled with 0 and all columns are put in training order.

### 6.2 `utils/train_model.py` — training and registry
| Function | What it does |
| :--- | :--- |
| `load_and_preprocess(csv_path)` | read CSV → `preprocess_for_training` |
| `_build_candidate_models()` | returns three `Pipeline(StandardScaler → classifier)` objects: Logistic Regression (`max_iter=1000`), Random Forest (`n_estimators=200, max_depth=10`), Gradient Boosting (`n_estimators=150, learning_rate=0.08`); all `random_state=42` |
| `_save_evaluation_plots(...)` | writes `model_comparison.png` (bar chart of 5 metrics × 3 models) and `roc_and_confusion_matrix.png` |
| `train_and_save_model(train_ratio, use_smote, csv_path)` | the full training run (see [flow 7.1](#71-training-flow)) → returns `(model_name, summary_text)` |
| `load_registry()` / `save_registry()` | read/write `model_registry.json` |
| `get_active_model()` | registry entry of the active model |
| `load_active_model()` | loads `(pipeline, feature_cols)` from the `.pkl`; tries the registry path, then falls back to `utils/models/<name>` |
| `predict_from_input(dict)` | convenience: load model → prepare input → predict |

Running the module directly (`python -m utils.train_model`) trains with defaults (80% train, SMOTE on).

### 6.3 `utils/eda_utils.py`
`run_eda()` cleans the data, engineers features, computes the summary statistics, and saves four charts:
`churn_distribution.png`, `churn_by_contract_and_payment.png`, `numeric_distributions.png` (boxplots), `correlation_heatmap.png`; plus `eda_summary.json`.

### 6.4 `utils/visuals_utils.py`
`model_summary()` powers the **Insights** tab. It loads the active model, extracts either **coefficients** (Logistic Regression: `coef_`) or **feature importances** (tree models: `feature_importances_`) via `_extract_feature_scores`, and draws a 2×2 dashboard: top-10 bar chart, impact-direction scatter, distribution histogram, and a table. It returns a text summary and the image as a NumPy array.

### 6.5 `utils/db_utils.py`
| Function | Purpose |
| :--- | :--- |
| `init_db()` | creates `prediction_history` (runs on import) |
| `create_customer_data_table()` | creates `customer_data` (runs on import) |
| `insert_prediction(record)` | inserts into `prediction_history` **and** a copy into `customer_data` (`prediction` renamed to `Churn`, `probability` removed) in one transaction |
| `fetch_predictions(offset, limit)` | newest-first page of history |
| `fetch_filtered_predictions(...)` | same with optional gender / contract / prediction filters |
| `count_predictions()`, `count_filtered_predictions(...)` | totals, used to compute the number of pages |
| `fetch_records()` | all of `customer_data` |
| `upload_csv(file)` | validates (≥100 rows, required columns), renames `prediction`→`Churn` if present, appends to `customer_data` |
| `get_numeric_ranges()` | min/max tenure and monthly charges from `customer_data` |
| `load_registry/save_registry/get_active_model/set_active_model/list_models` | registry helpers used by the UI |
| `load_active_model_from_registry()` | loads the active model for the Insights tab |

All filters use **parameterised SQL** (`?` placeholders), which prevents SQL injection.

### 6.6 `api.py`
FastAPI app (`version 2.0.0`) with CORS open to all origins (fine for development; restrict in production). Defines the Pydantic models `CustomerFeatures`, `PredictionResponse`, `BatchPredictionRequest`, `TrainRequest`, the helper `_risk_tier(prob)` and the six endpoints in [section 10](#10-fastapi-reference).

### 6.7 `app.py`
The Gradio UI plus its handler functions. Detailed in [section 11](#11-gradio-app-reference).

---

## 7. End-to-end flows, step by step

### 7.1 Training flow
Triggered by `python -m utils.train_model`, `POST /train`, or the **Models → Train model** button.

1. **Load** `data/customer_data.csv`.
2. **Clean:** drop ID/timestamp, nulls, duplicates; fix types; map target to 0/1.
3. **Engineer features** (5 new columns).
4. **One-hot encode** categoricals (`drop_first=True`).
5. **Split** `X` (features) and `y` (`Churn`).
6. **Stratified train/test split** (`train_size` = slider value, default 0.8; `random_state=42`).
7. **SMOTE** on the training portion only (if enabled).
8. **For each of the 3 pipelines:** fit on the (balanced) training data → predict the untouched test set → compute accuracy, precision, recall, F1, ROC-AUC, confusion matrix, classification report.
9. **Pick the winner:** highest ROC-AUC, F1 as tie-breaker.
10. **Save charts** (comparison + ROC/confusion matrix).
11. **Save the model:** `joblib.dump((pipeline, feature_cols), "telco_<algorithm>_<timestamp>.pkl")`.
12. **Register:** append an entry (metrics, all three models' comparison, SMOTE flag, timestamp) and set `active_model` to it.

### 7.2 Prediction flow (API and UI)
1. **Receive** a customer (JSON for the API, form for the UI).
2. **Validate:** the API uses Pydantic (types, ranges, allowed values); the UI checks all fields are filled and tenure/charges are within the data's observed range.
3. **Load the active model** from the registry — on every request, so a model switch takes effect immediately.
4. **`prepare_inference_dataframe`:** engineer features, one-hot encode, align to `feature_cols`.
5. **`model.predict()`** gives the class; **`model.predict_proba()[0][1]`** gives the churn probability.
6. **Risk tier:** ≥ 0.70 High, ≥ 0.40 Medium, else Low.
7. **Log** to `prediction_history` (and `customer_data`) — skipped for batch calls and when `log_to_db=false`.
8. **Return** JSON (API) or render the result card (UI).

### 7.3 Model switch flow
Models tab → choose a model → **Set active** → `set_active_model()` rewrites `active_model` in `model_registry.json` → the next prediction loads that model. No restart needed.

### 7.4 CSV upload flow
Data tab → drop CSV → `upload_csv()` checks ≥ 100 rows and required columns → appends to `customer_data`. The stats cards and Data table update after **Reload**.

### 7.5 History flow
Opening the **History** tab calls `history_apply` → `fetch_filtered_predictions` (page 1) and `count_filtered_predictions` (to show "Page X of Y"). **Previous/Next** step the page number, clamped between 1 and the last page; changing a filter returns to page 1.

---

## 8. ML concepts used, and why

| Concept | What it is | Why it is used here |
| :--- | :--- | :--- |
| **Binary classification** | predict one of two classes | churn is Yes/No |
| **Class imbalance** | one class is much rarer (26% churn) | accuracy alone would be misleading |
| **Stratified split** | keep class ratio in train and test | fair, stable evaluation |
| **SMOTE** | synthesise new minority-class samples by interpolating between neighbours | helps the model learn churn patterns; **applied to training data only** to avoid leakage |
| **Data leakage** | test information influencing training | would inflate scores falsely |
| **One-hot encoding** | turn categories into 0/1 columns | models need numbers; avoids fake ordering |
| **`drop_first=True`** | drop one dummy per category | avoids the dummy-variable trap (collinearity) |
| **Feature engineering** | build informative columns from raw ones | adds domain knowledge (price shock, auto-pay, long-term) |
| **StandardScaler** | rescale to mean 0, std 1 | Logistic Regression is scale-sensitive; fitted only on training data inside the pipeline |
| **Pipeline** | scaler + model bundled as one object | the same scaling is applied automatically at inference |
| **Logistic Regression** | linear model giving probabilities | simple, interpretable baseline |
| **Random Forest** | many decorrelated decision trees averaged | handles non-linearity; depth limit curbs overfitting |
| **Gradient Boosting** | trees built sequentially, each correcting the last | typically strongest on tabular data |
| **Precision / Recall / F1** | quality of the positive (churn) predictions | the business cares about catching churners without wasting offers |
| **ROC-AUC** | threshold-free ranking quality | primary selection metric |
| **Confusion matrix** | counts of TP/FP/TN/FN | shows the actual kinds of mistakes |
| **Model registry** | versioned record of models + metrics | reproducibility, comparison, instant rollback |
| **Training–serving skew** | preprocessing differs between training and production | prevented by one shared preprocessing module |

**Latest results** (795 test customers, SMOTE on)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 0.7648 | 0.5434 | 0.6857 | 0.6063 | 0.8249 |
| Random Forest | 0.7673 | 0.5483 | 0.6762 | 0.6055 | 0.8229 |
| **Gradient Boosting** | 0.7673 | 0.5458 | 0.7095 | 0.6170 | **0.8284** |

---

## 9. The model registry

File: `utils/models/model_registry.json`

```json
{
  "models": [
    {
      "name": "telco_gradientboosting_20261218_151932.pkl",
      "algorithm": "GradientBoosting",
      "path": "utils\\models\\telco_gradientboosting_20261218_151932.pkl",
      "accuracy": 0.7673, "precision": 0.5458, "recall": 0.7095,
      "f1_score": 0.617, "roc_auc": 0.8284,
      "smote_applied": true,
      "comparison": { "LogisticRegression": {...}, "RandomForest": {...}, "GradientBoosting": {...} },
      "trained_at": "2026-12-18 15:19:32"
    }
  ],
  "active_model": "telco_gradientboosting_20261218_151932.pkl"
}
```

- Each `.pkl` is a Python tuple `(pipeline, feature_cols)` saved with joblib. `feature_cols` is the exact ordered column list the model was trained on.
- Older entries (April 2025) are simpler (`name`, `path`, `accuracy`, `trained_at`) and have inconsistent path styles; the loaders tolerate this by falling back to `utils/models/<name>`.
- Only `active_model` is used for predictions.
- **Security note:** joblib/pickle files can run code when loaded. Only load model files you created yourself.

---

## 10. FastAPI reference

Base URL: `http://127.0.0.1:8000`

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| GET | `/health` | `{"status":"healthy","active_model":...}` or `{"status":"degraded","detail":...}` |
| GET | `/model/info` | active model entry and the number of registered models (404 if none) |
| POST | `/predict?log_to_db=true` | one prediction (optionally not logged) |
| POST | `/predict/batch` | list of customers; never logged |
| GET | `/predictions/history` | query: `gender`, `contract`, `prediction`, `page` (≥1), `page_size` (1–100) |
| POST | `/train` | body: `train_ratio` (0.5–0.95), `use_smote` |

### Request validation (Pydantic `CustomerFeatures`)
| Field | Rule |
| :--- | :--- |
| `gender` | `"Male"` or `"Female"` |
| `SeniorCitizen` | integer 0–1 |
| `Partner` | `"Yes"` or `"No"` |
| `tenure` | integer 0–120 |
| `Contract` | `"Month-to-month"`, `"One year"`, `"Two year"` |
| `MonthlyCharges` | float 0–500 |
| `PaymentMethod` | one of the four allowed strings |

Invalid input returns **HTTP 422** with details of the offending field.

### Example
```powershell
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"gender\":\"Female\",\"SeniorCitizen\":0,\"Partner\":\"No\",\"tenure\":3,\"Contract\":\"Month-to-month\",\"MonthlyCharges\":85.5,\"PaymentMethod\":\"Electronic check\"}"
```
Response:
```json
{
  "churn_prediction": "Yes",
  "churn_probability": 0.829,
  "risk_level": "High",
  "model_used": "telco_gradientboosting_20261218_151932.pkl",
  "timestamp": "2026-12-18 15:18:41"
}
```

**Status codes:** 200 OK · 404 no active model (`/model/info`) · 422 invalid input · 500 model loading or training failure.

---

## 11. Gradio app reference

`app.py` is organised as: imports and config → helper/handler functions → CSS/theme → the `gr.Blocks` layout → `demo.launch`.

### 11.1 Handler functions
| Function | Purpose |
| :--- | :--- |
| `validate_inputs(tenure, charges)` | checks values are within the observed min/max from the database |
| `predict_churn(...)` | validates, loads the active model, predicts, logs, returns the HTML result card |
| `dashboard_stats()` | HTML for the four stat cards (counts, churn share, active model) |
| `update_filtered_history`, `history_apply`, `history_step` | history table and paging |
| `fetch_data()` | loads `customer_data` for the Data tab |
| `add_customer`, `update_record`, `delete_single_row` | create / update / delete in `customer_data` |
| `train_model_interface(ratio, smote)` | calls `train_and_save_model`, formats the report |
| `train_model_from_db()` | kept for compatibility; uses the same trainer as above |
| `refresh_models_ui()` | model names and the active model for the dropdown |
| `_patient_url_ok` | makes Gradio's startup check wait longer (see Gotchas) |

### 11.2 Tabs
| Tab | What you can do |
| :--- | :--- |
| 🔮 **Predict** | enter a customer, get a result card (headline, risk pill, probability bar, input summary); two clickable examples |
| 📜 **History** | filter by gender / contract / prediction; page with Previous/Next; loads automatically when opened |
| 🗂️ **Data** | upload CSV (≥100 rows), add a customer, edit cells and **Save**, **Delete** the selected row, **Reload** |
| 🧠 **Models** | train a model (split slider, SMOTE checkbox), see the training report, switch the active model |
| 📊 **Insights** | generate feature importance / coefficient charts for the active model |

The stat cards at the top refresh after a prediction, training run or model switch.

### 11.3 Styling
`CSS` (custom classes `hero`, `kpi`, `card`, `result`, `gauge`, `pill`…) and `THEME` (Gradio Soft, indigo/violet) are passed to `demo.launch(theme=..., css=...)` as required by Gradio 6. Colours use Gradio's own theme variables so light and dark mode both work.

---

## 12. Design decisions and gotchas

**Decisions**
1. **One preprocessing module** for training and serving → no skew.
2. **SMOTE after the split, on training only** → no leakage.
3. **Scaler inside the Pipeline** → inference needs no separate scaler file.
4. **Model chosen by ROC-AUC** (F1 tie-break) → best ranking on imbalanced data.
5. **Registry + timestamped files** → every model is kept, switching is instant.
6. **Model loaded per request** → UI model switching works without restart (small speed cost; cache it if you need throughput).
7. **SQLite** → zero-setup persistence suitable for a single-user demo.
8. **Parameterised SQL** → safe against injection.

**Gotchas**
- **Run from the project root.** `churn_predictions.db` is opened with a relative path in `db_utils.py` and `app.py`. Running elsewhere silently creates a new, empty database.
- **Training reads the CSV, not the database.** Records you add or upload do not affect training.
- **Predictions are also saved as customer rows** with the *predicted* label in `Churn`. Do not treat them as real outcomes.
- **`customer_data` seeding:** if the table is empty, `get_numeric_ranges()` returns `None` values and the form validation breaks. Keep data in the table.
- **Slow startup:** Gradio's own "is localhost reachable" check times out after ~3 s on slow machines. `app.py` replaces it with a version that waits up to 30 s.
- **Registry has mixed old/new entries.** Old entries lack metrics such as `roc_auc`; do not assume all keys exist.
- **UI text and docs:** the UI shows "₹" for currency symbols; the dataset itself has no currency.

---

## 13. Troubleshooting

| Symptom | Likely cause | Fix |
| :--- | :--- | :--- |
| `ModuleNotFoundError: utils` | running from the wrong folder | `cd` to the project root; use `python -m utils.train_model` |
| `ValueError: When localhost is not accessible...` | slow startup tripped Gradio's check | already patched in `app.py`; wait and retry; check proxy/VPN settings |
| Browser shows nothing after launch | server still importing libraries | wait 20–30 s, then refresh |
| `Model registry not found` / `No active model set` | no model trained yet | run `python -m utils.train_model` |
| `Active model file ... does not exist` | `.pkl` deleted but still in registry | train again or activate another model |
| Predict form says "Tenure must be between…" | value outside the observed data range | enter a value within the shown range |
| History empty | no predictions yet | make a prediction first |
| Port 7860 or 8000 in use | an earlier instance is running | stop it, or change the port |
| Unicode error printing results in a Windows console | console code page | set `PYTHONIOENCODING=utf-8` |
| `InconsistentVersionWarning` when loading a model | model saved with a different scikit-learn version | retrain with the installed version |

---

## 14. How to extend the project

| Goal | Where to change |
| :--- | :--- |
| Add a new feature | add it in `engineer_features` (one place), retrain; serving picks it up automatically |
| Add a new algorithm | add it to `_build_candidate_models()` in `train_model.py` |
| Tune hyper-parameters | replace fixed parameters with `GridSearchCV`/Optuna inside `train_and_save_model` |
| Change the risk thresholds | `_risk_tier()` in `api.py` and the tier logic in `predict_churn()` in `app.py` |
| Cache the model | load once into a module variable and reload only when `active_model` changes |
| Add an API endpoint | add a route in `api.py`; reuse `prepare_inference_dataframe` |
| Add a UI tab | add a `gr.Tab` block in `app.py` and wire the handlers |
| Train on database data | read `fetch_records()` in `load_and_preprocess`, using only rows with true outcomes |
| Add tests | test `clean_dataframe`, `engineer_features` and `prepare_inference_dataframe` first (pure functions); then `/predict` with FastAPI's `TestClient` |
| Production deployment | Docker, PostgreSQL, authentication, restricted CORS, model storage in object storage, monitoring for drift |

---

## 15. Known limitations

1. Only 7 simple input features — the main limit on accuracy.
2. Retraining ignores database records (CSV only).
3. Predicted labels are stored in `customer_data` as if they were outcomes.
4. No cross-validation or hyper-parameter search; a single split with fixed parameters.
5. Default 0.5 class threshold and fixed risk bands, not cost-optimised.
6. SQLite, no authentication, CORS open to all origins.
7. No automated tests.
8. `requirements.txt` has minimum versions only, not pinned.
