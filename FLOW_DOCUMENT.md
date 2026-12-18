# Flow Document — Telco Customer Churn Prediction

This document explains the end-to-end architecture, data transformations, machine learning lifecycle, and serving workflow of the **Telco Customer Churn Prediction** project.

> For the reasoning behind every step, results and interview Q&A, see [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md).

---

## 1. High-Level System Architecture

```mermaid
flowchart LR
    CSV["data/customer_data.csv"] --> Clean["1. Data Cleaning\n(utils/preprocess_utils.py)"]
    Clean --> EDA["2. Exploratory Data Analysis\n(utils/eda_utils.py)"]
    Clean --> FE["3. Feature Engineering\n(Spend, TenureGroup, IsAutoPay)"]
    FE --> Split["4. Stratified Train/Test Split\n+ SMOTE Oversampling"]
    Split --> Train["5. Model Training & Comparison\n(LR vs RF vs GradientBoosting)"]
    Train --> Eval["6. Evaluation & Registry\n(ROC-AUC, F1, Confusion Matrix)"]
    Eval --> PKL["Saved Pipeline (.pkl)\n+ model_registry.json"]
    PKL --> API["7a. FastAPI REST Service\n(api.py -> /predict)"]
    PKL --> UI["7b. Gradio Web Studio\n(app.py)"]
    API --> DB["SQLite DB\n(churn_predictions.db)"]
    UI --> DB
```

---

## 2. Training & Evaluation Pipeline Flow

```mermaid
sequenceDiagram
    participant Dev as Developer / POST /train
    participant Prep as preprocess_utils.py
    participant Train as train_model.py
    participant Reg as model_registry.json

    Dev->>Prep: Load data/customer_data.csv
    Prep->>Prep: Drop nulls & duplicates, cast numeric types
    Prep->>Prep: Engineer EstimatedTotalSpend, ChargesPerTenure, IsLongTermContract, IsAutoPay, TenureGroup
    Prep->>Prep: One-hot encode categoricals (pd.get_dummies)
    Prep-->>Train: Clean feature matrix (X) & target (y)
    Train->>Train: Stratified 80/20 split
    Train->>Train: Apply SMOTE on training split only (prevents data leakage)
    loop For each candidate (LogisticRegression, RandomForest, GradientBoosting)
        Train->>Train: Fit Pipeline(StandardScaler + Classifier)
        Train->>Train: Compute Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
    end
    Train->>Train: Select best model by (ROC-AUC, F1)
    Train->>Reg: Save best Pipeline .pkl & comparison metrics, set active_model
```

---

## 3. Online Prediction Flow (FastAPI & Gradio)

```mermaid
flowchart TD
    Req["Incoming Customer JSON (POST /predict)\nor Gradio Form Input"] --> Val["Pydantic / Range Validation"]
    Val --> Load["Load active_model Pipeline & feature_cols\nfrom model_registry.json"]
    Load --> PrepInf["prepare_inference_dataframe()\nApply identical feature engineering + column alignment"]
    PrepInf --> Infer["model.predict() & model.predict_proba()"]
    Infer --> Tier{"Assign Risk Tier\nprob >= 0.70 -> High\nprob >= 0.40 -> Medium\nelse -> Low"}
    Tier --> Log["Insert prediction record into SQLite\n(prediction_history & customer_data)"]
    Log --> Resp["Return JSON / Formatted Summary"]
```

---

## 4. Key Design Decisions (Why It Works This Way)

1. **SMOTE Only on Training Data**: Synthetic oversampling (`SMOTE`) is applied *after* `train_test_split` on `X_train, y_train` only. The test set remains untouched so evaluation metrics reflect real-world imbalanced customer distributions.
2. **Unified Inference Preprocessing**: Both `api.py` (FastAPI) and `app.py` (Gradio) call `prepare_inference_dataframe(input_dict, feature_cols)` from `utils/preprocess_utils.py`, guaranteeing zero training-serving skew.
3. **StandardScaler Inside `sklearn.pipeline.Pipeline`**: Scaling is bundled inside the serialized `.pkl` pipeline so raw unscaled features can be passed directly at inference time.
4. **ROC-AUC Model Selection**: Because churn datasets are imbalanced, selecting the winning classifier by **ROC-AUC** (with F1 tie-breaker) rather than raw accuracy ensures better separation between churners and retained customers.
