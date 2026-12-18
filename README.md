# Telco Churn Studio

End-to-end telecom customer churn prediction: data cleaning, feature engineering, SMOTE class balancing, model comparison (Logistic Regression, Random Forest, Gradient Boosting), served through a **FastAPI** REST API and a **Gradio** web app, with **SQLite** prediction logging.

Given a customer's profile, it predicts whether they will leave, with a churn probability and a Low / Medium / High risk tier.

**Live demo:** https://sheik11111-telco-churn-studio.hf.space
*(Free hosting: the first load may take a moment, and predictions made on the site are cleared when it restarts.)*

## Features
- **Training pipeline:** clean → engineer features → stratified split → SMOTE (training data only) → train and compare 3 models → pick the best by ROC-AUC.
- **Model registry:** every trained model is saved with its metrics; switch the active model without restarting.
- **REST API:** single and batch prediction, history, retraining, with Pydantic validation and Swagger docs.
- **Web app:** Predict, History, Data, Models and Insights tabs.

## Results
Test set of 795 customers, SMOTE on:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 0.7648 | 0.5434 | 0.6857 | 0.6063 | 0.8249 |
| Random Forest | 0.7673 | 0.5483 | 0.6762 | 0.6055 | 0.8229 |
| **Gradient Boosting** | 0.7673 | 0.5458 | 0.7095 | 0.6170 | **0.8284** |

Churn rate in the data is 26.4%. Contract type and payment method are the strongest signals.

## Quick start
```bash
git clone https://github.com/SheikMohammed480/telco-churn-studio.git
cd telco-churn-studio
python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

python app.py                                   # web app  -> http://127.0.0.1:7860
uvicorn api:app --host 127.0.0.1 --port 8000    # REST API -> http://127.0.0.1:8000/docs
```
Run commands from the project root. The first start creates `churn_predictions.db` and loads `data/customer_data.csv` into it.

To retrain: `python -m utils.train_model`. To regenerate the EDA charts: `python -m utils.eda_utils`.

## API
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| GET | `/health` | status and active model |
| GET | `/model/info` | active model metadata |
| POST | `/predict` | predict one customer |
| POST | `/predict/batch` | predict many customers |
| GET | `/predictions/history` | paginated, filterable history |
| POST | `/train` | retrain and compare models |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"No","tenure":3,"Contract":"Month-to-month","MonthlyCharges":85.5,"PaymentMethod":"Electronic check"}'
```

## Docker
```bash
docker build -t telco-churn-studio .
docker run -p 7860:7860 telco-churn-studio                                              # web app
docker run -p 8000:8000 telco-churn-studio uvicorn api:app --host 0.0.0.0 --port 8000   # API
```

## Project layout
```
app.py            Gradio web app            api.py            FastAPI service
utils/            preprocessing, training, EDA, database, visuals, models/ + registry
data/             training dataset          assets/eda/       generated charts
```

## Documentation
- [DEVELOPER.md](DEVELOPER.md) — full walkthrough of files, flows and concepts
- [FLOW_DOCUMENT.md](FLOW_DOCUMENT.md) — architecture and flow diagrams
- [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md) — reasoning, results and Q&A

## Limitations
Only 7 input features; retraining uses the CSV rather than database records; no cross-validation or tuning; SQLite and no authentication (demo-grade); no automated tests. Details are in DEVELOPER.md.
