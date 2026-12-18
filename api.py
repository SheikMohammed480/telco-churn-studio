from datetime import datetime
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from utils.db_utils import (
    fetch_filtered_predictions,
    fetch_predictions,
    init_db,
    insert_prediction,
)
from utils.preprocess_utils import prepare_inference_dataframe
from utils.train_model import (
    get_active_model,
    load_active_model,
    load_registry,
    train_and_save_model,
)

init_db()

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="Classical ML classification API (Logistic Regression, Random Forest, Gradient Boosting + SMOTE) with SQLite prediction logging.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CustomerFeatures(BaseModel):
    gender: Literal["Male", "Female"] = Field(..., example="Female")
    SeniorCitizen: int = Field(..., ge=0, le=1, example=0)
    Partner: Literal["Yes", "No"] = Field(..., example="No")
    tenure: int = Field(..., ge=0, le=120, example=3)
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(..., example="Month-to-month")
    MonthlyCharges: float = Field(..., ge=0.0, le=500.0, example=85.5)
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., example="Electronic check")


class PredictionResponse(BaseModel):
    churn_prediction: Literal["Yes", "No"]
    churn_probability: float
    risk_level: Literal["Low", "Medium", "High"]
    model_used: str
    timestamp: str


class BatchPredictionRequest(BaseModel):
    customers: List[CustomerFeatures]


class TrainRequest(BaseModel):
    train_ratio: float = Field(0.8, ge=0.5, le=0.95)
    use_smote: bool = True


def _risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


@app.get("/health")
def health_check():
    """Verify API and active model readiness."""
    try:
        active = get_active_model()
        return {"status": "healthy", "active_model": active["name"]}
    except Exception as exc:
        return {"status": "degraded", "detail": str(exc)}


@app.get("/model/info")
def model_info():
    """Return active model metadata, evaluation metrics, and algorithm comparison."""
    try:
        active = get_active_model()
        registry = load_registry()
        return {
            "active_model": active,
            "total_registered_models": len(registry.get("models", [])),
        }
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerFeatures, log_to_db: bool = Query(True)):
    """Predict customer churn probability for a single customer and optionally log to SQLite."""
    try:
        model, feature_cols = load_active_model()
        active_meta = get_active_model()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model loading failed: {exc}")

    input_dict = customer.model_dump()
    df_input = prepare_inference_dataframe(input_dict, feature_cols)

    pred_int = int(model.predict(df_input)[0])
    prob = round(float(model.predict_proba(df_input)[0][1]), 4)
    label = "Yes" if pred_int == 1 else "No"
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if log_to_db:
        record = {
            **input_dict,
            "prediction": label,
            "probability": prob,
            "timestamp": ts,
        }
        insert_prediction(record)

    return PredictionResponse(
        churn_prediction=label,
        churn_probability=prob,
        risk_level=_risk_tier(prob),
        model_used=active_meta["name"],
        timestamp=ts,
    )


@app.post("/predict/batch", response_model=List[PredictionResponse])
def predict_batch(payload: BatchPredictionRequest):
    """Predict churn for a batch of customers without writing to prediction history."""
    return [predict_churn(c, log_to_db=False) for c in payload.customers]


@app.get("/predictions/history")
def get_prediction_history(
    gender: Optional[str] = None,
    contract: Optional[str] = None,
    prediction: Optional[str] = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
):
    """Retrieve paginated prediction history from SQLite."""
    offset = (page - 1) * page_size
    if gender or contract or prediction:
        df = fetch_filtered_predictions(gender, contract, prediction, offset=offset, limit=page_size)
    else:
        df = fetch_predictions(offset=offset, limit=page_size)
    return {"page": page, "page_size": page_size, "records": df.to_dict(orient="records")}


@app.post("/train")
def retrain_models(req: TrainRequest):
    """Retrain and compare Logistic Regression, Random Forest, and Gradient Boosting models."""
    try:
        model_name, summary = train_and_save_model(
            train_ratio=req.train_ratio,
            use_smote=req.use_smote,
        )
        return {"status": "success", "active_model": model_name, "summary": summary}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}")
