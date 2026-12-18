import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV_PATH = os.path.join(BASE_DIR, "data", "customer_data.csv")

CORE_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "tenure",
    "Contract",
    "MonthlyCharges",
    "PaymentMethod",
]


def clean_dataframe(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Clean raw telco churn dataframe: drop duplicates/nulls and normalize numeric types."""
    df = df.copy()
    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)
    if "timestamp" in df.columns:
        df.drop(columns=["timestamp"], inplace=True)

    if "TotalCharges" in df.columns:
        df = df[df["TotalCharges"].astype(str).str.strip() != ""]
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    cols_to_keep = list(CORE_FEATURES) + (["Churn"] if require_target and "Churn" in df.columns else [])
    available = [c for c in cols_to_keep if c in df.columns]
    df = df[available].dropna().drop_duplicates()

    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").astype(int)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").astype(float)
    df = df.dropna()

    if require_target and "Churn" in df.columns:
        if df["Churn"].dtype == object:
            df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
        df = df.dropna(subset=["Churn"])
        df["Churn"] = df["Churn"].astype(int)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific features for customer churn prediction."""
    df = df.copy()
    df["EstimatedTotalSpend"] = df["tenure"] * df["MonthlyCharges"]
    df["ChargesPerTenure"] = df["MonthlyCharges"] / (df["tenure"] + 1.0)
    df["IsLongTermContract"] = df["Contract"].isin(["One year", "Two year"]).astype(int)
    df["IsAutoPay"] = df["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False).astype(int)

    # Tenure bucket
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 1000],
        labels=["0-12m", "13-24m", "25-48m", "49m+"],
    ).astype(str)
    return df


def preprocess_for_training(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning, feature engineering, and one-hot encoding pipeline for training."""
    cleaned = clean_dataframe(df, require_target=True)
    engineered = engineer_features(cleaned)
    return pd.get_dummies(engineered, drop_first=True)


def prepare_inference_dataframe(input_dict: dict, feature_cols: list) -> pd.DataFrame:
    """Apply identical feature engineering and column alignment for single-row inference."""
    df_input = pd.DataFrame([input_dict])
    df_input["SeniorCitizen"] = int(df_input["SeniorCitizen"].iloc[0])
    df_input["tenure"] = int(df_input["tenure"].iloc[0])
    df_input["MonthlyCharges"] = float(df_input["MonthlyCharges"].iloc[0])

    engineered = engineer_features(df_input)
    encoded = pd.get_dummies(engineered)

    for col in feature_cols:
        if col not in encoded.columns:
            encoded[col] = 0
    return encoded[feature_cols]
