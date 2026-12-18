import json
import os
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils.preprocess_utils import (
    BASE_DIR,
    DEFAULT_CSV_PATH,
    prepare_inference_dataframe,
    preprocess_for_training,
)

CSV_PATH = DEFAULT_CSV_PATH
MODEL_DIR = os.path.join(BASE_DIR, "utils", "models")
MODEL_REGISTRY = os.path.join(MODEL_DIR, "model_registry.json")
REGISTRY_PATH = MODEL_REGISTRY
EDA_DIR = os.path.join(BASE_DIR, "assets", "eda")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(EDA_DIR, exist_ok=True)


def load_and_preprocess(csv_path: str = CSV_PATH) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return preprocess_for_training(df)


def _build_candidate_models():
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)),
        ]),
        "GradientBoosting": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, random_state=42)),
        ]),
    }


def _save_evaluation_plots(results: dict, y_test, best_name: str):
    # 1. Model Comparison Bar Chart
    comp_df = pd.DataFrame([
        {
            "Model": name,
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1": m["f1_score"],
            "ROC_AUC": m["roc_auc"],
        }
        for name, m in results.items()
    ])
    melted = comp_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title("Classification Model Comparison (Test Set)")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "model_comparison.png"), dpi=120)
    plt.close(fig)

    # 2. ROC Curves + Best Model Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, m in results.items():
        fpr, tpr, _ = roc_curve(y_test, m["y_prob"])
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {m['roc_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curves Comparison")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    cm = results[best_name]["confusion_matrix"]
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted No", "Predicted Yes"],
        yticklabels=["Actual No", "Actual Yes"],
        ax=axes[1],
    )
    axes[1].set_title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "roc_and_confusion_matrix.png"), dpi=120)
    plt.close(fig)


def train_and_save_model(train_ratio: float = 0.8, use_smote: bool = True, csv_path: str = CSV_PATH):
    df = load_and_preprocess(csv_path)
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_ratio, random_state=42, stratify=y
    )

    if use_smote:
        smote = SMOTE(random_state=42)
        X_train_fit, y_train_fit = smote.fit_resample(X_train, y_train)
    else:
        X_train_fit, y_train_fit = X_train, y_train

    candidates = _build_candidate_models()
    results = {}

    for name, pipeline in candidates.items():
        pipeline.fit(X_train_fit, y_train_fit)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        results[name] = {
            "pipeline": pipeline,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "report": classification_report(y_test, y_pred),
            "y_prob": y_prob,
        }

    # Select best model by ROC-AUC, then F1
    best_name = max(results, key=lambda k: (results[k]["roc_auc"], results[k]["f1_score"]))
    best_info = results[best_name]
    best_model = best_info["pipeline"]

    _save_evaluation_plots(results, y_test, best_name)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"telco_{best_name.lower()}_{timestamp}.pkl"
    model_path = os.path.join(MODEL_DIR, model_name)
    feature_cols = X.columns.tolist()
    joblib.dump((best_model, feature_cols), model_path)

    comparison_summary = {
        k: {
            "accuracy": v["accuracy"],
            "precision": v["precision"],
            "recall": v["recall"],
            "f1_score": v["f1_score"],
            "roc_auc": v["roc_auc"],
            "confusion_matrix": v["confusion_matrix"],
        }
        for k, v in results.items()
    }

    registry = load_registry()
    model_entry = {
        "name": model_name,
        "algorithm": best_name,
        "path": os.path.join("utils", "models", model_name),
        "accuracy": best_info["accuracy"],
        "precision": best_info["precision"],
        "recall": best_info["recall"],
        "f1_score": best_info["f1_score"],
        "roc_auc": best_info["roc_auc"],
        "smote_applied": use_smote,
        "comparison": comparison_summary,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    registry["models"].append(model_entry)
    registry["active_model"] = model_name
    save_registry(registry)

    summary_text = (
        f"Best Algorithm: {best_name} (SMOTE={use_smote})\n"
        f"Accuracy: {best_info['accuracy']:.4f} | F1: {best_info['f1_score']:.4f} | ROC-AUC: {best_info['roc_auc']:.4f}\n\n"
        f"Classification Report:\n{best_info['report']}"
    )
    return model_name, summary_text


def load_registry():
    if not os.path.exists(MODEL_REGISTRY):
        return {"models": [], "active_model": None}
    with open(MODEL_REGISTRY, "r", encoding="utf-8") as f:
        return json.load(f)


def save_registry(registry):
    with open(MODEL_REGISTRY, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=4)


def get_active_model():
    registry = load_registry()
    active_name = registry.get("active_model")
    if not active_name:
        raise Exception("No active model set.")
    for model in registry["models"]:
        if model["name"] == active_name:
            return model
    raise Exception(f"Active model '{active_name}' not found in registry.")


def load_active_model():
    model_info = get_active_model()
    raw_path = model_info["path"]
    candidate = raw_path if os.path.isabs(raw_path) else os.path.join(BASE_DIR, raw_path)
    if not os.path.exists(candidate):
        candidate = os.path.join(MODEL_DIR, model_info["name"])
    model, feature_cols = joblib.load(candidate)
    return model, feature_cols


def predict_from_input(input_dict: dict):
    model, feature_cols = load_active_model()
    df_input = prepare_inference_dataframe(input_dict, feature_cols)
    prediction = int(model.predict(df_input)[0])
    proba = float(model.predict_proba(df_input)[0][1])
    return prediction, proba


if __name__ == "__main__":
    name, report = train_and_save_model()
    print(f"Saved active model: {name}")
    print(report)
