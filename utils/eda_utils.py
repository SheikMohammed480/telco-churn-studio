import json
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from utils.preprocess_utils import BASE_DIR, DEFAULT_CSV_PATH, clean_dataframe, engineer_features

EDA_OUTPUT_DIR = os.path.join(BASE_DIR, "assets", "eda")


def run_eda(csv_path: str = DEFAULT_CSV_PATH, output_dir: str = EDA_OUTPUT_DIR) -> dict:
    """
    Perform Exploratory Data Analysis (EDA) on the Telco Churn dataset,
    save summary statistics to JSON, and generate visual plots.
    """
    os.makedirs(output_dir, exist_ok=True)
    raw_df = pd.read_csv(csv_path)
    df = clean_dataframe(raw_df, require_target=True)
    df_eng = engineer_features(df)

    churn_rate = float(df["Churn"].mean())
    summary = {
        "raw_rows": int(raw_df.shape[0]),
        "cleaned_rows": int(df.shape[0]),
        "duplicates_removed": int(raw_df.shape[0] - df.shape[0]),
        "churn_rate_pct": round(churn_rate * 100, 2),
        "churn_counts": {
            "No (0)": int((df["Churn"] == 0).sum()),
            "Yes (1)": int((df["Churn"] == 1).sum()),
        },
        "numeric_summary": df[["tenure", "MonthlyCharges", "SeniorCitizen"]].describe().round(2).to_dict(),
        "churn_rate_by_contract_pct": (df.groupby("Contract")["Churn"].mean() * 100).round(2).to_dict(),
        "churn_rate_by_payment_pct": (df.groupby("PaymentMethod")["Churn"].mean() * 100).round(2).to_dict(),
    }

    # 1. Churn Distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["Churn"].map({0: "Retained (No)", 1: "Churned (Yes)"}).value_counts()
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=["#2ecc71", "#e74c3c"], legend=False, ax=ax)
    ax.set_title(f"Customer Churn Distribution (Churn Rate: {summary['churn_rate_pct']}%)")
    ax.set_ylabel("Customer Count")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "churn_distribution.png"), dpi=120)
    plt.close(fig)

    # 2. Churn by Contract & Payment Method
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    contract_df = (df.groupby("Contract")["Churn"].mean() * 100).reset_index()
    sns.barplot(data=contract_df, x="Contract", y="Churn", hue="Contract", palette="viridis", legend=False, ax=axes[0])
    axes[0].set_title("Churn Rate (%) by Contract Type")
    axes[0].set_ylabel("Churn Rate (%)")

    payment_df = (df.groupby("PaymentMethod")["Churn"].mean() * 100).reset_index()
    sns.barplot(data=payment_df, x="PaymentMethod", y="Churn", hue="PaymentMethod", palette="magma", legend=False, ax=axes[1])
    axes[1].set_title("Churn Rate (%) by Payment Method")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "churn_by_contract_and_payment.png"), dpi=120)
    plt.close(fig)

    # 3. Numeric Distributions (Tenure & MonthlyCharges vs Churn)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=df, x="Churn", y="tenure", hue="Churn", palette=["#2ecc71", "#e74c3c"], legend=False, ax=axes[0])
    axes[0].set_title("Tenure (Months) vs Churn")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["No (0)", "Yes (1)"])

    sns.boxplot(data=df, x="Churn", y="MonthlyCharges", hue="Churn", palette=["#2ecc71", "#e74c3c"], legend=False, ax=axes[1])
    axes[1].set_title("Monthly Charges vs Churn")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["No (0)", "Yes (1)"])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "numeric_distributions.png"), dpi=120)
    plt.close(fig)

    # 4. Correlation Heatmap (numeric + engineered features)
    num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "EstimatedTotalSpend", "ChargesPerTenure", "IsLongTermContract", "IsAutoPay", "Churn"]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(df_eng[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap (with Engineered Features)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "correlation_heatmap.png"), dpi=120)
    plt.close(fig)

    summary_path = os.path.join(output_dir, "eda_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    return summary


if __name__ == "__main__":
    res = run_eda()
    print(json.dumps(res, indent=2))
