import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from utils.db_utils import load_active_model_from_registry


def _extract_feature_scores(model, feature_cols):
    """Extract coefficients or feature importances from a Pipeline or raw sklearn estimator."""
    estimator = model.named_steps["classifier"] if hasattr(model, "named_steps") and "classifier" in model.named_steps else model

    if hasattr(estimator, "coef_"):
        return estimator.coef_[0], "Coefficient Value"
    if hasattr(estimator, "feature_importances_"):
        return estimator.feature_importances_, "Feature Importance"
    return None, None


def model_summary():
    model, feature_cols = load_active_model_from_registry()
    scores, score_label = _extract_feature_scores(model, feature_cols)

    if scores is None:
        return "Active model does not expose coefficients or feature importances.", None

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2)

    top_indices = np.argsort(np.abs(scores))[::-1][:10]
    top_features = [feature_cols[i] for i in top_indices]
    top_values = scores[top_indices]

    ax1 = fig.add_subplot(gs[0, 0])
    sns.barplot(x=top_values, y=top_features, hue=top_features, palette="viridis", legend=False, ax=ax1)
    ax1.set_title("Top 10 Feature Importances")
    ax1.set_xlabel(score_label)

    ax2 = fig.add_subplot(gs[0, 1])
    sns.scatterplot(x=top_values, y=top_features, ax=ax2, s=100, color="darkblue")
    ax2.axvline(x=0, color="red", linestyle="--")
    ax2.set_title("Feature Impact Direction")
    ax2.set_xlabel(score_label)

    ax3 = fig.add_subplot(gs[1, 0])
    sns.histplot(scores, bins=20, kde=True, ax=ax3, color="purple")
    ax3.set_title(f"Distribution of {score_label}s")
    ax3.set_xlabel(score_label)

    ax4 = fig.add_subplot(gs[1, 1])
    importance_df = pd.DataFrame({
        "Feature": top_features,
        "Score": top_values,
        "Absolute Impact": np.abs(top_values),
    }).sort_values("Absolute Impact", ascending=False)

    ax4.axis("off")
    table = ax4.table(
        cellText=importance_df.round(3).values,
        colLabels=importance_df.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    ax4.set_title("Top Features Table")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    img_array = np.array(Image.open(buf))
    buf.close()
    plt.close(fig)

    summary = (
        f"Model Summary:\n"
        f"• Number of features: {len(feature_cols)}\n"
        f"• Top positive driver: {top_features[np.argmax(top_values)]} ({np.max(top_values):.3f})\n"
        f"• Lowest / negative driver: {top_features[np.argmin(top_values)]} ({np.min(top_values):.3f})\n"
        f"• Mean absolute impact: {np.mean(np.abs(scores)):.3f}"
    )
    return summary, img_array
