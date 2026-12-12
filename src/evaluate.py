"""Metrics, error analysis, per-group checks and figures."""
import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from src.config import DECISION_THRESHOLD, FIGURES_DIR, UNSURE_HIGH, UNSURE_LOW


def compute_metrics(y_true, proba, threshold=DECISION_THRESHOLD):
    """Churn-class (label 1) metrics for one set of predictions."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


# ---------------------------------------------------------------- error analysis
def _cause(row):
    """Rule-based grouping of a wrong prediction (first matching rule wins)."""
    p = row["churn_probability"]
    if UNSURE_LOW <= p <= UNSURE_HIGH:
        return "Borderline probability (0.40-0.60)"
    if row["error_type"] == "False negative":      # churned, but model said stay
        if row["Contract"] != "Month-to-month" or row["tenure"] > 24:
            return "Churner with loyal-looking profile (long contract or tenure > 24)"
        return "Churner with low-risk services/pricing profile"
    # false positive: stayed, but model said churn
    if row["Contract"] == "Month-to-month" and row["InternetService"] == "Fiber optic":
        return "Stayer with high-risk profile (month-to-month + fiber)"
    if row["tenure"] < 12:
        return "Stayer with short tenure (< 12 months)"
    return "Other stayer flagged as churn"


def error_analysis(X_test, y_test, proba, threshold=DECISION_THRESHOLD):
    """All wrongly classified test rows with a cause group, plus a summary."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    frame = X_test.copy()
    frame["actual"] = np.where(np.asarray(y_test) == 1, "Churn", "Stay")
    frame["predicted"] = np.where(pred == 1, "Churn", "Stay")
    frame["churn_probability"] = np.round(np.asarray(proba), 3)
    wrong = frame[pred != np.asarray(y_test)].copy()
    wrong["error_type"] = np.where(wrong["actual"] == "Churn", "False negative", "False positive")
    wrong["cause_group"] = wrong.apply(_cause, axis=1)
    wrong = wrong.sort_values(["cause_group", "churn_probability"]).reset_index(drop=True)
    summary = (wrong.groupby(["error_type", "cause_group"]).size()
               .rename("count").reset_index().sort_values("count", ascending=False))
    return wrong, summary


def group_metrics(X_test, y_test, proba, columns=("gender", "SeniorCitizen", "Partner", "Dependents")):
    """Responsible-AI check: the same metrics per demographic group (SOP-9.3)."""
    y = np.asarray(y_test)
    pred = (np.asarray(proba) >= DECISION_THRESHOLD).astype(int)
    rows = []
    for col in columns:
        for value in sorted(X_test[col].dropna().unique()):
            mask = (X_test[col] == value).to_numpy()
            rows.append({
                "group": col, "value": value, "n": int(mask.sum()),
                "actual_churn_rate": float(y[mask].mean()),
                "predicted_churn_rate": float(pred[mask].mean()),
                "precision": float(precision_score(y[mask], pred[mask], zero_division=0)),
                "recall": float(recall_score(y[mask], pred[mask], zero_division=0)),
                "f1": float(f1_score(y[mask], pred[mask], zero_division=0)),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- figures
def plot_confusion_matrices(results, y_test, path=None):
    """One confusion matrix per model (test set)."""
    path = path or FIGURES_DIR / "confusion_matrices.png"
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 4))
    for ax, (name, proba) in zip(np.atleast_1d(axes), results.items()):
        cm = np.array(compute_metrics(y_test, proba)["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name)
        ax.set_xticks([0, 1], ["Stay", "Churn"])
        ax.set_yticks([0, 1], ["Stay", "Churn"])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.suptitle("Confusion matrices on the test set (customers)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_roc(results, y_test, path=None):
    path = path or FIGURES_DIR / "roc_curves.png"
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, proba in results.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, proba):.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves on the test set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_metric_bars(table, path=None):
    """Grouped bars of churn-class precision / recall / F1 per model."""
    path = path or FIGURES_DIR / "model_comparison.png"
    metrics = ["precision", "recall", "f1"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    width = 0.8 / len(metrics)
    x = np.arange(len(table))
    for k, m in enumerate(metrics):
        ax.bar(x + k * width, table[m], width, label=m.capitalize())
    ax.axhline(0.65, color="red", linestyle="--", linewidth=1, label="Proposal target 0.65")
    ax.set_xticks(x + width, table["model"], rotation=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score (churn class, test set)")
    ax.set_title("Model comparison against the baseline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_feature_importance(importance, model_name, path=None, top=15):
    path = path or FIGURES_DIR / "feature_importance.png"
    top_rows = importance.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top_rows["feature"], top_rows["importance"])
    ax.set_xlabel("Importance (relative, unitless)")
    ax.set_title(f"Top {top} features: {model_name}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
