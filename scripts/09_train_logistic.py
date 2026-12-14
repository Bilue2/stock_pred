"""Fit the final logistic-regression model and save its metrics.

Hyperparameters (C,  penalty ) are not hand-picked: they are read from
`reports/tuning/logistic_best_params.json`, produced by
`scripts/tune_models.py`, which selects them via TimeSeriesSplit
cross-validation on the training period only (see that script and
`reports/figures/logistic_validation_curve.png` for the search results).
The test set here is touched exactly once, for final evaluation.
"""
from pathlib import Path
import json, joblib, warnings
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, balanced_accuracy_score, log_loss, roc_auc_score,
                              roc_curve, precision_recall_curve, average_precision_score)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/train.csv"; TEST = ROOT / "data/processed/test.csv"
MODEL = ROOT / "models/logistic_model.joblib"; REPORT = ROOT / "reports/full_model_metrics.json"
TUNED_PARAMS = ROOT / "reports/tuning/logistic_best_params.json"
FIGURES_DIR = ROOT / "reports/figures"

# Fallback used only if scripts/tune_models.py has not been run yet.
DEFAULT_PARAMS = {"C": 0.1, "l1_ratio": 0.0}


def load_selected_params():
    if TUNED_PARAMS.exists():
        params = json.loads(TUNED_PARAMS.read_text())
        penalty = params.get("l1_ratio", params.get("penalty"))
        l1_ratio = {"l1": 1.0, "l2": 0.0}.get(penalty, penalty)
        return {"C": params["C"], "l1_ratio": float(l1_ratio)}, params.get("rationale", "")
    return DEFAULT_PARAMS, "reports/tuning/logistic_best_params.json not found; using untuned defaults."


def plot_roc_pr(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc_score(y_true, y_prob):.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve (test set)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(recall, precision, label=f"AP = {average_precision_score(y_true, y_prob):.3f}")
    axes[1].axhline(y_true.mean(), color="k", linestyle="--", alpha=0.5, label="Positive rate baseline")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curve (test set)"); axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    plt.show()
#    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
#    fig.savefig(FIGURES_DIR / "logistic_roc_pr_curve.png", dpi=150)
#    plt.close(fig)


def main():
    
    df, testF = pd.read_csv(TRAIN), pd.read_csv(TEST)
    split_idx = int(len(df) * 0.95)
    split_date = df.iloc[split_idx]["date"]

    print(split_date)

    train = df[df.date < split_date].copy()
    test = df[df.date >= split_date].copy()
    print(len(test), len(train))

    scaler = StandardScaler()

    features = [c for c in train if c not in ("date", "ticker", "target")]
    train[features] = scaler.fit_transform(train[features])
    test[features] = scaler.transform(test[features])

    selected_params, rationale = load_selected_params()
    model = LogisticRegression(solver="liblinear", max_iter=2000, **selected_params).fit(train[features], train.target)
    prediction = model.predict(test[features])
    probability = model.predict_proba(test[features])[:, 1]
    metrics = {"accuracy": accuracy_score(test.target, prediction), "features": features,
               "balanced_accuracy": balanced_accuracy_score(test.target, prediction),
               "roc_auc": roc_auc_score(test.target, probability),
               "hyperparameters": selected_params, "hyperparameter_selection": rationale,
               "classification_report": classification_report(test.target, prediction, output_dict=True),
               "log_loss": log_loss(test.target, probability)}
    #MODEL.parent.mkdir(exist_ok=True); REPORT.parent.mkdir(exist_ok=True)
    #joblib.dump(model, MODEL); REPORT.write_text(json.dumps(metrics, indent=2))
    plot_roc_pr(test.target, probability)
    print( f"\nAccuracy: {metrics['accuracy']:.4f}; wrote model and report")
    print(f"Params: {selected_params}; Accuracy: {metrics['accuracy']:.4f}; balanced accuracy: "
            f"{metrics['balanced_accuracy']:.4f}; ROC AUC: {metrics['roc_auc']:.4f}; "
            f"Log loss: {metrics['log_loss']:.4f}")


if __name__ == "__main__": main()

