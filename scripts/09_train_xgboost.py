"""Fit an XGBoost classifier on the existing chronological train/test split.

Hyperparameters (max_depth, learning_rate, n_estimators, min_child_weight,
subsample, colsample_bytree, reg_lambda) are not hand-picked: they are read
from `reports/tuning/xgboost_best_params.json`, produced by
`scripts/tune_models.py`, which selects them via RandomizedSearchCV with
TimeSeriesSplit cross-validation confined to the training period (see that
script and `reports/figures/xgboost_param_vs_auc.png` for the search
results). The held-out test set below is touched exactly once, for final
evaluation.

A train/validation log-loss curve is also produced from a chronological
slice carved out of the *training* period (last 15% of training dates) so
the number of boosting rounds can be sanity-checked for overfitting without
ever looking at the test set.
"""
from pathlib import Path
import json

import joblib
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, roc_auc_score,
                              roc_curve, precision_recall_curve, average_precision_score)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/train.csv"
TEST = ROOT / "data/processed/test.csv"
TUNED_PARAMS = ROOT / "reports/tuning/xgboost_best_params.json"
#FIGURES_DIR = ROOT / "reports/figures"

# Fallback used only if scripts/tune_models.py has not been run yet.
DEFAULT_PARAMS = dict(n_estimators=300, max_depth=3, learning_rate=0.03, min_child_weight=5,
                       subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0)
TUNED_KEYS = ["n_estimators", "max_depth", "learning_rate", "min_child_weight",
              "subsample", "colsample_bytree", "reg_lambda"]


def load_selected_params():
    if TUNED_PARAMS.exists():
        params = json.loads(TUNED_PARAMS.read_text())
        return {k: params[k] for k in TUNED_KEYS}, params.get("rationale", "")
    return DEFAULT_PARAMS, "reports/tuning/xgboost_best_params.json not found; using untuned defaults."


def plot_training_curve(params, train):
    """Train/validation log-loss vs. boosting round, using a slice of the
    training period as validation (never the test set)."""
    train = train.sort_values("date") if "date" in train else train
    n_val = max(int(0.15 * len(train)), 1)
    fit_part, val_part = train.iloc[:-n_val], train.iloc[-n_val:]
    features = [c for c in train if c not in ("date", "ticker", "target")]
    model = XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=491, n_jobs=1, **params)
    model.fit(fit_part[features], fit_part.target, eval_set=[(fit_part[features], fit_part.target),
                                                               (val_part[features], val_part.target)], verbose=False)
    results = model.evals_result()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(results["validation_0"]["logloss"], label="Training log-loss")
    ax.plot(results["validation_1"]["logloss"], label="Validation log-loss (last 15% of training dates)")
    ax.set_xlabel("Boosting round"); ax.set_ylabel("Log-loss")
    ax.set_title("XGBoost training vs. validation loss")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()
#    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
#    fig.savefig(FIGURES_DIR / "xgboost_training_curve.png", dpi=150)
#    plt.close(fig)


def plot_roc_pr(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc_score(y_true, y_prob):.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve (validation set)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(recall, precision, label=f"AP = {average_precision_score(y_true, y_prob):.3f}")
    axes[1].axhline(y_true.mean(), color="k", linestyle="--", alpha=0.5, label="Positive rate baseline")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curve (validation set)"); axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    plt.show()
#    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
#    fig.savefig(FIGURES_DIR / "xgboost_roc_pr_curve.png", dpi=150)
#    plt.close(fig)

def plot_xgb_tree(model, tree_nums=(0, 1, 2), max_depth=3):
    """Draw several readable boosted trees, truncating deeper branches."""
    booster = model.get_booster()
    trees = booster.get_dump(dump_format="json")
    total_trees = booster.num_boosted_rounds()
    fig, axes = plt.subplots(1, len(tree_nums), figsize=(8 * len(tree_nums), 9),
                             squeeze=False)

    def draw_tree(tree, ax):
        positions = {}
        terminal_count = 0

        def place(node, depth=0):
            nonlocal terminal_count
            children = node.get("children", []) if depth < max_depth else []
            if children:
                child_positions = [place(child, depth + 1) for child in children]
                x = (child_positions[0] + child_positions[-1]) / 2
            else:
                x = terminal_count
                terminal_count += 1
            positions[node["nodeid"]] = (x, -depth)
            return x

        def draw_edges(node, depth=0):
            if depth >= max_depth:
                return
            x, y = positions[node["nodeid"]]
            for child in node.get("children", []):
                child_x, child_y = positions[child["nodeid"]]
                ax.plot([x, child_x], [y - 0.12, child_y + 0.12],
                        color="#64748b", linewidth=1.5, zorder=1)
                branch = "yes" if child["nodeid"] == node["yes"] else "no"
                ax.text((x + child_x) / 2, (y + child_y) / 2, branch,
                        ha="center", va="center", fontsize=8, color="#334155",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
                        zorder=2)
                draw_edges(child, depth + 1)

        def draw_nodes(node, depth=0):
            x, y = positions[node["nodeid"]]
            children = node.get("children", [])
            if "leaf" in node:
                label = f"Leaf score\n{node['leaf']:+.3f}"
                color = "#dcfce7"
            elif depth >= max_depth and children:
                label = "More splits\nomitted"
                color = "#e2e8f0"
            else:
                label = f"{node['split']} ≤ {node['split_condition']:.4g}"
                color = "#dbeafe"
            ax.text(x, y, label, ha="center", va="center", fontsize=9,
                    bbox={"boxstyle": "round,pad=0.45", "facecolor": color,
                          "edgecolor": "#475569", "linewidth": 1.2},
                    zorder=3)
            if depth < max_depth:
                for child in children:
                    draw_nodes(child, depth + 1)

        place(tree)
        draw_edges(tree)
        draw_nodes(tree)
        ax.set_xlim(-0.7, terminal_count - 0.3)
        ax.set_ylim(-max_depth - 0.6, 0.6)
        ax.axis("off")

    for tree_num, ax in zip(tree_nums, axes.flat):
        draw_tree(json.loads(trees[tree_num]), ax)
        ax.set_title(f"Tree {tree_num + 1} of {total_trees}",
                     fontsize=14, fontweight="bold", pad=14)

    fig.suptitle(f"XGBoost trees (shown to depth {max_depth})",
                 fontsize=20, fontweight="bold", y=0.97)
    fig.text(0.5, 0.02,
             "One tree is one part of the ensemble; deeper splits are omitted. "
             "Leaf scores are contributions, not final probabilities.",
             ha="center", fontsize=10, color="#475569")
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    plt.show()

def main():
    df, testF = pd.read_csv(TRAIN), pd.read_csv(TEST)
    split_idx = int(len(df) * 0.95)
    split_date = df.iloc[split_idx]["date"]
    
    print(split_date)
    
    train = df[df.date < split_date].copy()
    test = df[df.date >= split_date].copy()
    features = [column for column in train if column not in ("date", "ticker", "target")]
    selected_params, rationale = load_selected_params()

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=491,
        n_jobs=1,
        **selected_params,
    )
    model.fit(train[features], train.target)
    #plot_shap_summary(model, train[features].sample(min(1000, len(train)), random_state=491))
    tree_count = min(3, model.get_booster().num_boosted_rounds())
    plot_xgb_tree(model, tree_nums=tuple(range(tree_count)), max_depth=3)
    prediction = model.predict(test[features])
    probability = model.predict_proba(test[features])[:, 1]

    metrics = {
        "model": "XGBoost classifier",
        "split": f"chronological; training before {split_date}, test on or after {split_date}",
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "hyperparameters": selected_params,
        "hyperparameter_selection": rationale,
        "accuracy": accuracy_score(test.target, prediction),
        "balanced_accuracy": balanced_accuracy_score(test.target, prediction),
        "roc_auc": roc_auc_score(test.target, probability),
        "features": features,
        "feature_importance_gain": {
            feature: float(importance)
            for feature, importance in sorted(
                zip(features, model.feature_importances_), key=lambda item: item[1], reverse=True
            )
        },
        "classification_report": classification_report(test.target, prediction, output_dict=True, zero_division=0),
    }
   
    plot_roc_pr(test.target, probability)
    plot_training_curve(selected_params, train)
    print(
        f"Params: {selected_params}; Accuracy: {metrics['accuracy']:.4f}; balanced accuracy: "
        f"{metrics['balanced_accuracy']:.4f}; ROC AUC: {metrics['roc_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
