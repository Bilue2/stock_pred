
"""
Purged time-series hyperparameter tuning for Logistic Regression
and XGBoost, with a moving-block bootstrap ensemble comparison.

Design:
    1. Load existing train.csv only.
    2. Reserve the final 15% of unique dates for validation.
    3. Apply a configurable purge gap at the validation boundary.
    4. Tune using five-fold expanding-window purged CV.
    5. Keep all ticker observations from each date together.
    6. Fit moving-block bootstrap ensembles using development data only.
    7. Evaluate both original models and bootstrap ensembles on
       the original, untouched validation data.

Random seed: 491
"""

from pathlib import Path
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

import scipy
print(scipy.__version__)
from scipy.stats import loguniform, randint

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    log_loss,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    TimeSeriesSplit,
    learning_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from xgboost import XGBClassifier


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "data/processed/train.csv"

TUNING_DIR = ROOT / "reports/tuning"
FIGURES_DIR = ROOT / "reports/figures"

DATE_COL = "date"
TARGET_COL = "target"

VALIDATION_FRACTION = 0.15

N_SPLITS = 5
PURGE_GAP_DATES = 1

RANDOM_STATE = 491

XGB_N_ITER = 60

# Moving-block bootstrap configuration.
BOOTSTRAP_BLOCK_LENGTH = 5
BOOTSTRAP_REPLICATES = 30


warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="sklearn",
)


# ============================================================
# 2. FEATURES
# ============================================================

FEATURES = [
    "log_return_lag1",
    "log_return_lag2",
    "SP500_return",
    "VIX",
    "return_mean_3",
    "return_vol_3",
    "sentiment_momentum",
    "sentiment_vol_3",
    "sentiment_extreme",
    "sent_x_vix",
    "sent_x_return",
    "no_news_flag",
]


# ============================================================
# 3. LOAD TRAINING DATA ONLY
# ============================================================

def load_training_data():

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training file not found: {TRAIN_FILE}"
        )

    data = pd.read_csv(TRAIN_FILE)

    required = [
        DATE_COL,
        TARGET_COL,
        *FEATURES,
    ]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data[DATE_COL] = pd.to_datetime(
        data[DATE_COL],
        errors="coerce",
    )

    data[TARGET_COL] = pd.to_numeric(
        data[TARGET_COL],
        errors="coerce",
    )

    for col in FEATURES:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce",
        )

    data.dropna(
        subset=required,
        inplace=True,
    )

    if not np.all(
        np.isclose(
            data[TARGET_COL],
            data[TARGET_COL].round(),
        )
    ):
        raise ValueError(
            "Target contains non-integer values."
        )

    data[TARGET_COL] = data[TARGET_COL].astype(int)

    if not data[TARGET_COL].isin([0, 1]).all():
        raise ValueError(
            "Target must contain only 0 and 1."
        )

    if "ticker" in data.columns:
        data.sort_values(
            [DATE_COL, "ticker"],
            inplace=True,
        )
    else:
        data.sort_values(
            DATE_COL,
            inplace=True,
        )

    data.reset_index(drop=True, inplace=True)

    if data.empty:
        raise ValueError(
            "No valid observations remain."
        )

    print("\nLoaded training data:")
    print(f"File: {TRAIN_FILE}")
    print(f"Rows: {len(data):,}")
    print(f"Dates: {data[DATE_COL].nunique():,}")
    print(
        f"Date range: {data[DATE_COL].min().date()} "
        f"to {data[DATE_COL].max().date()}"
    )

    print("\nTarget distribution:")
    print(
        data[TARGET_COL]
        .value_counts(normalize=True)
        .sort_index()
    )

    return data


# ============================================================
# 4. CHRONOLOGICAL DEVELOPMENT / VALIDATION SPLIT
# ============================================================

def chronological_split(data):

    unique_dates = np.sort(
        data[DATE_COL].unique()
    )

    validation_start = int(
        len(unique_dates) * (1 - VALIDATION_FRACTION)
    )

    validation_start = min(
        max(validation_start, 1),
        len(unique_dates) - 1,
    )

    development_dates = unique_dates[:validation_start]
    validation_dates = unique_dates[validation_start:]

    # Purge the final development dates immediately before
    # validation. This prevents overlapping forward labels
    # from crossing the partition boundary.
    if PURGE_GAP_DATES > 0:

        if len(development_dates) <= PURGE_GAP_DATES:
            raise ValueError(
                "Not enough development dates for the purge gap."
            )

        purged_dates = development_dates[-PURGE_GAP_DATES:]

        development_dates = development_dates[
            :-PURGE_GAP_DATES
        ]

    else:
        purged_dates = np.array([])

    development = data[
        data[DATE_COL].isin(development_dates)
    ].copy()

    validation = data[
        data[DATE_COL].isin(validation_dates)
    ].copy()

    if development.empty or validation.empty:
        raise ValueError(
            "Development or validation partition is empty."
        )

    assert (
        development[DATE_COL].max()
        < validation[DATE_COL].min()
    )

    assert not set(
        development[DATE_COL]
    ).intersection(
        set(validation[DATE_COL])
    )

    print("\nChronological partition:")
    print(
        f"Development: {development[DATE_COL].min().date()} "
        f"to {development[DATE_COL].max().date()} "
        f"({len(development):,} rows, "
        f"{development[DATE_COL].nunique():,} dates)"
    )

    print(
        f"Validation:  {validation[DATE_COL].min().date()} "
        f"to {validation[DATE_COL].max().date()} "
        f"({len(validation):,} rows, "
        f"{validation[DATE_COL].nunique():,} dates)"
    )

    print(
        f"Purged boundary dates: {len(purged_dates)}"
    )

    return development, validation


# ============================================================
# 5. PURGED EXPANDING-WINDOW CROSS-VALIDATION
# ============================================================

def create_purged_cv(data):

    unique_dates = np.sort(
        data[DATE_COL].unique()
    )

    if len(unique_dates) <= N_SPLITS + PURGE_GAP_DATES + 1:
        raise ValueError(
            "Insufficient unique dates for purged CV."
        )

    # TimeSeriesSplit applies the gap in units of dates,
    # not individual ticker-day rows.
    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS,
        gap=PURGE_GAP_DATES,
    )

    date_codes = pd.factorize(
        data[DATE_COL],
        sort=True,
    )[0]

    cv_splits = []

    print("\nPurged expanding-window CV:")

    for fold, (train_date_idx, val_date_idx) in enumerate(
        splitter.split(unique_dates),
        start=1,
    ):

        train_idx = np.flatnonzero(
            np.isin(date_codes, train_date_idx)
        )

        val_idx = np.flatnonzero(
            np.isin(date_codes, val_date_idx)
        )

        train_dates = unique_dates[train_date_idx]
        val_dates = unique_dates[val_date_idx]

        if train_dates.max() >= val_dates.min():
            raise AssertionError(
                f"Fold {fold} is not chronological."
            )

        gap_dates = unique_dates[
            train_date_idx[-1] + 1:
            val_date_idx[0]
        ]

        if len(gap_dates) < PURGE_GAP_DATES:
            raise AssertionError(
                f"Fold {fold} does not have the required purge gap."
            )

        y_train = data.iloc[train_idx][TARGET_COL]
        y_val = data.iloc[val_idx][TARGET_COL]

        if y_train.nunique() < 2 or y_val.nunique() < 2:
            raise ValueError(
                f"Fold {fold} does not contain both classes."
            )

        cv_splits.append(
            (train_idx, val_idx)
        )

        print(
            f"  Fold {fold}: "
            f"train {np.datetime_as_string(train_dates.min(), unit='D')} to "
            f"{np.datetime_as_string(train_dates.max(), unit='D')} | "
            f"purged dates: {len(gap_dates)} | "
            f"validation {np.datetime_as_string(val_dates.min(), unit='D')} to "
            f"{np.datetime_as_string(val_dates.max(), unit='D')}"
        )

    return cv_splits


# ============================================================
# 6. METRICS
# ============================================================

def evaluate_probabilities(y, probabilities):

    probabilities = np.asarray(probabilities)

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    return {
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "f1": float(
            f1_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "log_loss": float(
            log_loss(
                y,
                probabilities,
                labels=[0, 1],
            )
        ),
    }


def evaluate_model(model, X, y):

    probabilities = model.predict_proba(X)[:, 1]

    return evaluate_probabilities(
        y,
        probabilities,
    )


def print_metrics(title, metrics):

    print(f"\n{title}")

    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")


# ============================================================
# 7. MOVING-BLOCK BOOTSTRAP
# ============================================================

def moving_block_bootstrap_indices(
    data,
    block_length=BOOTSTRAP_BLOCK_LENGTH,
    random_state=RANDOM_STATE,
):
    """
    Sample consecutive blocks of trading dates with replacement.

    Every ticker observation from a sampled date is retained.
    Sampling is performed using development data only.

    Returns row indices. Repeated indices are intentional:
    they represent dates sampled more than once.
    """

    rng = np.random.default_rng(random_state)

    unique_dates = np.sort(
        data[DATE_COL].unique()
    )

    n_dates = len(unique_dates)

    if block_length < 1:
        raise ValueError(
            "Block length must be at least 1."
        )

    if block_length > n_dates:
        raise ValueError(
            "Block length exceeds available dates."
        )

    date_to_rows = {
        date: np.flatnonzero(
            data[DATE_COL].to_numpy() == date
        )
        for date in unique_dates
    }

    sampled_dates = []

    while len(sampled_dates) < n_dates:

        start = rng.integers(
            0,
            n_dates - block_length + 1,
        )

        block = unique_dates[
            start:start + block_length
        ]

        sampled_dates.extend(block.tolist())

    sampled_dates = sampled_dates[:n_dates]

    row_indices = []

    for date in sampled_dates:
        row_indices.extend(
            date_to_rows[date].tolist()
        )

    return np.asarray(
        row_indices,
        dtype=int,
    )


def bootstrap_ensemble(
    estimator,
    development,
    validation,
    n_replicates=BOOTSTRAP_REPLICATES,
    block_length=BOOTSTRAP_BLOCK_LENGTH,
    random_state=RANDOM_STATE,
):
    """
    Fit an ensemble of models using moving-block bootstrap samples.

    Each bootstrap sample uses development data only.
    Validation observations are never resampled or used in fitting.

    The ensemble prediction is the mean predicted probability
    across bootstrap models.
    """

    X_dev = development[FEATURES]
    y_dev = development[TARGET_COL]

    X_val = validation[FEATURES]
    y_val = validation[TARGET_COL]

    predictions = []

    successful = 0
    attempts = 0
    max_attempts = n_replicates * 3

    print(
        f"\nMoving-block bootstrap: "
        f"{n_replicates} replicates, "
        f"{block_length}-date blocks"
    )

    while successful < n_replicates:

        attempts += 1

        if attempts > max_attempts:
            raise RuntimeError(
                "Could not generate enough bootstrap samples "
                "containing both target classes."
            )

        sample_indices = moving_block_bootstrap_indices(
            development,
            block_length=block_length,
            random_state=random_state + attempts,
        )

        X_sample = X_dev.iloc[sample_indices]
        y_sample = y_dev.iloc[sample_indices]

        if y_sample.nunique() < 2:
            continue

        model = clone(estimator)

        model.fit(
            X_sample,
            y_sample,
        )

        probabilities = model.predict_proba(
            X_val
        )[:, 1]

        predictions.append(probabilities)

        successful += 1

        if successful % 10 == 0:
            print(
                f"  Completed {successful}/{n_replicates}"
            )

    # Average probabilities, rather than averaging class labels.
    ensemble_probabilities = np.mean(
        np.vstack(predictions),
        axis=0,
    )

    metrics = evaluate_probabilities(
        y_val,
        ensemble_probabilities,
    )

    return metrics, ensemble_probabilities


# ============================================================
# 8. LOGISTIC REGRESSION
# ============================================================

def tune_logistic(development, validation, cv_splits):

    print("\n" + "=" * 75)
    print("LOGISTIC REGRESSION")
    print("=" * 75)

    X_dev = development[FEATURES]
    y_dev = development[TARGET_COL]

    X_val = validation[FEATURES]
    y_val = validation[TARGET_COL]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                solver="liblinear",
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    param_grid = {
        "clf__C": [
            0.001, 0.01, 0.03, 0.1, 0.3,
            1, 3, 10, 30, 100, 1000, 10000
        ],
        "clf__penalty": ["l1", "l2"],
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv_splits,
        scoring={
            "roc_auc": "roc_auc",
            "neg_log_loss": "neg_log_loss",
            "accuracy": "accuracy",
            "f1": "f1",
        },
        refit="roc_auc",
        n_jobs=1,
        return_train_score=True,
        error_score="raise",
    )

    search.fit(X_dev, y_dev)

    cv_results = pd.DataFrame(
        search.cv_results_
    )

    TUNING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cv_results.to_csv(
        TUNING_DIR / "logistic_cv_results.csv",
        index=False,
    )

    best_model = search.best_estimator_

    # Original selected model.
    original_metrics = evaluate_model(
        best_model,
        X_val,
        y_val,
    )

    # Moving-block bootstrap ensemble.
    bootstrap_metrics, _ = bootstrap_ensemble(
        best_model,
        development,
        validation,
    )

    best = {
        "C": float(search.best_params_["clf__C"]),
        "penalty": search.best_params_["clf__penalty"],
        "solver": "liblinear",

        "cv_mean_roc_auc": float(search.best_score_),
        "cv_std_roc_auc": float(
            search.cv_results_["std_test_roc_auc"][
                search.best_index_
            ]
        ),

        "cv_n_splits": N_SPLITS,
        "purge_gap_dates": PURGE_GAP_DATES,
        "random_state": RANDOM_STATE,

        "validation_original_model": original_metrics,
        "validation_bootstrap_ensemble": bootstrap_metrics,

        "bootstrap_block_length": BOOTSTRAP_BLOCK_LENGTH,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,

        "selection_metric": "roc_auc",
    }

    (TUNING_DIR / "logistic_best_params.json").write_text(
        json.dumps(best, indent=2)
    )

    print("\nBest parameters:")
    print(search.best_params_)

    print(
        f"Mean purged CV ROC-AUC: {search.best_score_:.4f}"
    )

    print_metrics(
        "Original model validation performance",
        original_metrics,
    )

    print_metrics(
        "Bootstrap ensemble validation performance",
        bootstrap_metrics,
    )

    _plot_logistic_validation_curve(cv_results)

    _plot_learning_curve(
        best_model,
        X_dev,
        y_dev,
        cv_splits,
        "Logistic Regression",
        "logistic_learning_curve.png",
    )

    return best


# ============================================================
# 9. XGBOOST
# ============================================================

def tune_xgboost(development, validation, cv_splits):

    print("\n" + "=" * 75)
    print("XGBOOST")
    print("=" * 75)

    X_dev = development[FEATURES]
    y_dev = development[TARGET_COL]

    X_val = validation[FEATURES]
    y_val = validation[TARGET_COL]

    base_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    param_distributions = {
        "max_depth": randint(2, 7),
        "learning_rate": loguniform(0.01, 0.3),
        "n_estimators": randint(100, 1300),
        "min_child_weight": randint(1, 11),
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "reg_lambda": loguniform(0.5, 5.0),
    }

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=XGB_N_ITER,
        cv=cv_splits,
        scoring={
            "roc_auc": "roc_auc",
            "neg_log_loss": "neg_log_loss",
            "accuracy": "accuracy",
            "f1": "f1",
        },
        refit="roc_auc",
        n_jobs=1,
        random_state=RANDOM_STATE,
        return_train_score=True,
        error_score="raise",
    )

    search.fit(X_dev, y_dev)

    cv_results = pd.DataFrame(
        search.cv_results_
    )

    TUNING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cv_results.to_csv(
        TUNING_DIR / "xgboost_cv_results.csv",
        index=False,
    )

    best_model = search.best_estimator_

    original_metrics = evaluate_model(
        best_model,
        X_val,
        y_val,
    )

    bootstrap_metrics, _ = bootstrap_ensemble(
        best_model,
        development,
        validation,
    )

    best = {
        **search.best_params_,

        "cv_mean_roc_auc": float(search.best_score_),
        "cv_std_roc_auc": float(
            search.cv_results_["std_test_roc_auc"][
                search.best_index_
            ]
        ),

        "cv_n_splits": N_SPLITS,
        "purge_gap_dates": PURGE_GAP_DATES,
        "random_state": RANDOM_STATE,

        "validation_original_model": original_metrics,
        "validation_bootstrap_ensemble": bootstrap_metrics,

        "bootstrap_block_length": BOOTSTRAP_BLOCK_LENGTH,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,

        "n_iter": XGB_N_ITER,
        "selection_metric": "roc_auc",
    }

    (TUNING_DIR / "xgboost_best_params.json").write_text(
        json.dumps(best, indent=2, default=str)
    )

    print("\nBest parameters:")
    print(search.best_params_)

    print(
        f"Mean purged CV ROC-AUC: {search.best_score_:.4f}"
    )

    print_metrics(
        "Original model validation performance",
        original_metrics,
    )

    print_metrics(
        "Bootstrap ensemble validation performance",
        bootstrap_metrics,
    )

    _plot_xgboost_param_curves(cv_results)

    _plot_learning_curve(
        best_model,
        X_dev,
        y_dev,
        cv_splits,
        "XGBoost",
        "xgboost_learning_curve.png",
    )

    return best


# ============================================================
# 10. PLOTS
# ============================================================

def _plot_logistic_validation_curve(results):

    fig, ax = plt.subplots(figsize=(8, 5))

    for penalty, group in results.groupby(
        "param_clf__penalty"
    ):

        group = group.sort_values(
            "param_clf__C"
        )

        ax.errorbar(
            group["param_clf__C"].astype(float),
            group["mean_test_roc_auc"],
            yerr=group["std_test_roc_auc"],
            marker="o",
            capsize=3,
            label=penalty,
        )

    ax.set_xscale("log")
    ax.set_xlabel("C")
    ax.set_ylabel("Mean purged CV ROC-AUC")
    ax.set_title("Logistic Regression Validation Curve")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        FIGURES_DIR / "logistic_validation_curve.png",
        dpi=150,
    )

    plt.close(fig)


def _plot_xgboost_param_curves(results):

    params = [
        "param_max_depth",
        "param_learning_rate",
        "param_n_estimators",
        "param_subsample",
    ]

    labels = [
        "max_depth",
        "learning_rate",
        "n_estimators",
        "subsample",
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(11, 8)
    )

    for ax, param, label in zip(
        axes.ravel(), params, labels
    ):

        x = results[param].astype(float)
        y = results["mean_test_roc_auc"]

        ax.scatter(x, y, alpha=0.6)

        bins = pd.qcut(
            x.rank(method="first"),
            q=min(8, len(x)),
            duplicates="drop",
        )

        trend = y.groupby(
            bins, observed=False
        ).mean()

        centers = x.groupby(
            bins, observed=False
        ).mean()

        ax.plot(
            centers,
            trend,
            marker="o",
            linewidth=2,
        )

        if label == "learning_rate":
            ax.set_xscale("log")

        ax.set_xlabel(label)
        ax.set_ylabel("Purged CV ROC-AUC")
        ax.grid(alpha=0.3)

    fig.suptitle(
        "XGBoost Hyperparameters vs. Purged CV ROC-AUC"
    )

    fig.tight_layout()

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        FIGURES_DIR / "xgboost_param_vs_auc.png",
        dpi=150,
    )

    plt.close(fig)


def _plot_learning_curve(
    estimator,
    X,
    y,
    cv_splits,
    model_name,
    filename,
):

    train_sizes, train_scores, val_scores = learning_curve(
        estimator,
        X,
        y,
        cv=cv_splits,
        scoring="roc_auc",
        train_sizes=np.linspace(0.2, 1.0, 6),
        shuffle=False,
        n_jobs=1,
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        train_sizes,
        train_scores.mean(axis=1),
        "o-",
        label="Training ROC-AUC",
    )

    ax.plot(
        train_sizes,
        val_scores.mean(axis=1),
        "o-",
        label="Validation ROC-AUC",
    )

    ax.fill_between(
        train_sizes,
        train_scores.mean(axis=1) - train_scores.std(axis=1),
        train_scores.mean(axis=1) + train_scores.std(axis=1),
        alpha=0.15,
    )

    ax.fill_between(
        train_sizes,
        val_scores.mean(axis=1) - val_scores.std(axis=1),
        val_scores.mean(axis=1) + val_scores.std(axis=1),
        alpha=0.15,
    )

    ax.set_xlabel("Training observations")
    ax.set_ylabel("ROC-AUC")
    ax.set_title(f"{model_name} Learning Curve")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=150,
    )

    plt.close(fig)


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("\n" + "=" * 85)
    print("PURGED TIME-SERIES HYPERPARAMETER TUNING")
    print("=" * 85)

    print("\nConfiguration:")
    print(f"  Random seed: {RANDOM_STATE}")
    print(f"  CV folds: {N_SPLITS}")
    print(f"  Purge gap: {PURGE_GAP_DATES} date(s)")
    print(f"  Validation fraction: {VALIDATION_FRACTION}")
    print(f"  Bootstrap block length: {BOOTSTRAP_BLOCK_LENGTH}")
    print(f"  Bootstrap replicates: {BOOTSTRAP_REPLICATES}")

    print("\nLeakage prevention:")
    print("  - Loads train.csv only.")
    print("  - Never loads test.csv.")
    print("  - Keeps all tickers from each date together.")
    print("  - Uses expanding-window cross-validation.")
    print("  - Purges dates at every training/validation boundary.")
    print("  - Uses development data only for bootstrap fitting.")
    print("  - Evaluates bootstrap ensembles on original validation data.")

    data = load_training_data()

    development, validation = chronological_split(
        data
    )

    cv_splits = create_purged_cv(
        development
    )

    logistic_results = tune_logistic(
        development,
        validation,
        cv_splits,
    )

    xgb_results = tune_xgboost(
        development,
        validation,
        cv_splits,
    )

    print("\n" + "=" * 85)
    print("FINAL VALIDATION COMPARISON")
    print("=" * 85)

    for model_name, results in [
        ("Logistic Regression", logistic_results),
        ("XGBoost", xgb_results),
    ]:

        print(f"\n{model_name}")

        print(
            "  CV ROC-AUC: "
            f"{results['cv_mean_roc_auc']:.4f}"
        )

        for model_type in [
            "validation_original_model",
            "validation_bootstrap_ensemble",
        ]:

            metrics = results[model_type]

            print(f"\n  {model_type}:")

            print(
                f"    Accuracy: {metrics['accuracy']:.4f}"
            )

            print(
                f"    F1:       {metrics['f1']:.4f}"
            )

            print(
                f"    ROC-AUC:  {metrics['roc_auc']:.4f}"
            )

            print(
                f"    Log loss: {metrics['log_loss']:.4f}"
            )

    print("\nSaved results:")
    print(f"  {TUNING_DIR}")
    print(f"  {FIGURES_DIR}")

    print("\nThe held-out test set was never loaded or evaluated.")


if __name__ == "__main__":
    main()
