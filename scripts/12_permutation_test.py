"""
Permutation analysis for one-day stock-return prediction.

Purpose:
    Test whether the predictive performance of Logistic Regression
    and XGBoost is stronger than expected under randomly permuted
    training labels.

Data:
    data/processed/train.csv
    data/processed/test.csv

Evaluation:
    1. Chronological training/validation split.
    2. Evaluate training and validation performance.
    3. Refit on training + validation.
    4. Evaluate the untouched test set.
    5. Run label-permutation tests on the training + validation data.

Models:
    Logistic Regression: pretuned hyperparameters
    XGBoost: pretuned hyperparameters

"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data/processed/train.csv"
TEST_PATH = ROOT / "data/processed/test.csv"

LOGISTIC_PARAMS_FILE = ROOT / "reports/tuning/logistic_best_params.json"
XGB_PARAMS_FILE = ROOT / "reports/tuning/xgboost_best_params.json"

TARGET = "target"
DATE_COL = "date"

SEED = 491
VALIDATION_FRACTION = 0.15

N_PERMUTATIONS = 10000


# ============================================================
# 2. FEATURE SETS
# ============================================================

FEATURE_SETS = {
    "Financial-Only": [
        "log_return_lag1",
        "log_return_lag2",
        "SP500_return",
        "VIX",
        "return_mean_3",
        "return_vol_3",
    ],

    "Sentiment-Only": [
        "sentiment_momentum",
        "sentiment_vol_3",
        "sentiment_extreme",
        "no_news_flag",
    ],

    "Combined": [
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
    ],
}


# ============================================================
# 3. LOAD PRETUNED HYPERPARAMETERS
# ============================================================

def load_logistic_params():
    """Load Logistic Regression parameters selected during tuning."""

    if LOGISTIC_PARAMS_FILE.exists():
        p = json.loads(LOGISTIC_PARAMS_FILE.read_text())

        return {
            "C": p["C"],
            "penalty": p["penalty"],
            "solver": "liblinear",
        }

    print(
        "WARNING: Logistic Regression tuning file not found. "
        "Using fallback parameters."
    )

    return {
        "C": 0.1,
        "penalty": "l2",
        "solver": "liblinear",
    }


def load_xgb_params():
    """Load XGBoost parameters selected during tuning."""

    keys = [
        "n_estimators",
        "max_depth",
        "learning_rate",
        "min_child_weight",
        "subsample",
        "colsample_bytree",
        "reg_lambda",
    ]

    if XGB_PARAMS_FILE.exists():
        p = json.loads(XGB_PARAMS_FILE.read_text())
        return {k: p[k] for k in keys}

    print(
        "WARNING: XGBoost tuning file not found. "
        "Using fallback parameters."
    )

    return {
        "n_estimators": 300,
        "max_depth": 3,
        "learning_rate": 0.03,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 2.0,
    }


LOGISTIC_PARAMS = load_logistic_params()
XGB_PARAMS = load_xgb_params()


# ============================================================
# 4. MODEL CONFIGURATION
# ============================================================

MODELS = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            **LOGISTIC_PARAMS,
            max_iter=2000,
            random_state=SEED,
        )),
    ]),

    "XGBoost": XGBClassifier(
        **XGB_PARAMS,
        random_state=SEED,
        eval_metric="logloss",
        n_jobs=-1,
    ),
}


def get_model(model_name):
    """Return a fresh model with the same pretuned configuration."""

    return clone(MODELS[model_name])


# ============================================================
# 5. DATA LOADING
# ============================================================

def load_data():
    """Load existing unstandardized one-day training and test data."""

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training file not found: {TRAIN_PATH}"
        )

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Test file not found: {TEST_PATH}"
        )

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    for name, data in [("Training", train), ("Test", test)]:

        required_columns = [DATE_COL, TARGET]

        missing = [
            col for col in required_columns
            if col not in data.columns
        ]

        if missing:
            raise ValueError(
                f"{name} data is missing required columns: {missing}"
            )

        data[DATE_COL] = pd.to_datetime(
            data[DATE_COL],
            errors="coerce",
        )

        data[TARGET] = pd.to_numeric(
            data[TARGET],
            errors="coerce",
        )

        data.dropna(
            subset=[DATE_COL, TARGET],
            inplace=True,
        )

        data[TARGET] = data[TARGET].astype(int)

        if not data[TARGET].isin([0, 1]).all():
            raise ValueError(
                f"{name} target must contain only 0 and 1."
            )

    return train, test


# ============================================================
# 6. CHRONOLOGICAL TRAIN / VALIDATION SPLIT
# ============================================================

def chronological_train_validation_split(data):
    """
    Split the existing training file into chronological partitions.

    The final 15% of unique dates become validation data.
    All ticker observations from the same date stay together.
    """

    dates = np.sort(data[DATE_COL].unique())

    if len(dates) < 2:
        raise ValueError(
            "Not enough unique dates to create a validation set."
        )

    validation_start = int(
        len(dates) * (1 - VALIDATION_FRACTION)
    )

    validation_start = min(
        max(validation_start, 1),
        len(dates) - 1,
    )

    validation_dates = dates[validation_start:]

    train = data[
        ~data[DATE_COL].isin(validation_dates)
    ].copy()

    validation = data[
        data[DATE_COL].isin(validation_dates)
    ].copy()

    return train, validation


# ============================================================
# 7. FEATURE PREPARATION
# ============================================================

def prepare_features(data, features):
    """Select features and remove rows with missing values."""

    missing = [
        col for col in features
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    X = data[features].apply(
        pd.to_numeric,
        errors="coerce",
    )

    y = data[TARGET]

    valid_rows = (
        X.notna().all(axis=1)
        & y.notna()
    )

    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].astype(int).copy()

    if X.empty:
        raise ValueError(
            "No valid observations remain after feature preparation."
        )

    return X, y


# ============================================================
# 8. PERFORMANCE METRICS
# ============================================================

def calculate_metrics(y_true, predictions, probabilities):
    """Calculate classification performance metrics."""

    metrics = {
        "accuracy": accuracy_score(
            y_true, predictions
        ),

        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),
    }

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = roc_auc_score(
            y_true,
            probabilities,
        )
    else:
        metrics["roc_auc"] = np.nan

    return metrics


def evaluate_model(model, X, y):
    """Generate predictions and calculate metrics."""

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[:, 1]

    return calculate_metrics(
        y,
        predictions,
        probabilities,
    )


def print_metrics(label, metrics):

    print(
        f"{label:<15}"
        f"Accuracy: {metrics['accuracy']:.4f} | "
        f"Precision: {metrics['precision']:.4f} | "
        f"Recall: {metrics['recall']:.4f} | "
        f"F1: {metrics['f1']:.4f} | "
        f"AUC: {metrics['roc_auc']:.4f}"
    )


# ============================================================
# 9. LABEL-PERMUTATION TEST
# ============================================================

def permutation_test(
    model_name,
    X_train_validation,
    y_train_validation,
    X_test,
    y_test,
    observed_metrics,
    rng,
):
    """
    Shuffle training labels and evaluate on the same untouched test set.

    The features and test labels remain fixed.
    Every permuted model uses the same pretuned hyperparameters.
    """

    null_accuracy = []
    null_auc = []

    for iteration in range(N_PERMUTATIONS):

        # Randomly permute the combined training/validation labels.
        permuted_y = rng.permutation(
            y_train_validation.to_numpy()
        )

        model = get_model(model_name)

        model.fit(
            X_train_validation,
            permuted_y,
        )

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        null_accuracy.append(
            accuracy_score(
                y_test,
                predictions,
            )
        )

        if len(np.unique(y_test)) == 2:
            null_auc.append(
                roc_auc_score(
                    y_test,
                    probabilities,
                )
            )

        if (iteration + 1) % 100 == 0:
            print(
                f"    Completed {iteration + 1}/"
                f"{N_PERMUTATIONS} permutations"
            )

    null_accuracy = np.asarray(null_accuracy)
    null_auc = np.asarray(null_auc)

    # Empirical one-sided permutation p-values.
    accuracy_p = (
        1 + np.sum(
            null_accuracy >= observed_metrics["accuracy"]
        )
    ) / (N_PERMUTATIONS + 1)

    if len(null_auc) > 0:

        auc_p = (
            1 + np.sum(
                null_auc >= observed_metrics["roc_auc"]
            )
        ) / (N_PERMUTATIONS + 1)

        auc_null_mean = np.mean(null_auc)
        auc_null_std = np.std(null_auc)

    else:
        auc_p = np.nan
        auc_null_mean = np.nan
        auc_null_std = np.nan

    return {
        "accuracy_p": accuracy_p,
        "accuracy_null_mean": np.mean(null_accuracy),
        "accuracy_null_std": np.std(null_accuracy),
        "auc_p": auc_p,
        "auc_null_mean": auc_null_mean,
        "auc_null_std": auc_null_std,
    }


# ============================================================
# 10. MAIN ANALYSIS
# ============================================================

def main():

    print_section("ONE-DAY LABEL-PERMUTATION ANALYSIS")

    print(f"Training file: {TRAIN_PATH}")
    print(f"Test file:     {TEST_PATH}")
    print(f"Random seed:   {SEED}")
    print(f"Permutations:  {N_PERMUTATIONS}")

    print("\nLoaded pretuned hyperparameters:")
    print(f"Logistic Regression: {LOGISTIC_PARAMS}")
    print(f"XGBoost: {XGB_PARAMS}")

    # --------------------------------------------------------
    # Load existing one-day data
    # --------------------------------------------------------

    train_data, test_data = load_data()

    # Split existing training data into training and validation.
    train_data, validation_data = (
        chronological_train_validation_split(train_data)
    )

    # --------------------------------------------------------
    # Display partition information
    # --------------------------------------------------------

    print_section("DATA PARTITIONS")

    print(
        f"Training:   {train_data[DATE_COL].min().date()} "
        f"to {train_data[DATE_COL].max().date()} "
        f"({len(train_data):,} rows)"
    )

    print(
        f"Validation: {validation_data[DATE_COL].min().date()} "
        f"to {validation_data[DATE_COL].max().date()} "
        f"({len(validation_data):,} rows)"
    )

    print(
        f"Test:       {test_data[DATE_COL].min().date()} "
        f"to {test_data[DATE_COL].max().date()} "
        f"({len(test_data):,} rows)"
    )

    # Confirm that the partitions do not overlap chronologically.
    assert (
        train_data[DATE_COL].max()
        < validation_data[DATE_COL].min()
    )

    assert (
        validation_data[DATE_COL].max()
        < test_data[DATE_COL].min()
    )

    # Independent reproducible random generator.
    rng = np.random.default_rng(SEED)

    all_results = []

    # --------------------------------------------------------
    # Evaluate each feature set and model
    # --------------------------------------------------------

    for feature_name, features in FEATURE_SETS.items():

        print_section(f"FEATURE SET: {feature_name}")

        for model_name in MODELS:

            print(f"\nModel: {model_name}")

            # Prepare data.
            X_train, y_train = prepare_features(
                train_data,
                features,
            )

            X_validation, y_validation = prepare_features(
                validation_data,
                features,
            )

            X_test, y_test = prepare_features(
                test_data,
                features,
            )

            # ------------------------------------------------
            # A. Training and validation evaluation
            # ------------------------------------------------

            validation_model = get_model(model_name)

            validation_model.fit(
                X_train,
                y_train,
            )

            train_metrics = evaluate_model(
                validation_model,
                X_train,
                y_train,
            )

            validation_metrics = evaluate_model(
                validation_model,
                X_validation,
                y_validation,
            )

            print_metrics(
                "Training",
                train_metrics,
            )

            print_metrics(
                "Validation",
                validation_metrics,
            )

            # ------------------------------------------------
            # B. Refit on training + validation
            # ------------------------------------------------

            X_train_validation = pd.concat(
                [X_train, X_validation],
                axis=0,
            )

            y_train_validation = pd.concat(
                [y_train, y_validation],
                axis=0,
            )

            final_model = get_model(model_name)

            final_model.fit(
                X_train_validation,
                y_train_validation,
            )

            # ------------------------------------------------
            # C. Final untouched test evaluation
            # ------------------------------------------------

            test_metrics = evaluate_model(
                final_model,
                X_test,
                y_test,
            )

            print_metrics(
                "Final Test",
                test_metrics,
            )

            # ------------------------------------------------
            # D. Permutation test
            # ------------------------------------------------

            print("\nRunning label-permutation test...")

            permutation_results = permutation_test(
                model_name=model_name,
                X_train_validation=X_train_validation,
                y_train_validation=y_train_validation,
                X_test=X_test,
                y_test=y_test,
                observed_metrics=test_metrics,
                rng=rng,
            )

            print("\nPermutation results:")

            print(
                f"  Observed test accuracy: "
                f"{test_metrics['accuracy']:.4f}"
            )

            print(
                f"  Null accuracy:          "
                f"{permutation_results['accuracy_null_mean']:.4f} "
                f"± {permutation_results['accuracy_null_std']:.4f}"
            )

            print(
                f"  Accuracy p-value:       "
                f"{permutation_results['accuracy_p']:.4f}"
            )

            print(
                f"  Observed test AUC:      "
                f"{test_metrics['roc_auc']:.4f}"
            )

            print(
                f"  Null AUC:               "
                f"{permutation_results['auc_null_mean']:.4f} "
                f"± {permutation_results['auc_null_std']:.4f}"
            )

            print(
                f"  AUC p-value:            "
                f"{permutation_results['auc_p']:.4f}"
            )

            # ------------------------------------------------
            # E. Store results in memory
            # ------------------------------------------------

            all_results.append({
                "feature_set": feature_name,
                "model": model_name,

                "train_accuracy": train_metrics["accuracy"],
                "validation_accuracy": validation_metrics["accuracy"],

                "test_accuracy": test_metrics["accuracy"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_auc": test_metrics["roc_auc"],

                **permutation_results,
            })

    # ========================================================
    # 11. FINAL SUMMARY
    # ========================================================

    print_section("PERMUTATION TEST SUMMARY")

    results_df = pd.DataFrame(all_results)

    summary_columns = [
        "feature_set",
        "model",
        "train_accuracy",
        "validation_accuracy",
        "test_accuracy",
        "test_auc",
        "accuracy_null_mean",
        "accuracy_p",
        "auc_null_mean",
        "auc_p",
    ]

    print(
        results_df[summary_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print_section("INTERPRETATION")

    print(
        "A small permutation p-value indicates that the observed "
        "test performance is unusually high relative to the "
        "performance obtained from models trained on randomly "
        "permuted training labels."
    )

    print(
        "\nA p-value below 0.05 is commonly used as a threshold "
        "for statistical significance."
    )

    print(
        "\nThe permutation test evaluates whether the model's "
        "predictive performance is distinguishable from the "
        "label-permutation null distribution."
    )

    print(
        "\nNo files were written. All results were printed "
        "directly to the terminal."
    )


# ============================================================
# 12. RUN
# ============================================================

def print_section(title):
    print("\n" + "=" * 90)
    print(f"  {title}")
    print("=" * 90)


if __name__ == "__main__":
    main()
