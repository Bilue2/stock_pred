"""
Experiments:
  1. Pooled 1-day models: META + NVDA + INTC
  2. Ticker-specific 1-day models: META, NVDA, INTC
  3. Pooled 3-day models
  4. Pooled 5-day models

Data handling:
  - 1-day: Load existing train.csv and test.csv.
           Create validation from the existing training data.
           
  - 3-day: Load model_features_3day_horizon.csv.
           Split chronologically 70/15/15.
  - 5-day: Load model_features_5day_horizon.csv.
           Split chronologically 70/15/15.

Evaluation:
  - Report training and validation metrics.
  - Refit on training + validation.
  - Evaluate once on the untouched test set.
  - Logistic Regression scaling is fitted on training data only
    for the 3-day and 5-day experiments.
  - XGBoost uses unscaled features.
  
"""

from pathlib import Path
import json
import sys
import warnings

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
)

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

# Existing 1-day datasets: already standardized.
TRAIN_1D = ROOT / "data/processed/train.csv"
TEST_1D = ROOT / "data/processed/test.csv"

# Raw multi-day datasets.
INPUT_3D = ROOT / "data/processed/model_features_3day_horizon.csv"
INPUT_5D = ROOT / "data/processed/model_features_5day_horizon.csv"

LOGISTIC_PARAMS_FILE = (
    ROOT / "reports/tuning/logistic_best_params.json"
)

XGB_PARAMS_FILE = (
    ROOT / "reports/tuning/xgboost_best_params.json"
)

SEED = 491

TRAIN_SHARE = 0.70
VALIDATION_SHARE = 0.15
TEST_SHARE = 0.15

# Validation is carved out of the existing 1-day training period.
ONE_DAY_VALIDATION_SHARE = 0.15

TICKERS = ["META", "NVDA", "INTC"]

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

# Target column names in the separate multi-day files.
MULTIDAY_TARGETS = {
    3: "target",
    5: "target",
}


# ---------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------

def load_logistic_params():

    defaults = {
        "C": 0.1,
        "penalty": "l2",
        "solver": "liblinear",
    }

    if LOGISTIC_PARAMS_FILE.exists():
        try:
            saved = json.loads(LOGISTIC_PARAMS_FILE.read_text())

            defaults.update({
                "C": saved.get("C", defaults["C"]),
                "penalty": saved.get(
                    "penalty", defaults["penalty"]
                ),
            })

        except (json.JSONDecodeError, OSError):
            print(
                "Warning: Could not read Logistic Regression "
                "tuning file; using defaults."
            )

    defaults["solver"] = "liblinear"

    return defaults


def load_xgb_params():

    defaults = {
        "n_estimators": 300,
        "max_depth": 3,
        "learning_rate": 0.03,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 2.0,
    }

    if XGB_PARAMS_FILE.exists():
        try:
            saved = json.loads(XGB_PARAMS_FILE.read_text())

            for key in defaults:
                if key in saved:
                    defaults[key] = saved[key]

        except (json.JSONDecodeError, OSError):
            print(
                "Warning: Could not read XGBoost tuning file; "
                "using defaults."
            )

    return defaults


# ---------------------------------------------------------------------
# Printing and metrics
# ---------------------------------------------------------------------

def print_banner(title):

    width = 112

    print("\n" + "=" * width)
    print(title.center(width))
    print("=" * width)


def print_header(title):

    print("\n" + "-" * 112)
    print(title)
    print("-" * 112)


def compute_metrics(y_true, probabilities):

    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    predictions = (probabilities >= 0.5).astype(int)

    result = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": np.nan,
        "log_loss": np.nan,
    }

    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = roc_auc_score(
            y_true, probabilities
        )

    try:
        result["log_loss"] = log_loss(
            y_true, probabilities, labels=[0, 1]
        )
    except ValueError:
        pass

    return result


def print_metrics_row(
    experiment,
    feature_set,
    model_name,
    partition,
    metrics,
    n,
):

    print(
        f"{experiment:<17} | {feature_set:<16} | "
        f"{model_name:<20} | {partition:<10} | "
        f"{n:>6,} | "
        f"{metrics['accuracy']:>8.4f} | "
        f"{metrics['precision']:>9.4f} | "
        f"{metrics['recall']:>7.4f} | "
        f"{metrics['f1']:>7.4f} | "
        f"{metrics['roc_auc']:>7.4f} | "
        f"{metrics['log_loss']:>8.4f}"
    )


# ---------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------

def prepare_partition(data, target_column, experiment_name):

    data = data.copy()

    if target_column not in data.columns:
        raise ValueError(
            f"{experiment_name}: target column "
            f"'{target_column}' not found."
        )

    data["target"] = data[target_column]

    required = list(dict.fromkeys(
        [
            feature
            for columns in FEATURE_SETS.values()
            for feature in columns
        ]
        + ["target", "date"]
    ))

    missing = [
        column for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{experiment_name}: missing columns: {missing}"
        )

    data = data.dropna(subset=required).copy()

    data["target"] = data["target"].astype(int)

    if not data["target"].isin([0, 1]).all():
        raise ValueError(
            f"{experiment_name}: target must contain only 0 and 1."
        )

    return data.sort_values(
        ["date", "ticker"]
    ).reset_index(drop=True)


# ---------------------------------------------------------------------
# Chronological splitting
# ---------------------------------------------------------------------

def split_one_day_training(train_data):
    """
    Existing 1-day training data is already separated from test data.

    Use the final 15% of its unique dates for validation.
    The remaining 85% becomes the model training partition.
    """

    dates = np.array(
        sorted(pd.to_datetime(train_data["date"]).unique())
    )

    if len(dates) < 10:
        raise ValueError(
            "Not enough dates in the 1-day training dataset."
        )

    validation_start = int(
        len(dates) * (1 - ONE_DAY_VALIDATION_SHARE)
    )

    training_dates = dates[:validation_start]
    validation_dates = dates[validation_start:]

    train = train_data[
        train_data["date"].isin(training_dates)
    ].copy()

    validation = train_data[
        train_data["date"].isin(validation_dates)
    ].copy()

    return train, validation


def chronological_split(data):
    """
    Split raw multi-day data by unique trading dates:
    70% training, 15% validation, 15% testing.
    """

    dates = np.array(
        sorted(pd.to_datetime(data["date"]).unique())
    )

    n_dates = len(dates)

    if n_dates < 10:
        raise ValueError(
            f"Only {n_dates} unique dates available."
        )

    train_end = int(n_dates * TRAIN_SHARE)

    validation_end = int(
        n_dates * (TRAIN_SHARE + VALIDATION_SHARE)
    )

    train_dates = dates[:train_end]
    validation_dates = dates[train_end:validation_end]
    test_dates = dates[validation_end:]

    train = data[
        data["date"].isin(train_dates)
    ].copy()

    validation = data[
        data["date"].isin(validation_dates)
    ].copy()

    test = data[
        data["date"].isin(test_dates)
    ].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError(
            "At least one chronological partition is empty."
        )

    assert train["date"].max() < validation["date"].min()
    assert validation["date"].max() < test["date"].min()

    return train, validation, test


# ---------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------

def build_model(model_name):

    if model_name == "Logistic Regression":

        return LogisticRegression(
            max_iter=2000,
            random_state=SEED,
            **load_logistic_params(),
        )

    if model_name == "XGBoost":

        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=SEED,
            seed=SEED,
            n_jobs=1,
            verbosity=0,
            **load_xgb_params(),
        )

    raise ValueError(f"Unknown model: {model_name}")


# ---------------------------------------------------------------------
# Model fitting and prediction
# ---------------------------------------------------------------------

def fit_and_predict(
    model_name,
    train,
    evaluation,
    features,
    already_scaled=False,
):
    """
    Fit model using training data.

    1-day / 3-day / 5-day:
        Logistic Regression fits StandardScaler on training data only.
        XGBoost uses raw feature values.
    """

    x_train = train[features].to_numpy(dtype=float)

    x_eval = evaluation[features].to_numpy(dtype=float)

    y_train = train["target"].to_numpy(dtype=int)

    scaler = None

    if (
        model_name == "Logistic Regression"
        and not already_scaled
    ):

        scaler = StandardScaler()

        x_train = scaler.fit_transform(x_train)

        x_eval = scaler.transform(x_eval)

    model = build_model(model_name)

    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_eval)[:, 1]

    return model, scaler, probabilities


# ---------------------------------------------------------------------
# Experiment evaluation
# ---------------------------------------------------------------------

def evaluate_experiment(
    train,
    validation,
    test,
    experiment_name,
    target_column,
    already_scaled=False,
):
    """
    For each feature set and model:

      1. Fit on training data.
      2. Report training and validation metrics.
      3. Refit on training + validation.
      4. Evaluate on the untouched test data.

    No test data is used for fitting or model selection.
    """

    train = prepare_partition(
        train, target_column, experiment_name
    )

    validation = prepare_partition(
        validation, target_column, experiment_name
    )

    test = prepare_partition(
        test, target_column, experiment_name
    )

    if train.empty or validation.empty or test.empty:
        raise ValueError(
            f"{experiment_name}: an evaluation partition is empty "
            "after removing missing values."
        )

    print_header(
        f"{experiment_name} — TARGET: {target_column}"
    )

    print(
        f"Train:      {train['date'].min().date()} to "
        f"{train['date'].max().date()} | "
        f"{len(train):,} rows | "
        f"{train['date'].nunique():,} dates\n"

        f"Validation: {validation['date'].min().date()} to "
        f"{validation['date'].max().date()} | "
        f"{len(validation):,} rows | "
        f"{validation['date'].nunique():,} dates\n"

        f"Test:       {test['date'].min().date()} to "
        f"{test['date'].max().date()} | "
        f"{len(test):,} rows | "
        f"{test['date'].nunique():,} dates\n"

        f"Target distribution: "
        f"Down/Non-positive (0) = "
        f"{(pd.concat([train, validation, test])['target'] == 0).mean():.1%}; "
        f"Up/Positive (1) = "
        f"{(pd.concat([train, validation, test])['target'] == 1).mean():.1%}"
    )

    print()

    print(
        f"{'Experiment':<17} | {'Features':<16} | "
        f"{'Model':<20} | {'Partition':<10} | "
        f"{'N':>6} | {'Accuracy':>8} | "
        f"{'Precision':>9} | {'Recall':>7} | "
        f"{'F1':>7} | {'ROC-AUC':>7} | "
        f"{'Log Loss':>8}"
    )

    print("-" * 150)

    results = {}

    for feature_name, features in FEATURE_SETS.items():

        results[feature_name] = {}

        for model_name in (
            "Logistic Regression",
            "XGBoost",
        ):

            # -------------------------------------------------
            # Initial model: training data only
            # -------------------------------------------------

            model, scaler, train_probabilities = fit_and_predict(
                model_name,
                train,
                train,
                features,
                already_scaled=already_scaled,
            )

            validation_x = validation[
                features
            ].to_numpy(dtype=float)

            if scaler is not None:
                validation_x = scaler.transform(validation_x)

            validation_probabilities = model.predict_proba(
                validation_x
            )[:, 1]

            train_metrics = compute_metrics(
                train["target"],
                train_probabilities,
            )

            validation_metrics = compute_metrics(
                validation["target"],
                validation_probabilities,
            )

            print_metrics_row(
                experiment_name,
                feature_name,
                model_name,
                "Train",
                train_metrics,
                len(train),
            )

            print_metrics_row(
                experiment_name,
                feature_name,
                model_name,
                "Validate",
                validation_metrics,
                len(validation),
            )

            # -------------------------------------------------
            # Final model: training + validation
            # -------------------------------------------------

            development = pd.concat(
                [train, validation],
                ignore_index=True,
            )

            final_model, final_scaler, test_probabilities = (
                fit_and_predict(
                    model_name,
                    development,
                    test,
                    features,
                    already_scaled=already_scaled,
                )
            )

            test_metrics = compute_metrics(
                test["target"],
                test_probabilities,
            )

            print_metrics_row(
                experiment_name,
                feature_name,
                model_name,
                "Test",
                test_metrics,
                len(test),
            )

            results[feature_name][model_name] = {
                "train": train_metrics,
                "validation": validation_metrics,
                "test": test_metrics,
            }

        print("-" * 150)

    return results


# ---------------------------------------------------------------------
# Summary comparison
# ---------------------------------------------------------------------

def print_test_summary(all_results):

    print_banner(
        "FINAL OUT-OF-SAMPLE TEST RESULTS"
    )

    print(
        f"{'Experiment':<17} | {'Features':<16} | "
        f"{'Model':<20} | {'Accuracy':>8} | "
        f"{'F1':>7} | {'ROC-AUC':>7} | "
        f"{'Log Loss':>8}"
    )

    print("-" * 112)

    for experiment_name, result in all_results.items():

        for feature_name, models in result.items():

            for model_name, partitions in models.items():

                metrics = partitions["test"]

                print(
                    f"{experiment_name:<17} | "
                    f"{feature_name:<16} | "
                    f"{model_name:<20} | "
                    f"{metrics['accuracy']:>8.4f} | "
                    f"{metrics['f1']:>7.4f} | "
                    f"{metrics['roc_auc']:>7.4f} | "
                    f"{metrics['log_loss']:>8.4f}"
                )


# ---------------------------------------------------------------------
# Multi-day target detection
# ---------------------------------------------------------------------

def find_multiday_target(
    df,
    horizon,
    configured_name,
):

    candidates = [
        configured_name,
        f"target_{horizon}day",
        f"target_{horizon}d_direction",
        f"next_{horizon}d_target",
        f"target_{horizon}d",
    ]

    for candidate in candidates:

        if candidate in df.columns:
            return candidate

    raise ValueError(
        f"No {horizon}-day target column found. "
        f"Expected '{configured_name}'. "
        f"Available columns: {list(df.columns)}"
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    # =============================================================
    # 1. LOAD EXISTING ONE-DAY TRAINING AND TESTING DATA
    # =============================================================

    for path in (TRAIN_1D, TEST_1D):
        if not path.exists():
            raise FileNotFoundError(
                f"Required 1-day file not found: {path}"
            )

    train_1d = pd.read_csv(
        TRAIN_1D,
        parse_dates=["date"],
    )

    test_1d = pd.read_csv(
        TEST_1D,
        parse_dates=["date"],
    )

    train_1d = train_1d.sort_values(
        ["date", "ticker"]
    ).reset_index(drop=True)

    test_1d = test_1d.sort_values(
        ["date", "ticker"]
    ).reset_index(drop=True)

    train_1d = train_1d[
        train_1d["ticker"].isin(TICKERS)
    ].copy()

    test_1d = test_1d[
        test_1d["ticker"].isin(TICKERS)
    ].copy()

    # Validation is taken from the existing 1-day training file.
    train_1d, validation_1d = split_one_day_training(
        train_1d
    )

    print_banner(
        "STAT 491 — TRAIN / VALIDATION / TEST EVALUATION"
    )

    print("ONE-DAY INPUT FILES")
    print(f"Training:   {TRAIN_1D}")
    print(f"Testing:    {TEST_1D}")
    print("Existing scaled data: No")
    print("Additional scaling: No")

    print(
        f"\n1-day training dates: "
        f"{train_1d['date'].min().date()} to "
        f"{train_1d['date'].max().date()}"
    )

    print(
        f"1-day validation dates: "
        f"{validation_1d['date'].min().date()} to "
        f"{validation_1d['date'].max().date()}"
    )

    print(
        f"1-day test dates: "
        f"{test_1d['date'].min().date()} to "
        f"{test_1d['date'].max().date()}"
    )

    all_results = {}

    # =============================================================
    # 2. POOLED ONE-DAY MODELS
    # =============================================================

    print_banner(
        "EXPERIMENT 1 — POOLED ONE-DAY MODELS"
    )

    all_results["Pooled-1-Day"] = evaluate_experiment(
        train_1d,
        validation_1d,
        test_1d,
        "Pooled-1-Day",
        "target",
        already_scaled=False,
    )

    # =============================================================
    # 3. TICKER-SPECIFIC ONE-DAY MODELS
    # =============================================================

    print_banner(
        "EXPERIMENT 2 — TICKER-SPECIFIC ONE-DAY MODELS"
    )

    for ticker in TICKERS:

        print_banner(
            f"ONE-DAY MODEL — {ticker}"
        )

        ticker_train = train_1d[
            train_1d["ticker"] == ticker
        ].copy()

        ticker_validation = validation_1d[
            validation_1d["ticker"] == ticker
        ].copy()

        ticker_test = test_1d[
            test_1d["ticker"] == ticker
        ].copy()

        all_results[f"{ticker}-1-Day"] = (
            evaluate_experiment(
                ticker_train,
                ticker_validation,
                ticker_test,
                f"{ticker}-1-Day",
                "target",
                already_scaled=False,
            )
        )

    # =============================================================
    # 4. POOLED THREE-DAY AND FIVE-DAY MODELS
    # =============================================================

    print_banner(
        "EXPERIMENT 3 — POOLED MULTI-DAY MODELS"
    )

    horizon_files = {
        3: INPUT_3D,
        5: INPUT_5D,
    }

    for horizon, input_file in horizon_files.items():

        if not input_file.exists():
            raise FileNotFoundError(
                f"Multi-day input not found: {input_file}"
            )

        data = pd.read_csv(
            input_file,
            parse_dates=["date"],
        )

        data = data.sort_values(
            ["date", "ticker"]
        ).reset_index(drop=True)

        data = data[
            data["ticker"].isin(TICKERS)
        ].copy()

        target_column = find_multiday_target(
            data,
            horizon,
            MULTIDAY_TARGETS[horizon],
        )

        # Remove observations without valid horizon targets
        # before creating chronological partitions.
        data = data.dropna(
            subset=[target_column]
        ).copy()

        # Create chronological 70/15/15 partitions.
        train, validation, test = chronological_split(
            data
        )

        experiment_name = f"Pooled-{horizon}-Day"

        print_banner(
            f"EXPERIMENT — POOLED {horizon}-DAY MODELS"
        )

        print(f"Input: {input_file}")
        print(f"Target: {target_column}")
        print(f"Raw rows: {len(data):,}")
        print("Additional scaling: Logistic Regression only")

        all_results[experiment_name] = evaluate_experiment(
            train,
            validation,
            test,
            experiment_name,
            target_column,
            already_scaled=False,
        )

    # =============================================================
    # 5. FINAL TEST COMPARISON
    # =============================================================

    print_test_summary(all_results)

    print_banner(
        "EVALUATION COMPLETE"
    )

    print(f"Random seed: {SEED}")
    print("No output files were saved.")
    print("The 3-day and 5-day splits were created in memory only.")


if __name__ == "__main__":
    main()
