
"""
Minimum Detectable Signal Simulation

Research question:
How strong must the signal be before the modeling pipeline
can reliably detect it?

Outcome DGP:
    next_log_return = ticker_intercept
                      + signal_multiplier * X_t @ beta
                      + Student_t_error

The binary target is:
    target = 1 if next_log_return > 0
             0 otherwise

Calibration:
- Feature dynamics estimated from train.csv.
- Continuous next-day returns recovered from modeling_dataset.csv.
- OLS estimates the empirical feature-return relationship.
- Student's t errors are calibrated using OLS residual variation.

Comparisons:
- Logistic Regression vs. XGBoost
- Financial-only vs. financial + sentiment
- 1, 2, 4, 8, and 15 years of training history
- Signal multipliers: 0.25, 0.50, 1.00, 1.50, 2.00

"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import t as student_t

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODELING_FILE = (
    ROOT / "data" / "interim" / "merged" / "modeling_dataset.csv"
)

TRAIN_FILE = (
    ROOT / "data" / "processed" / "train.csv"
)

LOGISTIC_PARAMS_FILE = (
    ROOT / "reports" / "tuning" / "logistic_best_params.json"
)

XGB_PARAMS_FILE = (
    ROOT / "reports" / "tuning" / "xgboost_best_params.json"
)

SPLIT_DATE = pd.Timestamp("2024-12-01")

RANDOM_STATE = 491

TRADING_DAYS_PER_YEAR = 252

HISTORY_YEARS = [1, 2, 4, 8, 15]

TEST_YEARS = 1

SIGNAL_MULTIPLIERS = [0.25, 0.50, 1.00, 1.50, 2.00]

N_REPLICATIONS = 20

# Heavy-tailed return disturbances.
T_DF = 5


# ============================================================
# 2. FEATURE DEFINITIONS
# ============================================================

FINANCIAL_FEATURES = [
    "log_return_lag1",
    "log_return_lag2",
    "SP500_return",
    "VIX",
    "return_mean_3",
    "return_vol_3",
]

SENTIMENT_FEATURES = [
    "sentiment_momentum",
    "sentiment_vol_3",
    "sentiment_extreme",
    "no_news_flag",
]

INTERACTION_FEATURES = [
    "sent_x_vix",
    "sent_x_return",
]

COMBINED_FEATURES = (
    FINANCIAL_FEATURES
    + SENTIMENT_FEATURES
    + INTERACTION_FEATURES
)

FEATURE_SETS = {
    "Financial only": FINANCIAL_FEATURES,
    "Financial + sentiment": COMBINED_FEATURES,
}

# Continuous variables generated jointly through a VAR(1).
CONTINUOUS_FEATURES = [
    "log_return_lag1",
    "log_return_lag2",
    "SP500_return",
    "VIX",
    "return_mean_3",
    "return_vol_3",
    "sentiment_momentum",
    "sentiment_vol_3",
]

# Binary variables generated separately.
BINARY_FEATURES = [
    "sentiment_extreme",
    "no_news_flag",
]


# ============================================================
# 3. LOAD TUNED HYPERPARAMETERS
# ============================================================

def load_params(path):
    with open(path, "r") as file:
        params = json.load(file)

    if "best_params" in params:
        params = params["best_params"]

    # Handle parameters saved with pipeline prefixes.
    return {
        key.split("__")[-1]: value
        for key, value in params.items()
    }


logistic_params = load_params(LOGISTIC_PARAMS_FILE)
xgb_params = load_params(XGB_PARAMS_FILE)

logistic_allowed = {
    "C",
    "penalty",
    "solver",
    "max_iter",
    "class_weight",
    "tol",
    "fit_intercept",
}

xgb_allowed = {
    "n_estimators",
    "max_depth",
    "learning_rate",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "reg_lambda",
    "reg_alpha",
    "gamma",
    "max_delta_step",
    "scale_pos_weight",
    "max_leaves",
    "grow_policy",
}

logistic_params = {
    k: v for k, v in logistic_params.items()
    if k in logistic_allowed
}

xgb_params = {
    k: v for k, v in xgb_params.items()
    if k in xgb_allowed
}


# ============================================================
# 4. LOAD DATA
# ============================================================

modeling_df = pd.read_csv(
    MODELING_FILE,
    parse_dates=["date"],
)

train_df = pd.read_csv(
    TRAIN_FILE,
    parse_dates=["date"],
)

required_features = COMBINED_FEATURES

missing = [
    col for col in required_features
    if col not in train_df.columns
]

if missing:
    raise ValueError(
        f"Missing features in train.csv: {missing}"
    )

if "log_return" not in modeling_df.columns:
    raise ValueError(
        "modeling_dataset.csv must contain log_return."
    )

if "next_dir" not in modeling_df.columns:
    raise ValueError(
        "modeling_dataset.csv must contain next_dir."
    )

if not {"date", "ticker"}.issubset(train_df.columns):
    raise ValueError(
        "train.csv must contain date and ticker."
    )

if not {"date", "ticker"}.issubset(modeling_df.columns):
    raise ValueError(
        "modeling_dataset.csv must contain date and ticker."
    )


# ============================================================
# 5. ALIGN NEXT-DAY CONTINUOUS RETURNS
# ============================================================

"""
The log_return column in modeling_dataset.csv represents
the return for the date on that row.

Therefore, shift it backward within each ticker so that
today's features are paired with tomorrow's return.

The next_date column is also retained to prevent leakage
across the December 1, 2024 split.
"""

modeling_df = (
    modeling_df
    .sort_values(["ticker", "date"])
    .copy()
)

grouped = modeling_df.groupby("ticker")

modeling_df["next_log_return"] = (
    grouped["log_return"].shift(-1)
)

modeling_df["next_date"] = (
    grouped["date"].shift(-1)
)

# Verify that the shifted return direction agrees with next_dir.
comparison = modeling_df.dropna(
    subset=["next_log_return", "next_dir"]
).copy()

comparison["derived_direction"] = (
    comparison["next_log_return"] > 0
).astype(int)

agreement = (
    comparison["derived_direction"]
    == comparison["next_dir"].astype(int)
).mean()

print("\nNEXT-DAY TARGET ALIGNMENT")
print("-" * 55)
print(f"Agreement between shifted return and next_dir: {agreement:.3%}")

if agreement < 0.99:
    raise ValueError(
        "The shifted log_return does not sufficiently agree "
        "with next_dir. Check how next_dir was constructed."
    )


# Merge continuous next-day returns into the existing training data.
return_data = modeling_df[
    [
        "date",
        "ticker",
        "next_log_return",
        "next_date",
    ]
].copy()

train_df = train_df.merge(
    return_data,
    on=["date", "ticker"],
    how="inner",
    validate="one_to_one",
)

# Use only observations whose predictor date AND outcome date
# are both before the chronological split.
calibration_df = train_df[
    (train_df["date"] < SPLIT_DATE)
    & (train_df["next_date"] < SPLIT_DATE)
].copy()

calibration_df = calibration_df.dropna(
    subset=COMBINED_FEATURES + ["next_log_return"]
)

if len(calibration_df) == 0:
    raise ValueError(
        "No valid observations remain for DGP calibration."
    )

TICKERS = sorted(calibration_df["ticker"].unique().tolist())

print("\nCALIBRATION DATA")
print("-" * 55)
print(f"Rows: {len(calibration_df):,}")
print(f"Tickers: {TICKERS}")
print(f"Calibration period: "
      f"{calibration_df['date'].min().date()} to "
      f"{calibration_df['next_date'].max().date()}")


# ============================================================
# 6. PREPARE FEATURE DATA
# ============================================================

calibration_df = calibration_df.sort_values(
    ["ticker", "date"]
).copy()

# Replace invalid numeric values.
for col in COMBINED_FEATURES:
    calibration_df[col] = pd.to_numeric(
        calibration_df[col],
        errors="coerce",
    )

calibration_df = calibration_df.replace(
    [np.inf, -np.inf],
    np.nan,
)

# Impute continuous variables using calibration data only.
continuous_medians = (
    calibration_df[CONTINUOUS_FEATURES].median()
)

calibration_df[CONTINUOUS_FEATURES] = (
    calibration_df[CONTINUOUS_FEATURES]
    .fillna(continuous_medians)
)

# Binary indicators.
for col in BINARY_FEATURES:
    calibration_df[col] = (
        calibration_df[col]
        .fillna(0)
        .astype(int)
        .clip(0, 1)
    )

# Reconstruct interaction features using the project's definitions.
calibration_df["sent_x_vix"] = (
    calibration_df["sentiment_momentum"]
    * calibration_df["VIX"]
)

calibration_df["sent_x_return"] = (
    calibration_df["sentiment_momentum"]
    * calibration_df["log_return_lag1"]
)

# Remove any remaining invalid observations.
calibration_df = calibration_df.dropna(
    subset=COMBINED_FEATURES + ["next_log_return"]
)


# ============================================================
# 7. ESTIMATE THE FEATURE-RETURN RELATIONSHIP
# ============================================================

"""
Estimate the empirical relationship:

    R_(i,t+1) = alpha_i + beta' X_(i,t) + error_(i,t+1)

The regression includes ticker indicators to account for
different average return levels across the three stocks.

Features are standardized before estimating beta.

The estimated coefficients provide the signal pattern
for the synthetic DGP.
"""

feature_scaler = StandardScaler()

X_calibration = feature_scaler.fit_transform(
    calibration_df[COMBINED_FEATURES]
)

# Ticker fixed-effect indicators.
ticker_dummies = pd.get_dummies(
    calibration_df["ticker"],
    drop_first=True,
    dtype=float,
)

X_regression = np.column_stack([
    X_calibration,
    ticker_dummies.to_numpy(),
])

y_calibration = calibration_df[
    "next_log_return"
].to_numpy(dtype=float)

return_regression = LinearRegression()

return_regression.fit(
    X_regression,
    y_calibration,
)

n_combined_features = len(COMBINED_FEATURES)

TRUE_BETA = return_regression.coef_[
    :n_combined_features
]

BASE_INTERCEPT = return_regression.intercept_

TICKER_EFFECTS = {
    ticker: 0.0
    for ticker in TICKERS
}

for ticker, coefficient in zip(
    ticker_dummies.columns,
    return_regression.coef_[n_combined_features:],
):
    TICKER_EFFECTS[ticker] = coefficient

# Calculate residual variation.
fitted_returns = return_regression.predict(
    X_regression
)

residuals = y_calibration - fitted_returns

RESIDUAL_SD = np.std(
    residuals,
    ddof=1,
)

if RESIDUAL_SD <= 0:
    raise ValueError(
        "Estimated residual standard deviation must be positive."
    )

# Convert the desired residual standard deviation to the scale
# parameter of a Student's t distribution.
#
# Var(t_df) = df / (df - 2)
#
# Therefore:
# scale = residual_sd / sqrt(df / (df - 2))

T_SCALE = RESIDUAL_SD / np.sqrt(
    T_DF / (T_DF - 2)
)

print("\nCONTINUOUS RETURN MODEL")
print("-" * 55)
print(f"Empirical next-day return SD: "
      f"{np.std(y_calibration, ddof=1):.6f}")
print(f"OLS residual SD: {RESIDUAL_SD:.6f}")
print(f"Student's t degrees of freedom: {T_DF}")
print(f"Student's t scale: {T_SCALE:.6f}")
print(f"Number of calibrated coefficients: {len(TRUE_BETA)}")


# ============================================================
# 8. CALIBRATE FEATURE DYNAMICS
# ============================================================

"""
Continuous features follow a pooled VAR(1):

    X_t - mu = A(X_(t-1) - mu) + epsilon_t

The process is estimated from adjacent training observations
within each ticker.

The generated series are adjusted to match the empirical
training-data mean and covariance.
"""

X_empirical = calibration_df[
    CONTINUOUS_FEATURES
].to_numpy(dtype=float)

FEATURE_MEAN = X_empirical.mean(axis=0)

FEATURE_COV = np.cov(
    X_empirical,
    rowvar=False,
)

n_continuous = len(CONTINUOUS_FEATURES)

previous_rows = []
current_rows = []

for ticker in TICKERS:

    ticker_df = (
        calibration_df[
            calibration_df["ticker"] == ticker
        ]
        .sort_values("date")
    )

    values = ticker_df[
        CONTINUOUS_FEATURES
    ].to_numpy(dtype=float)

    if len(values) < 2:
        continue

    previous_rows.append(values[:-1])
    current_rows.append(values[1:])

if not previous_rows:
    raise ValueError(
        "Insufficient adjacent observations to estimate VAR."
    )

X_previous = np.vstack(previous_rows)
X_current = np.vstack(current_rows)

X_previous_centered = X_previous - FEATURE_MEAN
X_current_centered = X_current - FEATURE_MEAN

# Estimate VAR coefficient matrix.
A = np.linalg.lstsq(
    X_previous_centered,
    X_current_centered,
    rcond=None,
)[0].T

# Ensure the process is stable.
spectral_radius = np.max(
    np.abs(np.linalg.eigvals(A))
)

if spectral_radius >= 0.98:
    A *= 0.98 / spectral_radius

# Estimate innovation covariance.
var_residuals = (
    X_current_centered
    - X_previous_centered @ A.T
)

Q = np.cov(
    var_residuals,
    rowvar=False,
)

Q = (Q + Q.T) / 2

# Ensure positive semi-definiteness.
q_values, q_vectors = np.linalg.eigh(Q)

q_values = np.maximum(q_values, 1e-8)

Q = (
    q_vectors
    @ np.diag(q_values)
    @ q_vectors.T
)


# ============================================================
# 9. ESTIMATE BINARY FEATURE TRANSITIONS
# ============================================================

"""
Both sentiment_extreme and no_news_flag are binary variables.

Their transition probabilities are estimated separately
from adjacent observations within each ticker.
"""

binary_transitions = {}

binary_prevalence = {}

for col in BINARY_FEATURES:

    transitions = np.ones((2, 2))

    for ticker in TICKERS:

        ticker_df = (
            calibration_df[
                calibration_df["ticker"] == ticker
            ]
            .sort_values("date")
        )

        values = (
            ticker_df[col]
            .to_numpy(dtype=int)
        )

        for previous, current in zip(
            values[:-1],
            values[1:],
        ):
            transitions[previous, current] += 1

    binary_transitions[col] = (
        transitions
        / transitions.sum(axis=1, keepdims=True)
    )

    binary_prevalence[col] = (
        calibration_df[col].mean()
    )


# ============================================================
# 10. GENERATE SYNTHETIC FEATURES
# ============================================================

def symmetric_matrix_root(matrix, inverse=False):

    values, vectors = np.linalg.eigh(
        (matrix + matrix.T) / 2
    )

    values = np.maximum(values, 1e-8)

    if inverse:
        values = 1 / np.sqrt(values)
    else:
        values = np.sqrt(values)

    return vectors @ np.diag(values) @ vectors.T


def generate_continuous_series(n_dates, rng):

    burn_in = 500

    total_dates = n_dates + burn_in

    series = np.zeros(
        (total_dates, n_continuous)
    )

    series[0] = FEATURE_MEAN

    innovations = rng.multivariate_normal(
        mean=np.zeros(n_continuous),
        cov=Q,
        size=total_dates - 1,
    )

    for t in range(1, total_dates):

        previous = (
            series[t - 1] - FEATURE_MEAN
        )

        series[t] = (
            FEATURE_MEAN
            + A @ previous
            + innovations[t - 1]
        )

    series = series[burn_in:]

    # Match empirical feature moments.
    simulated_mean = series.mean(axis=0)

    simulated_cov = np.cov(
        series,
        rowvar=False,
    )

    whitening = symmetric_matrix_root(
        simulated_cov,
        inverse=True,
    )

    coloring = symmetric_matrix_root(
        FEATURE_COV,
    )

    series = (
        (series - simulated_mean)
        @ whitening
        @ coloring
        + FEATURE_MEAN
    )

    return series


def generate_binary_series(col, n_dates, rng):

    transition = binary_transitions[col]

    result = np.zeros(
        n_dates,
        dtype=int,
    )

    result[0] = rng.binomial(
        1,
        binary_prevalence[col],
    )

    for t in range(1, n_dates):

        previous = result[t - 1]

        result[t] = rng.choice(
            [0, 1],
            p=transition[previous],
        )

    return result


def generate_synthetic_panel(n_dates, rng):

    panels = []

    for ticker in TICKERS:

        continuous = generate_continuous_series(
            n_dates,
            rng,
        )

        ticker_df = pd.DataFrame(
            continuous,
            columns=CONTINUOUS_FEATURES,
        )

        for col in BINARY_FEATURES:

            ticker_df[col] = generate_binary_series(
                col,
                n_dates,
                rng,
            )

        # Recreate interactions using the original definitions.
        ticker_df["sent_x_vix"] = (
            ticker_df["sentiment_momentum"]
            * ticker_df["VIX"]
        )

        ticker_df["sent_x_return"] = (
            ticker_df["sentiment_momentum"]
            * ticker_df["log_return_lag1"]
        )

        ticker_df["ticker"] = ticker

        ticker_df["date_index"] = np.arange(
            n_dates
        )

        panels.append(ticker_df)

    return pd.concat(
        panels,
        ignore_index=True,
    )


# ============================================================
# 11. GENERATE CONTINUOUS NEXT-DAY RETURNS
# ============================================================

def generate_synthetic_returns(
    synthetic_df,
    multiplier,
    rng,
):
    """
    Generate continuous returns:

        R_(i,t+1) = alpha_i + lambda * beta'X_(i,t) + error

    Errors follow a Student's t distribution with df = 5.

    The binary target is obtained from the sign of the return.
    """

    X = synthetic_df[
        COMBINED_FEATURES
    ].to_numpy(dtype=float)

    X_standardized = (
        X - feature_scaler.mean_
    ) / feature_scaler.scale_

    signal = (
        X_standardized @ TRUE_BETA
    )

    ticker_baseline = synthetic_df[
        "ticker"
    ].map(
        lambda ticker: (
            BASE_INTERCEPT
            + TICKER_EFFECTS[ticker]
        )
    ).to_numpy()

    # Heavy-tailed random return disturbances.
    errors = (
        rng.standard_t(
            df=T_DF,
            size=len(synthetic_df),
        )
        * T_SCALE
    )

    generated_returns = (
        ticker_baseline
        + multiplier * signal
        + errors
    )

    return generated_returns


# ============================================================
# 12. MODEL BUILDERS
# ============================================================

def build_logistic_model():

    params = {
        "random_state": RANDOM_STATE,
        "max_iter": 3000,
    }

    params.update(logistic_params)

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(**params)),
        ]
    )


def build_xgb_model():

    params = {
        "random_state": RANDOM_STATE,
        "eval_metric": "logloss",
        "n_jobs": -1,
        "verbosity": 0,
    }

    params.update(xgb_params)

    return XGBClassifier(**params)


# ============================================================
# 13. RUN SIMULATION
# ============================================================

rng = np.random.default_rng(RANDOM_STATE)

MAX_HISTORY_DAYS = (
    max(HISTORY_YEARS) * TRADING_DAYS_PER_YEAR
)

TEST_DAYS = (
    TEST_YEARS * TRADING_DAYS_PER_YEAR
)

TOTAL_DAYS = (
    MAX_HISTORY_DAYS + TEST_DAYS
)

results = []

print("\nRUNNING SIMULATION")
print("=" * 65)

for replication in range(N_REPLICATIONS):

    print(
        f"Replication {replication + 1}/{N_REPLICATIONS}",
        end="\r",
    )

    # Generate a new complete synthetic feature panel.
    synthetic_df = generate_synthetic_panel(
        TOTAL_DAYS,
        rng,
    )

    # Generate a separate return disturbance for each
    # signal multiplier, with the same feature panel.
    for multiplier in SIGNAL_MULTIPLIERS:

        synthetic_returns = generate_synthetic_returns(
            synthetic_df,
            multiplier,
            rng,
        )

        simulation_df = synthetic_df.copy()

        simulation_df["synthetic_return"] = (
            synthetic_returns
        )

        # Construct the binary target from the return sign.
        simulation_df["target"] = (
            simulation_df["synthetic_return"] > 0
        ).astype(int)

        for history_years in HISTORY_YEARS:

            train_days = (
                history_years * TRADING_DAYS_PER_YEAR
            )

            # All history lengths use the same final test period.
            train_start = (
                MAX_HISTORY_DAYS - train_days
            )

            train_end = MAX_HISTORY_DAYS

            test_start = MAX_HISTORY_DAYS

            test_end = TOTAL_DAYS

            train_mask = (
                (simulation_df["date_index"] >= train_start)
                & (simulation_df["date_index"] < train_end)
            )

            test_mask = (
                (simulation_df["date_index"] >= test_start)
                & (simulation_df["date_index"] < test_end)
            )

            train_sim = simulation_df.loc[
                train_mask
            ]

            test_sim = simulation_df.loc[
                test_mask
            ]

            for feature_set_name, features in FEATURE_SETS.items():

                X_train = train_sim[features]
                y_train = train_sim["target"]

                X_test = test_sim[features]
                y_test = test_sim["target"]

                # Skip a replication if a test set has only
                # one outcome class.
                if y_test.nunique() < 2:
                    continue

                # -------------------------------
                # Logistic Regression
                # -------------------------------

                lr_model = build_logistic_model()

                lr_model.fit(
                    X_train,
                    y_train,
                )

                lr_probabilities = (
                    lr_model.predict_proba(X_test)[:, 1]
                )

                lr_auc = roc_auc_score(
                    y_test,
                    lr_probabilities,
                )

                results.append({
                    "replication": replication,
                    "model": "Logistic Regression",
                    "feature_set": feature_set_name,
                    "history_years": history_years,
                    "signal_multiplier": multiplier,
                    "auc": lr_auc,
                })

                # -------------------------------
                # XGBoost
                # -------------------------------

                xgb_model = build_xgb_model()

                xgb_model.fit(
                    X_train,
                    y_train,
                )

                xgb_probabilities = (
                    xgb_model.predict_proba(X_test)[:, 1]
                )

                xgb_auc = roc_auc_score(
                    y_test,
                    xgb_probabilities,
                )

                results.append({
                    "replication": replication,
                    "model": "XGBoost",
                    "feature_set": feature_set_name,
                    "history_years": history_years,
                    "signal_multiplier": multiplier,
                    "auc": xgb_auc,
                })


print("\nSimulation complete.")


# ============================================================
# 14. SUMMARIZE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

if results_df.empty:
    raise RuntimeError(
        "No simulation results were produced."
    )

summary = (
    results_df
    .groupby([
        "model",
        "feature_set",
        "history_years",
        "signal_multiplier",
    ])["auc"]
    .agg(
        mean_auc="mean",
        sd_auc="std",
        n="count",
    )
    .reset_index()
)

summary["se_auc"] = (
    summary["sd_auc"]
    / np.sqrt(summary["n"])
)

# t-based confidence interval across simulation replications.
critical_value = student_t.ppf(
    0.975,
    df=summary["n"] - 1,
)

summary["ci_lower"] = (
    summary["mean_auc"]
    - critical_value * summary["se_auc"]
)

summary["ci_upper"] = (
    summary["mean_auc"]
    + critical_value * summary["se_auc"]
)

# Operational detection criterion.
summary["detected"] = (
    summary["ci_lower"] > 0.50
)


# ============================================================
# 15. PRINT RESULTS
# ============================================================

print("\nSIMULATION RESULTS")
print("=" * 100)

print(
    summary[
        [
            "model",
            "feature_set",
            "history_years",
            "signal_multiplier",
            "mean_auc",
            "ci_lower",
            "ci_upper",
            "n",
            "detected",
        ]
    ].to_string(
        index=False,
        formatters={
            "mean_auc": "{:.3f}".format,
            "ci_lower": "{:.3f}".format,
            "ci_upper": "{:.3f}".format,
        },
    )
)


# ============================================================
# 16. MINIMUM DETECTABLE SIGNAL
# ============================================================

print("\nMINIMUM DETECTABLE SIGNAL")
print("=" * 75)

for model_name in [
    "Logistic Regression",
    "XGBoost",
]:

    for feature_set_name in FEATURE_SETS:

        print(
            f"\n{model_name} | {feature_set_name}"
        )

        for history_years in HISTORY_YEARS:

            subset = summary[
                (summary["model"] == model_name)
                & (
                    summary["feature_set"]
                    == feature_set_name
                )
                & (
                    summary["history_years"]
                    == history_years
                )
            ].sort_values("signal_multiplier")

            detected = subset[
                subset["detected"]
            ]

            if len(detected) > 0:

                minimum_signal = (
                    detected.iloc[0]["signal_multiplier"]
                )

                print(
                    f"{history_years:>2} years: "
                    f"{minimum_signal:.2f}"
                )

            else:

                print(
                    f"{history_years:>2} years: "
                    "Not detected at tested signal strengths"
                )


# ============================================================
# 17. PLOT RESULTS
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 10),
    sharex=True,
    sharey=True,
)

model_names = [
    "Logistic Regression",
    "XGBoost",
]

feature_set_names = [
    "Financial only",
    "Financial + sentiment",
]

for row, model_name in enumerate(model_names):

    for col, feature_set_name in enumerate(feature_set_names):

        ax = axes[row, col]

        subset = summary[
            (summary["model"] == model_name)
            & (
                summary["feature_set"]
                == feature_set_name
            )
        ]

        for history_years in HISTORY_YEARS:

            line_data = subset[
                subset["history_years"] == history_years
            ].sort_values("signal_multiplier")

            ax.plot(
                line_data["signal_multiplier"],
                line_data["mean_auc"],
                marker="o",
                linewidth=2,
                label=f"{history_years} years",
            )

            ax.fill_between(
                line_data["signal_multiplier"],
                line_data["ci_lower"],
                line_data["ci_upper"],
                alpha=0.10,
            )

        ax.axhline(
            0.50,
            linestyle="--",
            linewidth=1.2,
            label="Chance level",
        )

        ax.set_title(
            f"{model_name}\n{feature_set_name}"
        )

        ax.set_xlabel(
            "Signal strength multiplier"
        )

        ax.set_ylabel(
            "Test AUC"
        )

        ax.set_xticks(
            SIGNAL_MULTIPLIERS
        )

        ax.grid(
            True,
            alpha=0.3,
        )

        ax.legend(
            title="Training history",
            fontsize=8,
        )


fig.suptitle(
    "Minimum Detectable Signal by Model and Training History",
    fontsize=15,
)

plt.tight_layout()
plt.show()
