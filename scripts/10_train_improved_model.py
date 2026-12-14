"""
Train improved models with filtered data and additional features.

Improvements:
1. Remove neutral/missing sentiment (only use days with actual news)
2. Add technical indicators: volume, volatility
3. Focus on extreme sentiment days (|sentiment| > 0.3)
4. Filter out no_news_flag days
"""
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]

def load_and_enhance_data():
    """Load raw data and add enhanced features."""
    # Load market data with volume
    market = pd.read_csv(ROOT / "data/raw/market/financial_wide.csv", parse_dates=["Date"])
    
    # Load processed features
    model_features = pd.read_csv(ROOT / "data/processed/model_features.csv", parse_dates=["date"])
    
    # Load sentiment with flags
    sentiment_raw = pd.read_csv(ROOT / "data/interim/sentiment/sentiment_features.csv", parse_dates=["date"])
    modeling_with_flag = pd.read_csv(ROOT / "data/processed/modeling_with_flag.csv", parse_dates=["date"])
    
    # Merge to get volume and no_news_flag
    data = model_features.copy()
    
    # Add volume features from market data (normalized by ticker)
    market_long = []
    for ticker in ("META", "NVDA", "INTC"):
        ticker_market = pd.DataFrame({
            "date": market["Date"],
            "ticker": ticker,
            "volume": market[f"{ticker}_Volume"],
            "close": market[f"{ticker}_Close"]
        })
        market_long.append(ticker_market)
    market_long = pd.concat(market_long, ignore_index=True)
    
    # Merge volume data
    data = data.merge(market_long[["date", "ticker", "volume"]], on=["date", "ticker"], how="left")
    
    # Add no_news_flag from modeling_with_flag
    flag_cols = modeling_with_flag[["date", "ticker", "no_news_flag"]].drop_duplicates()
    data = data.merge(flag_cols, on=["date", "ticker"], how="left", suffixes=("", "_y"))
    
    # Add avg_sentiment from modeling_with_flag for extreme filtering
    sent_cols = modeling_with_flag[["date", "ticker", "avg_sentiment"]].drop_duplicates()
    data = data.merge(sent_cols, on=["date", "ticker"], how="left", suffixes=("", "_y"))
    
    # Fill missing volume with median
    data["volume"] = data.groupby("ticker")["volume"].transform(
        lambda x: x.fillna(x.median())
    )
    
    # Calculate volume-based features
    data["log_volume"] = np.log(data["volume"] + 1)
    data["volume_ma_5"] = data.groupby("ticker")["volume"].transform(
        lambda x: x.rolling(5, min_periods=1).mean()
    )
    data["volume_vol"] = data.groupby("ticker")["volume"].transform(
        lambda x: x.rolling(5, min_periods=1).std()
    )
    
    # Volatility (already have return_vol_3, add more)
    data["abs_return"] = np.abs(data["log_return_lag1"])
    data["return_vol_5"] = data.groupby("ticker")["log_return_lag1"].transform(
        lambda x: x.rolling(5, min_periods=1).std()
    )
    
    # Extreme sentiment indicator
    data["extreme_sentiment"] = (
        (data["sentiment_momentum"].abs() > 0.3).astype(int)
    )
    
    return data

def create_train_test_split(data):
    """Create chronological split before 2024-12-01."""
    split_date = pd.Timestamp("2024-12-01")
    train = data[data["date"] < split_date].copy()
    test = data[data["date"] >= split_date].copy()
    return train, test

def filter_high_signal_data(train, test):
    """
    Filter for high-signal subsets:
    1. Remove no_news_flag days
    2. Focus on days with actual sentiment (not neutral)
    3. Keep extreme sentiment subset
    """
    # Main filter: only days with news (no_news_flag == 0)
    train_with_news = train[train["no_news_flag"] == 0].dropna(subset=["target"])
    test_with_news = test[test["no_news_flag"] == 0].dropna(subset=["target"])
    
    # Extreme sentiment subset: only |sentiment| > 0.3
    train_extreme = train_with_news[
        train_with_news["sentiment_momentum"].abs() > 0.3
    ].dropna(subset=["target"])
    test_extreme = test_with_news[
        test_with_news["sentiment_momentum"].abs() > 0.3
    ].dropna(subset=["target"])
    
    return {
        "with_news": (train_with_news, test_with_news),
        "extreme_sentiment": (train_extreme, test_extreme)
    }

def train_and_evaluate(train, test, features, model_name, dataset_type):
    """Train both logistic regression and XGBoost."""
    X_train = train[features].fillna(0)
    y_train = train["target"]
    X_test = test[features].fillna(0)
    y_test = test["target"]
    
    results = {
        "model": model_name,
        "dataset": dataset_type,
        "n_train": len(train),
        "n_test": len(test),
        "features": features,
    }
    
    # Logistic Regression
    lr = LogisticRegression(solver="lbfgs", max_iter=1000, C=0.1, random_state=491)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_proba = lr.predict_proba(X_test)[:, 1]
    
    results["logistic"] = {
        "accuracy": float(accuracy_score(y_test, lr_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, lr_pred)),
        "roc_auc": float(roc_auc_score(y_test, lr_proba)),
        "classification_report": classification_report(y_test, lr_pred, output_dict=True)
    }
    
    # XGBoost
    xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=491,
        n_jobs=1,
    )
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)
    xgb_proba = xgb.predict_proba(X_test)[:, 1]
    
    results["xgboost"] = {
        "accuracy": float(accuracy_score(y_test, xgb_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, xgb_pred)),
        "roc_auc": float(roc_auc_score(y_test, xgb_proba)),
        "feature_importance": dict(zip(
            features,
            xgb.feature_importances_.tolist()
        )),
        "classification_report": classification_report(y_test, xgb_pred, output_dict=True)
    }
    
    return results, lr, xgb

def main():
    print("Loading and enhancing data...")
    data = load_and_enhance_data()
    print(f"Total records: {len(data)}")
    
    print("Creating train/test split...")
    train, test = create_train_test_split(data)
    print(f"Train: {len(train)}, Test: {len(test)}")
    
    print("Filtering high-signal subsets...")
    subsets = filter_high_signal_data(train, test)
    
    train_news, test_news = subsets["with_news"]
    train_extreme, test_extreme = subsets["extreme_sentiment"]
    
    print(f"  With news: Train {len(train_news)}, Test {len(test_news)}")
    print(f"  Extreme sentiment: Train {len(train_extreme)}, Test {len(test_extreme)}")
    
    # Define enhanced features
    base_features = ["log_return_lag1", "log_return_lag2", "SP500_return", "VIX", 
                     "return_mean_3", "return_vol_3", "sentiment_momentum", 
                     "sentiment_vol_3", "sentiment_extreme", "sent_x_vix", 
                     "sent_x_return", "no_news_flag"]
    
    enhanced_features = base_features + [
        "log_volume", "volume_ma_5", "volume_vol", "abs_return", 
        "return_vol_5", "extreme_sentiment"
    ]
    
    all_results = []
    
    # Test 1: Data with news only (remove neutral/missing)
    print("\n" + "="*80)
    print("TEST 1: High-Quality Data (news days only)")
    print("="*80)
    results_news, lr_news, xgb_news = train_and_evaluate(
        train_news, test_news, base_features, "Improved (News Only)", "with_actual_news"
    )
    all_results.append(results_news)
    print(f"  Logistic Regression Accuracy: {results_news['logistic']['accuracy']:.4f}")
    print(f"  XGBoost Accuracy: {results_news['xgboost']['accuracy']:.4f}")
    
    # Test 2: Enhanced features on news data
    print("\n" + "="*80)
    print("TEST 2: High-Quality Data + Enhanced Features")
    print("="*80)
    results_enhanced, lr_enh, xgb_enh = train_and_evaluate(
        train_news, test_news, enhanced_features, "Enhanced (News + Features)", "with_actual_news"
    )
    all_results.append(results_enhanced)
    print(f"  Logistic Regression Accuracy: {results_enhanced['logistic']['accuracy']:.4f}")
    print(f"  XGBoost Accuracy: {results_enhanced['xgboost']['accuracy']:.4f}")
    
    # Test 3: Extreme sentiment only
    print("\n" + "="*80)
    print("TEST 3: Extreme Sentiment Days Only")
    print("="*80)
    results_extreme, lr_ext, xgb_ext = train_and_evaluate(
        train_extreme, test_extreme, base_features, "Extreme Sentiment Only", "extreme_sentiment"
    )
    all_results.append(results_extreme)
    print(f"  Logistic Regression Accuracy: {results_extreme['logistic']['accuracy']:.4f}")
    print(f"  XGBoost Accuracy: {results_extreme['xgboost']['accuracy']:.4f}")
    
    # Test 4: Extreme sentiment + enhanced features
    print("\n" + "="*80)
    print("TEST 4: Extreme Sentiment + Enhanced Features")
    print("="*80)
    results_extreme_enh, lr_ext_enh, xgb_ext_enh = train_and_evaluate(
        train_extreme, test_extreme, enhanced_features, "Extreme + Enhanced", "extreme_sentiment"
    )
    all_results.append(results_extreme_enh)
    print(f"  Logistic Regression Accuracy: {results_extreme_enh['logistic']['accuracy']:.4f}")
    print(f"  XGBoost Accuracy: {results_extreme_enh['xgboost']['accuracy']:.4f}")
    
    # Summary comparison
    print("\n" + "="*80)
    print("RESULTS COMPARISON")
    print("="*80)
    print(f"{'Model':<35} {'Logistic':<12} {'XGBoost':<12}")
    print("-" * 60)
    for result in all_results:
        model_name = result["model"]
        lr_acc = result['logistic']['accuracy']
        xgb_acc = result['xgboost']['accuracy']
        print(f"{model_name:<35} {lr_acc:<12.4f} {xgb_acc:<12.4f}")
    
    # Save comprehensive report
    report_path = ROOT / "reports/improved_model_comparison.json"
    report_path.parent.mkdir(exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✓ Report saved to {report_path.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
