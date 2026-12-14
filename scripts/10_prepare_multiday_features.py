"""
Prepare multi-day horizon targets (3-day and 5-day forward returns).
Creates alternative target variables to test whether longer prediction horizons improve signal.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/model_features.csv"
OUTPUT_3D = ROOT / "data/processed/model_features_3day_horizon.csv"
OUTPUT_5D = ROOT / "data/processed/model_features_5day_horizon.csv"

def create_multiday_targets(data, horizon_days, horizon_name):
    """
    Create a new target column for the specified horizon.
    
    For each row, compute the return over the next `horizon_days` trading days.
    Target = 1 if cumulative log return over horizon > 0, else 0.
    
    Rows where we cannot compute a full forward-looking horizon are dropped.
    """
    data = data.sort_values(["ticker", "date"]).reset_index(drop=True)
    
    # Compute the forward log return for each ticker
    data["log_return"] = data.groupby("ticker")["log_return_lag1"].shift(-1)
    
    # Compute the cumulative return over the horizon
    # This requires looking ahead `horizon_days` rows within each ticker group
    data[f"target_{horizon_days}d"] = None
    
    for ticker in data.ticker.unique():
        mask = data.ticker == ticker
        ticker_idx = data[mask].index.tolist()
        
        for i, idx in enumerate(ticker_idx):
            # Check if we can look ahead `horizon_days` observations
            if i + horizon_days < len(ticker_idx):
                # Get the next `horizon_days` log returns
                future_returns = data.loc[ticker_idx[i+1:i+1+horizon_days], "log_return"].values
                cumulative_return = future_returns.sum()
                data.loc[idx, f"target_{horizon_days}d"] = 1 if cumulative_return > 0 else 0
    
    # Drop rows where we couldn't compute the forward-looking target
    data = data.dropna(subset=[f"target_{horizon_days}d"]).copy()
    data[f"target_{horizon_days}d"] = data[f"target_{horizon_days}d"].astype(int)
    
    # Drop the temporary log_return column and the old target, then rename the new target
    data = data.drop(columns=["log_return", "target"], errors="ignore")
    data = data.rename(columns={f"target_{horizon_days}d": "target"})
    data = data.reset_index(drop=True)
    
    return data

def print_section(title):
    """Print a formatted section header."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")

def main():
    print_section("MULTI-DAY HORIZON TARGET PREPARATION")
    print("Purpose: Create alternative targets for 3-day and 5-day prediction horizons")
    print("Rationale: Longer horizons may provide stronger/more stable signal\n")
    
    # Load data
    data = pd.read_csv(INPUT, parse_dates=["date"])
    original_len = len(data)
    
    print(f"Input Dataset:")
    print(f"  Original rows: {len(data):,}")
    print(f"  Date range: {data.date.min().date()} to {data.date.max().date()}")
    print(f"  Tickers: {sorted(data.ticker.unique())}")
    print(f"  Target distribution (1-day): {(data['target']==1).sum()} up, {(data['target']==0).sum()} down")
    print()
    
    # Create 3-day horizon
    print("Creating 3-day forward-looking target...")
    data_3d = create_multiday_targets(data.copy(), horizon_days=3, horizon_name="3-day")
    rows_dropped_3d = original_len - len(data_3d)
    up_count_3d = int((data_3d['target']==1).sum())
    down_count_3d = int((data_3d['target']==0).sum())
    print(f"  Rows dropped (insufficient forward data): {rows_dropped_3d:,}")
    print(f"  Final rows: {len(data_3d):,}")
    print(f"  Target distribution (3-day): {up_count_3d} up, {down_count_3d} down")
    print(f"  Up probability: {(data_3d['target']==1).sum() / len(data_3d):.4f}\n")
    
    # Save 3-day
    data_3d.to_csv(OUTPUT_3D, index=False)
    print(f"✓ Saved to {OUTPUT_3D.relative_to(ROOT)}\n")
    
    # Create 5-day horizon
    print("Creating 5-day forward-looking target...")
    data_5d = create_multiday_targets(data.copy(), horizon_days=5, horizon_name="5-day")
    rows_dropped_5d = original_len - len(data_5d)
    up_count_5d = int((data_5d['target']==1).sum())
    down_count_5d = int((data_5d['target']==0).sum())
    print(f"  Rows dropped (insufficient forward data): {rows_dropped_5d:,}")
    print(f"  Final rows: {len(data_5d):,}")
    print(f"  Target distribution (5-day): {up_count_5d} up, {down_count_5d} down")
    print(f"  Up probability: {(data_5d['target']==1).sum() / len(data_5d):.4f}\n")
    
    # Save 5-day
    data_5d.to_csv(OUTPUT_5D, index=False)
    print(f"✓ Saved to {OUTPUT_5D.relative_to(ROOT)}\n")
    
    # Summary comparison
    print_section("SUMMARY: TARGET DISTRIBUTION COMPARISON")
    print(f"{'Horizon':<15} {'Total Rows':<15} {'Up (1)':<15} {'Down (0)':<15} {'Up %':<15}")
    print("-" * 75)
    count_1d_up = int((data['target']==1).sum())
    count_1d_down = int((data['target']==0).sum())
    count_3d_up = int((data_3d['target']==1).sum())
    count_3d_down = int((data_3d['target']==0).sum())
    count_5d_up = int((data_5d['target']==1).sum())
    count_5d_down = int((data_5d['target']==0).sum())
    prob_1d = count_1d_up / len(data)
    prob_3d = count_3d_up / len(data_3d)
    prob_5d = count_5d_up / len(data_5d)
    print(f"{'1-day':<15} {len(data):<15,} {count_1d_up:<15,} {count_1d_down:<15,} {prob_1d:<15.4f}")
    print(f"{'3-day':<15} {len(data_3d):<15,} {count_3d_up:<15,} {count_3d_down:<15,} {prob_3d:<15.4f}")
    print(f"{'5-day':<15} {len(data_5d):<15,} {count_5d_up:<15,} {count_5d_down:<15,} {prob_5d:<15.4f}")
    print()

if __name__ == "__main__":
    main()
