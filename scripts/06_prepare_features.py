"""Create modeling features and remove rows without the required history."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/modeling_with_flag.csv"
OUTPUT = ROOT / "data/processed/model_features.csv"

def main():
    df = pd.read_csv(INPUT, parse_dates=["date"]).sort_values(["ticker", "date"])
    grouped = df.groupby("ticker")["log_return"]
    df["log_return_lag1"] = grouped.shift(1)
    df["log_return_lag2"] = grouped.shift(2)
    df["return_mean_3"] = grouped.rolling(3).mean().reset_index(level=0, drop=True)
    df["return_vol_3"] = grouped.rolling(3).std().reset_index(level=0, drop=True)
    df["sentiment_extreme"] = ((df["avg_sentiment"] > .5) | (df["avg_sentiment"] < -.5)).astype(int)
    df["sent_x_vix"] = df["sentiment_momentum"] * df["VIX"]
    df["sent_x_return"] = df["sentiment_momentum"] * df["log_return"]
    df["SP500_return"] = df["SP500_log_return"]
    features = ["log_return_lag1", "log_return_lag2", "SP500_return", "VIX", "return_mean_3", "return_vol_3",
                "sentiment_momentum", "sentiment_vol_3", "sentiment_extreme", "sent_x_vix", "sent_x_return", "no_news_flag"]
    out = df[["date", "ticker", *features, "next_dir"]].rename(columns={"next_dir": "target"}).dropna()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(out):,} rows to {OUTPUT.relative_to(ROOT)}")

if __name__ == "__main__": main()
