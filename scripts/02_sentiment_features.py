"""Create sentiment features from daily aggregates.

Every feature on row d uses news up to and including news day d. The one-step
lag that makes it usable for prediction is applied once, in step 04."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/interim/sentiment/daily_sentiment.csv"
OUTPUT = ROOT / "data/interim/sentiment/sentiment_features.csv"

def main():
    df = pd.read_csv(INPUT, parse_dates=["date"]).sort_values(["ticker", "date"])
    for label in ("positive", "negative", "neutral"):
        df[f"{label}_ratio"] = df[f"{label}_count"].div(df["article_count"]).fillna(0)
    group = df.groupby("ticker")["avg_sentiment"]
    df["sentiment_momentum"] = group.diff()
    for window in (3, 7):
        rolling = group.rolling(window)
        df[f"sentiment_ma_{window}"] = rolling.mean().reset_index(level=0, drop=True)
        df[f"sentiment_vol_{window}"] = rolling.std().reset_index(level=0, drop=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(df):,} rows to {OUTPUT.relative_to(ROOT)}")

if __name__ == "__main__": main()
