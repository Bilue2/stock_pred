"""Merge market and lagged sentiment features without look-ahead leakage."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MARKET = ROOT / "data/interim/market/financial_long.csv"
SENTIMENT = ROOT / "data/interim/sentiment/sentiment_features.csv"
OUTPUT = ROOT / "data/interim/merged/modeling_dataset.csv"

MAX_GAP_DAYS = 5  # a news day older than this is treated as "no recent news"


def main():
    """For trading day t use the aggregate of the most recent news day strictly before t.

    Weekend/holiday news is therefore carried to the next trading day, and a
    stock-day only counts as "no news" when no article appeared in the previous
    MAX_GAP_DAYS calendar days. Nothing from day t itself is used.
    """
    market = pd.read_csv(MARKET, parse_dates=["date"]).sort_values("date")
    sentiment = pd.read_csv(SENTIMENT, parse_dates=["date"])
    # Article timestamps are UTC; market dates are calendar dates.
    sentiment["date"] = sentiment["date"].dt.tz_localize(None)
    sentiment["news_date"] = sentiment["date"]
    out = pd.merge_asof(market, sentiment.sort_values("date"), on="date", by="ticker",
                        direction="backward", allow_exact_matches=False,
                        tolerance=pd.Timedelta(days=MAX_GAP_DAYS))
    out = out.sort_values(["ticker", "date"])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(out):,} rows to {OUTPUT.relative_to(ROOT)}")
    print(f"Stock-days with a news day in the previous {MAX_GAP_DAYS} calendar days: "
          f"{out.news_date.notna().mean():.1%}")
    assert (out.news_date.dropna() < out.date[out.news_date.notna()]).all(), "look-ahead in sentiment merge"


if __name__ == "__main__": main()
