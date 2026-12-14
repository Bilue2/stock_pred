"""Aggregate the saved article-level sentiment data by ticker and day."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/raw/news/news_sentiment.csv"
OUTPUT = ROOT / "data/interim/sentiment/daily_sentiment.csv"

def main():
    df = pd.read_csv(INPUT)
    df["date"] = pd.to_datetime(df["published_at"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["date", "ticker"])
    for label in ("positive", "negative", "neutral"):
        df[f"{label}_count"] = (df["sentiment_label"] == label).astype(int)
    out = (df.groupby(["date", "ticker"], as_index=False)
        .agg(avg_sentiment=("sentiment_score", "mean"), median_sentiment=("sentiment_score", "median"),
             sentiment_std=("sentiment_score", "std"), positive_count=("positive_count", "sum"),
             negative_count=("negative_count", "sum"), neutral_count=("neutral_count", "sum"),
             article_count=("article_id", "count")))
    out["sentiment_std"] = out["sentiment_std"].fillna(0)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(out):,} rows to {OUTPUT.relative_to(ROOT)}")

if __name__ == "__main__": main()
