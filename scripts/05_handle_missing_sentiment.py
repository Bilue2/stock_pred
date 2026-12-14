"""Apply the project's selected no-news-flag treatment to missing sentiment."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/interim/merged/modeling_dataset.csv"
OUTPUT = ROOT / "data/processed/modeling_with_flag.csv"

def main():
    df = pd.read_csv(INPUT, parse_dates=["date"])
    sentiment = [c for c in df if ("sentiment" in c or "ratio" in c) and c != "news_date"]
    df["no_news_flag"] = df["avg_sentiment"].isna().astype(int)
    df[sentiment] = df[sentiment].fillna(0)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(df):,} rows to {OUTPUT.relative_to(ROOT)}")

if __name__ == "__main__": main()
