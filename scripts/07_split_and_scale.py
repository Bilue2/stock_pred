"""Chronologically split and standardize features using training data only."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/model_features.csv"
TRAIN = ROOT / "data/processed/train.csv"
TEST = ROOT / "data/processed/test.csv"
SPLIT_DATE = pd.Timestamp("2024-12-01")

def main():
    data = pd.read_csv(INPUT, parse_dates=["date"])
    train, test = data[data.date < SPLIT_DATE].copy(), data[data.date >= SPLIT_DATE].copy()
    train.to_csv(TRAIN, index=False); test.to_csv(TEST, index=False)
    print(f"Wrote {len(train):,} training and {len(test):,} test rows")

if __name__ == "__main__": main()
