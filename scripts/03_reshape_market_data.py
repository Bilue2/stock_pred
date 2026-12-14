"""Turn the saved wide market dataset into one ticker-date record per row."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/raw/market/financial_wide.csv"
OUTPUT = ROOT / "data/interim/market/financial_long.csv"

def main():
    wide = pd.read_csv(INPUT, parse_dates=["Date"])
    rows = []
    for ticker in ("META", "NVDA", "INTC"):
        rows.append(pd.DataFrame({"date": wide["Date"], "ticker": ticker,
            "adj_close": wide[f"{ticker}_Close"], "log_return": wide[f"{ticker}_Close_LogReturn"],
            "next_dir": wide[f"{ticker}_Close_LogReturn_NextDayDir"], "volume": wide[f"{ticker}_Volume"],
            "SP500": wide["SP500_Close"], "SP500_log_return": wide["SP500_Close_LogReturn"], "VIX": wide["VIX_Close"]}))
    out = pd.concat(rows, ignore_index=True).sort_values(["ticker", "date"])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(out):,} rows to {OUTPUT.relative_to(ROOT)}")

if __name__ == "__main__": main()
