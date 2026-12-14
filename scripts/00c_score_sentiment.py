"""Stage 0c: score every article with FinBERT (ProsusAI/finbert).

Input : data/raw/news/source/tech_news_2021_2025.csv   (MarketAux articles)
Output: data/raw/news/news_sentiment.csv               (adds processed_text,
        sentiment_score, sentiment_label)

Text = "<headline>. <content>" after stripping HTML and normalising whitespace
(headline only when the content is empty), truncated to 512 tokens.
Score = +P(positive) / -P(negative) / 0 for the winning class neutral.
The model is downloaded from the public Hugging Face hub; no token is required.

Usage:  python scripts/00c_score_sentiment.py [--limit N] [--batch-size 32] [--check-text]
  --check-text  only rebuild processed_text and compare it with the saved file (fast, no model)
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/raw/news/source/tech_news_2021_2025.csv"
OUTPUT = ROOT / "data/raw/news/news_sentiment.csv"


def clean_text(text):
    from bs4 import BeautifulSoup
    if pd.isna(text):
        return ""
    text = BeautifulSoup(text, "html.parser").get_text()
    return re.sub(r"\s+", " ", text).strip()


def combine_text(row):
    headline, content = clean_text(row["headline"]), clean_text(row["content"])
    return f"{headline}. {content}" if content else headline


def score(texts, batch_size):
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    scores, labels = [], []
    for i in tqdm(range(0, len(texts), batch_size)):
        inputs = tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True,
                           truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=1).cpu().numpy()
        for neg, neu, pos in probs:  # FinBERT output order
            if pos > neg and pos > neu:
                labels.append("positive"); scores.append(float(pos))
            elif neg > pos and neg > neu:
                labels.append("negative"); scores.append(float(-neg))
            else:
                labels.append("neutral"); scores.append(0.0)
    return scores, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--check-text", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(INPUT)
    if args.limit:
        df = df.head(args.limit).copy()
    df["processed_text"] = df.apply(combine_text, axis=1)
    print(f"Articles: {len(df):,}")

    if args.check_text:
        saved = pd.read_csv(OUTPUT, usecols=["article_id", "processed_text"]).set_index("article_id")["processed_text"]
        ours = df.set_index("article_id")["processed_text"]
        common = ours.index.intersection(saved.index)
        same = (ours.loc[common].fillna("") == saved.loc[common].fillna("")).mean()
        print(f"processed_text identical to saved file for {same:.4%} of {len(common):,} articles")
        return

    df["sentiment_score"], df["sentiment_label"] = score(df["processed_text"].tolist(), args.batch_size)
    print(df["sentiment_label"].value_counts().to_string())
    out = OUTPUT if not args.limit else OUTPUT.with_name("news_sentiment_sample.csv")
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
