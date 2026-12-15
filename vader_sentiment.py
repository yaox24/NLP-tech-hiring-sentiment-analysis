"""Run VADER sentiment analysis on all filtered messages."""

import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).parent.parent
IN_CSV = ROOT / "data_processed" / "messages_filtered.csv"
OUT_CSV = ROOT / "data_processed" / "messages_vader.csv"


def vader_label(compound: float) -> str:
    """Map compound score to positive/neutral/negative using +/-0.05 thresholds."""
    if compound >= 0.05:
        return "positive"
    elif compound <= -0.05:
        return "negative"
    else:
        return "neutral"


def main():
    if not IN_CSV.exists():
        sys.exit(f"ERROR: {IN_CSV} not found. Run preprocess.py first.")

    df = pd.read_csv(IN_CSV, parse_dates=["timestamp"])
    print(f"Loaded {len(df):,} messages")

    analyzer = SentimentIntensityAnalyzer()

    results = []
    for text in tqdm(df["text"], desc="VADER scoring"):
        scores = analyzer.polarity_scores(str(text))
        results.append(scores)

    scores_df = pd.DataFrame(results)
    df["vader_compound"] = scores_df["compound"]
    df["vader_pos"] = scores_df["pos"]
    df["vader_neu"] = scores_df["neu"]
    df["vader_neg"] = scores_df["neg"]
    df["vader_label"] = df["vader_compound"].apply(vader_label)

    df.to_csv(OUT_CSV, index=False)

    label_counts = df["vader_label"].value_counts()
    print(f"\nVADER label distribution:")
    for label, count in label_counts.items():
        print(f"  {label}: {count:,} ({count/len(df)*100:.1f}%)")
    print(f"Mean compound: {df['vader_compound'].mean():.4f}")
    print(f"Median compound: {df['vader_compound'].median():.4f}")
    print(f"\nSaved to {OUT_CSV}")


if __name__ == "__main__":
    main()
