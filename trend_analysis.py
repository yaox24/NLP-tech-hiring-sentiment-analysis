"""Plot monthly sentiment trends with key tech layoff events overlaid."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

ROOT = Path(__file__).parent.parent
VADER_CSV = ROOT / "data_processed" / "messages_vader.csv"
ROBERTA_CSV = ROOT / "data_processed" / "messages_roberta.csv"
FIGURES_DIR = ROOT / "results" / "figures"
TABLES_DIR = ROOT / "results" / "tables"

EVENTS = [
    ("2021-06-01", "Hot market peak"),
    ("2022-11-01", "Meta/Twitter layoffs"),
    ("2023-01-15", "Google/MSFT/Salesforce layoffs"),
    ("2023-06-01", "Hiring freeze continues"),
    ("2024-01-01", "Partial recovery begins"),
    ("2025-01-01", "Market stabilizing"),
]


def compute_monthly(df: pd.DataFrame, score_col: str, label_col: str) -> pd.DataFrame:
    """Aggregate sentiment scores to monthly means and label ratios."""
    df = df.copy()
    df["month"] = df["timestamp"].dt.to_period("M")

    monthly = df.groupby("month").agg(
        mean_score=(score_col, "mean"),
        pos_ratio=(label_col, lambda x: (x == "positive").mean()),
        neg_ratio=(label_col, lambda x: (x == "negative").mean()),
        neu_ratio=(label_col, lambda x: (x == "neutral").mean()),
        pos_neg_ratio=(label_col, lambda x: (
            (x == "positive").sum() / max((x == "negative").sum(), 1)
        )),
        count=(score_col, "count"),
    ).reset_index()

    monthly["month_dt"] = monthly["month"].dt.to_timestamp()
    return monthly


def plot_trend(vader_monthly, roberta_monthly, out_path: Path):
    """Two-panel plot: sentiment scores on top, message volume on bottom."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    ax1 = axes[0]
    ax1.plot(vader_monthly["month_dt"], vader_monthly["mean_score"],
             "o-", color="#2196F3", markersize=3, linewidth=1.5, label="VADER compound", alpha=0.8)

    if roberta_monthly is not None:
        roberta_score = roberta_monthly["pos_ratio"] - roberta_monthly["neg_ratio"]
        ax1.plot(roberta_monthly["month_dt"], roberta_score,
                 "s-", color="#FF5722", markersize=3, linewidth=1.5, label="RoBERTa (pos−neg)", alpha=0.8)

    ax1.axhline(y=0, color="gray", linewidth=0.5, linestyle="--")
    ax1.set_ylabel("Sentiment Score")
    ax1.set_title("Sentiment Trends in cscareers.dev Discord (2020–2026)")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.bar(vader_monthly["month_dt"], vader_monthly["count"],
            width=25, color="#2196F3", alpha=0.4, label="Messages/month")
    ax2.set_ylabel("Message Count")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    for ax in axes:
        for date_str, label in EVENTS:
            event_date = pd.Timestamp(date_str)
            ax.axvline(x=event_date, color="red", linewidth=0.8, linestyle=":", alpha=0.6)
            if ax == axes[0]:
                ax.text(event_date, ax.get_ylim()[1] * 0.95, f" {label}",
                        rotation=90, fontsize=7, color="red", alpha=0.8,
                        va="top", ha="left")

    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    if not VADER_CSV.exists():
        sys.exit(f"ERROR: {VADER_CSV} not found. Run vader_sentiment.py first.")

    vader = pd.read_csv(VADER_CSV, parse_dates=["timestamp"])
    print(f"Loaded {len(vader):,} VADER-scored messages")
    vader_monthly = compute_monthly(vader, "vader_compound", "vader_label")

    roberta_monthly = None
    if ROBERTA_CSV.exists():
        roberta = pd.read_csv(ROBERTA_CSV, parse_dates=["timestamp"])
        print(f"Loaded {len(roberta):,} RoBERTa-scored messages")
        roberta_monthly = compute_monthly(roberta, "roberta_pos", "roberta_label")

    vader_out = vader_monthly[["month", "mean_score", "pos_ratio", "neg_ratio",
                                "neu_ratio", "pos_neg_ratio", "count"]].copy()
    vader_out.columns = ["month", "vader_mean", "vader_pos_ratio", "vader_neg_ratio",
                          "vader_neu_ratio", "vader_pos_neg_ratio", "count"]

    if roberta_monthly is not None:
        roberta_out = roberta_monthly[["month", "mean_score", "pos_ratio",
                                        "neg_ratio", "pos_neg_ratio"]].copy()
        roberta_out.columns = ["month", "roberta_mean_pos", "roberta_pos_ratio",
                                "roberta_neg_ratio", "roberta_pos_neg_ratio"]
        merged = vader_out.merge(roberta_out, on="month", how="outer")
    else:
        merged = vader_out

    merged_path = TABLES_DIR / "monthly_sentiment.csv"
    merged.to_csv(merged_path, index=False)
    print(f"Saved monthly stats to {merged_path}")

    plot_trend(vader_monthly, roberta_monthly,
               FIGURES_DIR / "sentiment_trend.png")

    print(f"\nVADER monthly mean compound range: "
          f"{vader_monthly['mean_score'].min():.4f} to {vader_monthly['mean_score'].max():.4f}")
    if roberta_monthly is not None:
        rb_score = roberta_monthly["pos_ratio"] - roberta_monthly["neg_ratio"]
        print(f"RoBERTa monthly pos-neg range: {rb_score.min():.4f} to {rb_score.max():.4f}")


if __name__ == "__main__":
    main()
