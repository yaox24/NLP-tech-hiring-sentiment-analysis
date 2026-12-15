"""Lead/lag cross-correlation between sentiment and tech layoff events."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).parent.parent
VADER_CSV = ROOT / "data_processed" / "messages_vader.csv"
ROBERTA_CSV = ROOT / "data_processed" / "messages_roberta.csv"
FIGURES_DIR = ROOT / "results" / "figures"
TABLES_DIR = ROOT / "results" / "tables"

# Monthly estimated layoff counts in thousands (from Layoffs.fyi)
LAYOFF_EVENTS = {
    "2020-03": 20, "2020-04": 15, "2020-05": 10, "2020-06": 8,
    "2020-07": 5, "2020-08": 5, "2020-09": 3, "2020-10": 3,
    "2020-11": 3, "2020-12": 2,
    "2021-01": 2, "2021-02": 2, "2021-03": 1, "2021-04": 1,
    "2021-05": 1, "2021-06": 1, "2021-07": 1, "2021-08": 1,
    "2021-09": 1, "2021-10": 1, "2021-11": 1, "2021-12": 1,
    "2022-01": 3, "2022-02": 5, "2022-03": 5, "2022-04": 8,
    "2022-05": 15, "2022-06": 18, "2022-07": 15, "2022-08": 12,
    "2022-09": 10, "2022-10": 12, "2022-11": 55, "2022-12": 18,
    "2023-01": 85, "2023-02": 40, "2023-03": 35, "2023-04": 20,
    "2023-05": 15, "2023-06": 12, "2023-07": 10, "2023-08": 8,
    "2023-09": 8, "2023-10": 6, "2023-11": 5, "2023-12": 5,
    "2024-01": 30, "2024-02": 15, "2024-03": 10, "2024-04": 8,
    "2024-05": 6, "2024-06": 5, "2024-07": 5, "2024-08": 4,
    "2024-09": 4, "2024-10": 3, "2024-11": 3, "2024-12": 3,
    "2025-01": 5, "2025-02": 4, "2025-03": 3, "2025-04": 3,
    "2025-05": 2, "2025-06": 2, "2025-07": 2, "2025-08": 2,
    "2025-09": 2, "2025-10": 2, "2025-11": 2, "2025-12": 2,
}

MAX_LAG = 6  # months


def build_layoff_series() -> pd.Series:
    """Convert the LAYOFF_EVENTS dict into a pandas Series indexed by month."""
    idx = pd.PeriodIndex(list(LAYOFF_EVENTS.keys()), freq="M")
    return pd.Series(list(LAYOFF_EVENTS.values()), index=idx, name="layoffs_k")


def compute_monthly_sentiment(df: pd.DataFrame, score_col: str) -> pd.Series:
    """Average sentiment score per month."""
    df = df.copy()
    df["month"] = df["timestamp"].dt.to_period("M")
    monthly = df.groupby("month")[score_col].mean()
    return monthly


def cross_correlate(sentiment: pd.Series, layoffs: pd.Series,
                    max_lag: int = MAX_LAG) -> pd.DataFrame:
    """Cross-correlation at lags from -max_lag to +max_lag.
    Negative lag = sentiment leads layoffs, positive = sentiment follows."""
    common = sentiment.index.intersection(layoffs.index)
    s = sentiment.reindex(common).dropna()
    l = layoffs.reindex(common).dropna()
    common = s.index.intersection(l.index)
    s = s.reindex(common)
    l = l.reindex(common)

    results = []
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            s_shifted = s.iloc[:lag] if lag != 0 else s
            l_shifted = l.iloc[-lag:]
        elif lag > 0:
            s_shifted = s.iloc[lag:]
            l_shifted = l.iloc[:-lag]
        else:
            s_shifted = s
            l_shifted = l

        if len(s_shifted) < 5:
            continue

        r, p = stats.pearsonr(s_shifted.values, l_shifted.values)
        results.append({
            "lag_months": lag,
            "pearson_r": r,
            "p_value": p,
            "n_months": len(s_shifted),
            "interpretation": "sentiment leads" if lag < 0 else (
                "contemporaneous" if lag == 0 else "sentiment lags"),
        })

    return pd.DataFrame(results)


def plot_lag_analysis(vader_lags: pd.DataFrame, roberta_lags: pd.DataFrame,
                      out_path: Path):
    """Bar chart of cross-correlation at each lag."""
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(vader_lags["lag_months"] - 0.2, vader_lags["pearson_r"],
           width=0.35, label="VADER", color="#2196F3", alpha=0.8)

    if roberta_lags is not None:
        ax.bar(roberta_lags["lag_months"] + 0.2, roberta_lags["pearson_r"],
               width=0.35, label="RoBERTa", color="#FF5722", alpha=0.8)

    ax.axhline(y=0, color="gray", linewidth=0.5, linestyle="--")
    ax.axvline(x=0, color="gray", linewidth=0.5, linestyle=":")

    ax.axvspan(-MAX_LAG - 0.5, -0.5, alpha=0.05, color="green",
               label="Sentiment leads (predictive)")
    ax.axvspan(0.5, MAX_LAG + 0.5, alpha=0.05, color="red",
               label="Sentiment lags (reactive)")

    ax.set_xlabel("Lag (months)")
    ax.set_ylabel("Pearson r (sentiment vs. layoff intensity)")
    ax.set_title("Lead/Lag Cross-Correlation: Sentiment vs. Tech Layoffs")
    ax.set_xticks(range(-MAX_LAG, MAX_LAG + 1))
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    if not VADER_CSV.exists():
        sys.exit(f"ERROR: {VADER_CSV} not found. Run vader_sentiment.py first.")

    layoffs = build_layoff_series()
    print(f"Layoff series: {len(layoffs)} months ({layoffs.index.min()} to {layoffs.index.max()})")

    vader = pd.read_csv(VADER_CSV, parse_dates=["timestamp"])
    vader_monthly = compute_monthly_sentiment(vader, "vader_compound")
    print(f"VADER monthly: {len(vader_monthly)} months")

    vader_lags = cross_correlate(vader_monthly, layoffs)
    print(f"\nVADER cross-correlation with layoffs:")
    for _, row in vader_lags.iterrows():
        sig = "*" if row["p_value"] < 0.05 else ""
        print(f"  Lag {row['lag_months']:+d}: r={row['pearson_r']:.3f} "
              f"(p={row['p_value']:.3f}){sig}")

    peak = vader_lags.loc[vader_lags["pearson_r"].abs().idxmax()]
    print(f"\n  Peak |r| at lag={int(peak['lag_months']):+d} months "
          f"(r={peak['pearson_r']:.3f}, {peak['interpretation']})")

    roberta_lags = None
    if ROBERTA_CSV.exists():
        roberta = pd.read_csv(ROBERTA_CSV, parse_dates=["timestamp"])
        roberta_score = roberta.copy()
        roberta_score["roberta_sentiment"] = roberta_score["roberta_pos"] - roberta_score["roberta_neg"]
        roberta_monthly = compute_monthly_sentiment(roberta_score, "roberta_sentiment")
        print(f"\nRoBERTa monthly: {len(roberta_monthly)} months")

        roberta_lags = cross_correlate(roberta_monthly, layoffs)
        print(f"\nRoBERTa cross-correlation with layoffs:")
        for _, row in roberta_lags.iterrows():
            sig = "*" if row["p_value"] < 0.05 else ""
            print(f"  Lag {row['lag_months']:+d}: r={row['pearson_r']:.3f} "
                  f"(p={row['p_value']:.3f}){sig}")

        peak_r = roberta_lags.loc[roberta_lags["pearson_r"].abs().idxmax()]
        print(f"\n  Peak |r| at lag={int(peak_r['lag_months']):+d} months "
              f"(r={peak_r['pearson_r']:.3f}, {peak_r['interpretation']})")

    all_lags = vader_lags.copy()
    all_lags["model"] = "VADER"
    if roberta_lags is not None:
        r_lags = roberta_lags.copy()
        r_lags["model"] = "RoBERTa"
        all_lags = pd.concat([all_lags, r_lags], ignore_index=True)

    lag_path = TABLES_DIR / "lag_correlation.csv"
    all_lags.to_csv(lag_path, index=False)
    print(f"\nSaved lag correlations to {lag_path}")

    plot_lag_analysis(vader_lags, roberta_lags,
                      FIGURES_DIR / "lag_correlation.png")


if __name__ == "__main__":
    main()
