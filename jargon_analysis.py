"""Analyze model errors on messages containing community-specific jargon."""

import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent.parent
VADER_MATCHED = ROOT / "data_processed" / "gold_vader_matched.csv"
ROBERTA_MATCHED = ROOT / "data_processed" / "gold_roberta_matched.csv"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

JARGON = {
    "ghosted": "negative",
    "ghosting": "negative",
    "cooked": "negative",
    "tc": "ambiguous",
    "yoe": "neutral",
    "hc freeze": "negative",
    "hc frozen": "negative",
    "oa": "neutral",
    "ai pivot": "negative",
    "ai-pivot": "negative",
    "laid off": "negative",
    "layoff": "negative",
    "riff": "negative",
    "pip": "negative",
    "rejected": "negative",
    "reject": "negative",
    "offer": "positive",
    "accepted": "positive",
    "blessed": "positive",
    "sigma": "ambiguous",
    "grind": "ambiguous",
    "lc": "neutral",
    "leetcode": "neutral",
    "faang": "neutral",
    "maang": "neutral",
    "return offer": "positive",
    "no offer": "negative",
    "lowball": "negative",
    "renege": "ambiguous",
}


def find_jargon(text: str) -> list[str]:
    """Find all jargon terms in a message. Short terms use word-boundary matching
    to avoid false positives (e.g. 'oa' in 'road')."""
    text_lower = str(text).lower()
    found = []
    for term in JARGON:
        if " " not in term and len(term) <= 3:
            # Use word-boundary regex for short single-word terms
            if re.search(r"\b" + re.escape(term) + r"\b", text_lower):
                found.append(term)
        else:
            if term in text_lower:
                found.append(term)
    return found


def analyze_model(df: pd.DataFrame, pred_col: str, model_name: str) -> tuple[dict, pd.DataFrame]:
    """Compare error rates on jargon vs non-jargon messages for one model."""
    df = df.copy()
    df["is_correct"] = df["gold_label"] == df[pred_col]
    df["jargon_terms"] = df["text"].apply(find_jargon)
    df["has_jargon"] = df["jargon_terms"].apply(lambda x: len(x) > 0)

    jargon_msgs = df[df["has_jargon"]]
    no_jargon_msgs = df[~df["has_jargon"]]

    jargon_err = 1 - jargon_msgs["is_correct"].mean() if len(jargon_msgs) > 0 else 0
    no_jargon_err = 1 - no_jargon_msgs["is_correct"].mean() if len(no_jargon_msgs) > 0 else 0
    overall_err = 1 - df["is_correct"].mean()

    summary = {
        "model": model_name,
        "total_messages": len(df),
        "jargon_messages": len(jargon_msgs),
        "no_jargon_messages": len(no_jargon_msgs),
        "error_rate_overall": overall_err,
        "error_rate_jargon": jargon_err,
        "error_rate_no_jargon": no_jargon_err,
        "error_rate_difference_pp": (jargon_err - no_jargon_err) * 100,
    }

    print(f"\n{'='*50}")
    print(f"  {model_name} — Jargon Error Analysis")
    print(f"{'='*50}")
    print(f"  Total messages:      {len(df)}")
    print(f"  With jargon:         {len(jargon_msgs)} ({len(jargon_msgs)/len(df)*100:.1f}%)")
    print(f"  Without jargon:      {len(no_jargon_msgs)} ({len(no_jargon_msgs)/len(df)*100:.1f}%)")
    print(f"  Error rate (jargon): {jargon_err:.3f}")
    print(f"  Error rate (other):  {no_jargon_err:.3f}")
    print(f"  Difference:          {(jargon_err - no_jargon_err)*100:+.1f} pp")

    term_stats = []
    errors_df = df[~df["is_correct"]]
    for term in JARGON:
        if " " not in term and len(term) <= 3:
            pattern = r"\b" + re.escape(term) + r"\b"
            containing = df[df["text"].str.lower().str.contains(pattern, na=False, regex=True)]
        else:
            containing = df[df["text"].str.lower().str.contains(term, na=False, regex=False)]
        if len(containing) == 0:
            continue
        errors_with_term = containing[~containing["is_correct"]]
        term_stats.append({
            "term": term,
            "model": model_name,
            "occurrences": len(containing),
            "errors": len(errors_with_term),
            "error_rate": len(errors_with_term) / len(containing),
            "expected_sentiment": JARGON[term],
        })

    term_df = pd.DataFrame(term_stats)
    if not term_df.empty:
        term_df = term_df.sort_values("error_rate", ascending=False)
        print(f"\n  Top error-inducing jargon terms:")
        for _, row in term_df.head(5).iterrows():
            print(f"    '{row['term']}': {row['error_rate']:.0%} error rate "
                  f"({row['errors']}/{row['occurrences']})")

    return summary, term_df


def plot_error_rates(vader_summary: dict, roberta_summary: dict, out_path: Path):
    """Bar chart of error rates split by jargon presence."""
    fig, ax = plt.subplots(figsize=(8, 5))

    categories = ["With Jargon", "Without Jargon", "Overall"]
    vader_rates = [
        vader_summary["error_rate_jargon"],
        vader_summary["error_rate_no_jargon"],
        vader_summary["error_rate_overall"],
    ]
    roberta_rates = [
        roberta_summary["error_rate_jargon"],
        roberta_summary["error_rate_no_jargon"],
        roberta_summary["error_rate_overall"],
    ]

    x = range(len(categories))
    width = 0.35
    ax.bar([i - width/2 for i in x], vader_rates, width, label="VADER", color="#2196F3", alpha=0.8)
    ax.bar([i + width/2 for i in x], roberta_rates, width, label="RoBERTa", color="#FF5722", alpha=0.8)

    ax.set_ylabel("Error Rate")
    ax.set_title("Error Rates: Jargon vs. Non-Jargon Messages")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1)

    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_path}")


def main():
    for path, name in [(VADER_MATCHED, "gold_vader_matched.csv"),
                       (ROBERTA_MATCHED, "gold_roberta_matched.csv")]:
        if not path.exists():
            sys.exit(f"ERROR: {path} not found. Run evaluate.py first.")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    vader = pd.read_csv(VADER_MATCHED)
    roberta = pd.read_csv(ROBERTA_MATCHED)

    vader_summary, vader_terms = analyze_model(vader, "vader_label", "VADER")
    roberta_summary, roberta_terms = analyze_model(roberta, "roberta_label", "RoBERTa")

    summary_df = pd.DataFrame([vader_summary, roberta_summary])
    summary_path = TABLES_DIR / "jargon_error_analysis.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved error summary to {summary_path}")

    all_terms = pd.concat([vader_terms, roberta_terms], ignore_index=True)
    terms_path = TABLES_DIR / "top_jargon_errors.csv"
    all_terms.to_csv(terms_path, index=False)
    print(f"Saved per-term stats to {terms_path}")

    plot_error_rates(vader_summary, roberta_summary,
                     FIGURES_DIR / "jargon_error_rates.png")


if __name__ == "__main__":
    main()
