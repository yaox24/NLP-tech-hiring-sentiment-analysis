"""Generate a stratified sample of messages for gold-standard annotation."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
IN_CSV = ROOT / "data_processed" / "messages_filtered.csv"
OUT_CSV = ROOT / "data_processed" / "annotation_sample.csv"


def main():
    parser = argparse.ArgumentParser(description="Stratified sample for annotation.")
    parser.add_argument("--n", type=int, default=250, help="Total sample size (default: 250)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    if not IN_CSV.exists():
        sys.exit(f"ERROR: {IN_CSV} not found. Run preprocess.py first.")

    np.random.seed(args.seed)

    df = pd.read_csv(IN_CSV, parse_dates=["timestamp"])
    print(f"Loaded {len(df):,} filtered messages")

    df["year_quarter"] = df["timestamp"].dt.to_period("Q").astype(str)

    strata_counts = df["year_quarter"].value_counts().sort_index()
    total = strata_counts.sum()
    target_n = args.n

    alloc = (strata_counts / total * target_n).apply(np.floor).astype(int)
    alloc = alloc.clip(lower=1)

    remainder = target_n - alloc.sum()
    if remainder > 0:
        fracs = (strata_counts / total * target_n) - alloc
        top_strata = fracs.nlargest(remainder).index
        alloc[top_strata] += 1

    while alloc.sum() > target_n:
        smallest = alloc[alloc > 1].idxmin()
        alloc[smallest] -= 1

    print(f"\nSampling {target_n} messages across {len(strata_counts)} year-quarters:")

    samples = []
    for yq, n_sample in alloc.items():
        stratum = df[df["year_quarter"] == yq]
        n_actual = min(n_sample, len(stratum))
        sample = stratum.sample(n=n_actual, random_state=args.seed)
        samples.append(sample)
        print(f"  {yq}: {n_actual} / {len(stratum):,} available")

    result = pd.concat(samples, ignore_index=True)
    result = result.sort_values("timestamp").reset_index(drop=True)

    out = pd.DataFrame({
        "id": range(1, len(result) + 1),
        "timestamp": result["timestamp"],
        "channel": result["channel"],
        "text": result["text"],
        "label": "",  # Blank for annotators to fill
    })

    out.to_csv(OUT_CSV, index=False)

    print(f"\nSaved {len(out)} messages to {OUT_CSV}")
    print("Annotation labels: positive, neutral, negative")
    print("Assign ~83 messages per annotator (3 annotators).")


if __name__ == "__main__":
    main()
