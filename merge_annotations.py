"""Merge individual annotator CSVs into a single gold standard with inter-annotator agreement."""

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).parent.parent
OUT_CSV = ROOT / "data_processed" / "annotation_gold.csv"

ANNOTATOR_FILES = [
    ("David", ROOT / "data_processed" / "annotate_david.csv"),
    ("Alexander", ROOT / "data_processed" / "annotate_alexander.csv"),
    ("Ziyao", ROOT / "data_processed" / "annotate_ziyao.csv"),
]

VALID_LABELS = {"positive", "neutral", "negative"}


def main():
    all_dfs = []

    for name, path in ANNOTATOR_FILES:
        if not path.exists():
            sys.exit(f"ERROR: {path} not found.")
        df = pd.read_csv(path)

        if "label" not in df.columns:
            sys.exit(f"ERROR: {path} missing 'label' column.")

            df["label"] = df["label"].astype(str).str.strip().str.lower()
        labeled = df[df["label"].isin(VALID_LABELS)]
        unlabeled = df[~df["label"].isin(VALID_LABELS)]

        if len(unlabeled) > 0:
            print(f"WARNING: {name} has {len(unlabeled)} unlabeled/invalid rows (skipped)")

        print(f"  {name}: {len(labeled)}/{len(df)} labeled")
        all_dfs.append(labeled)

    merged = pd.concat(all_dfs, ignore_index=True)
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    dup_texts = merged[merged.duplicated("text", keep=False)]
    if len(dup_texts) > 0:
        print(f"\n{len(dup_texts)} messages labeled by multiple annotators")
        grouped = dup_texts.groupby("text")["label"].apply(list)
        pairs = [(labels[i], labels[j])
                 for labels in grouped if len(labels) >= 2
                 for i in range(len(labels))
                 for j in range(i + 1, len(labels))]
        if pairs:
            a1, a2 = zip(*pairs)
            kappa = cohen_kappa_score(a1, a2)
            print(f"  Inter-annotator Cohen's kappa: {kappa:.3f}")

        def majority(labels):
            from collections import Counter
            c = Counter(labels)
            return c.most_common(1)[0][0]

        deduped = merged.groupby("text").agg({
            "id": "first",
            "timestamp": "first",
            "channel": "first",
            "label": lambda x: majority(x.tolist()),
        }).reset_index()
        merged = deduped

    out = merged[["id", "timestamp", "channel", "text", "label"]].copy()
    out = out.sort_values("timestamp").reset_index(drop=True)
    out["id"] = range(1, len(out) + 1)

    out.to_csv(OUT_CSV, index=False)

    print(f"\nGold standard: {len(out)} labeled messages")
    print(f"Label distribution:")
    for label, count in out["label"].value_counts().items():
        print(f"  {label}: {count} ({count/len(out)*100:.1f}%)")
    print(f"\nSaved to {OUT_CSV}")


if __name__ == "__main__":
    main()
