"""Run twitter-roberta-base-sentiment on filtered messages."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).parent.parent
IN_CSV = ROOT / "data_processed" / "messages_filtered.csv"
OUT_CSV = ROOT / "data_processed" / "messages_roberta.csv"

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment"
LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}
MAX_LENGTH = 512


def predict_batch(texts: list[str], tokenizer, model, device: str) -> list[dict]:
    """Run RoBERTa inference on a batch and return label + probabilities."""
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**encoded)

    probs = torch.nn.functional.softmax(outputs.logits, dim=-1).cpu().numpy()

    results = []
    for p in probs:
        label_idx = int(np.argmax(p))
        results.append({
            "roberta_label": LABEL_MAP[label_idx],
            "roberta_neg": float(p[0]),
            "roberta_neu": float(p[1]),
            "roberta_pos": float(p[2]),
        })
    return results


def stratified_sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Sample n messages, stratified by month to preserve temporal distribution."""
    df = df.copy()
    df["_month"] = df["timestamp"].dt.to_period("M")
    counts = df["_month"].value_counts()
    total = counts.sum()

    samples = []
    for month, count in counts.items():
        k = max(1, int(round(count / total * n)))
        stratum = df[df["_month"] == month]
        k = min(k, len(stratum))
        samples.append(stratum.sample(n=k, random_state=seed))

    result = pd.concat(samples).drop(columns=["_month"])
    if len(result) > n:
        result = result.sample(n=n, random_state=seed)
    return result.sort_values("timestamp").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto",
                        help="Device: auto, cpu, cuda, mps")
    parser.add_argument("--sample", type=int, default=0,
                        help="Stratified sample size (0 = use all messages)")
    args = parser.parse_args()

    if not IN_CSV.exists():
        sys.exit(f"ERROR: {IN_CSV} not found. Run preprocess.py first.")

    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device

    print(f"Using device: {device}")
    print(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    df = pd.read_csv(IN_CSV, parse_dates=["timestamp"])
    print(f"Loaded {len(df):,} messages")

    if args.sample > 0 and args.sample < len(df):
        print(f"Stratified sampling {args.sample:,} messages (by month)...")
        df = stratified_sample(df, args.sample)
        print(f"  Sampled {len(df):,} messages")

    texts = df["text"].fillna("").tolist()
    all_results = []

    for i in tqdm(range(0, len(texts), args.batch_size), desc="RoBERTa inference"):
        batch = texts[i : i + args.batch_size]
        results = predict_batch(batch, tokenizer, model, device)
        all_results.extend(results)

    results_df = pd.DataFrame(all_results)
    for col in results_df.columns:
        df[col] = results_df[col].values

    df.to_csv(OUT_CSV, index=False)

    label_counts = df["roberta_label"].value_counts()
    print(f"\nRoBERTa label distribution:")
    for label, count in label_counts.items():
        print(f"  {label}: {count:,} ({count/len(df)*100:.1f}%)")
    print(f"\nSaved to {OUT_CSV}")


if __name__ == "__main__":
    main()
