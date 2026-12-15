"""Evaluate VADER and RoBERTa against gold-standard annotations."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).parent.parent
GOLD_CSV = ROOT / "data_processed" / "annotation_gold.csv"
VADER_CSV = ROOT / "data_processed" / "messages_vader.csv"
ROBERTA_CSV = ROOT / "data_processed" / "messages_roberta.csv"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

LABELS = ["negative", "neutral", "positive"]


def plot_confusion_matrix(cm, model_name: str, out_path: Path):
    """Save a confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS, rotation=45, ha="right")
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def evaluate_model(gold_labels, pred_labels, model_name: str) -> dict:
    """Compute accuracy, F1, kappa, confusion matrix for one model."""
    acc = accuracy_score(gold_labels, pred_labels)
    f1_macro = f1_score(gold_labels, pred_labels, labels=LABELS, average="macro")
    kappa = cohen_kappa_score(gold_labels, pred_labels)
    report = classification_report(gold_labels, pred_labels, labels=LABELS, output_dict=True)
    cm = confusion_matrix(gold_labels, pred_labels, labels=LABELS)

    print(f"\n{'='*50}")
    print(f"  {model_name}")
    print(f"{'='*50}")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Macro F1:  {f1_macro:.4f}")
    print(f"  Cohen kappa: {kappa:.4f}")
    print(f"\n  Per-class F1:")
    for label in LABELS:
        f1 = report[label]["f1-score"]
        prec = report[label]["precision"]
        rec = report[label]["recall"]
        print(f"    {label:10s}  P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}")
    print(f"\n  Confusion matrix:")
    print(f"  {'':12s} {'neg':>6s} {'neu':>6s} {'pos':>6s}")
    for i, label in enumerate(LABELS):
        print(f"  {label:12s} {cm[i,0]:6d} {cm[i,1]:6d} {cm[i,2]:6d}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = FIGURES_DIR / f"confusion_matrix_{model_name.lower().replace('-', '_')}.png"
    plot_confusion_matrix(cm, model_name, cm_path)

    return {
        "model": model_name,
        "accuracy": acc,
        "macro_f1": f1_macro,
        "cohen_kappa": kappa,
        "f1_negative": report["negative"]["f1-score"],
        "f1_neutral": report["neutral"]["f1-score"],
        "f1_positive": report["positive"]["f1-score"],
    }


def main():
    for path, name in [(GOLD_CSV, "annotation_gold.csv"),
                       (VADER_CSV, "messages_vader.csv"),
                       (ROBERTA_CSV, "messages_roberta.csv")]:
        if not path.exists():
            sys.exit(f"ERROR: {path} not found. Run the required pipeline steps first.")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    gold = pd.read_csv(GOLD_CSV)
    gold["label"] = gold["label"].str.strip().str.lower()

    vader = pd.read_csv(VADER_CSV, parse_dates=["timestamp"])
    roberta = pd.read_csv(ROBERTA_CSV, parse_dates=["timestamp"])

    gold_texts = set(gold["text"].values)

    vader_matched = vader[vader["text"].isin(gold_texts)].copy()
    roberta_matched = roberta[roberta["text"].isin(gold_texts)].copy()

    gold_lookup = gold.set_index("text")["label"].to_dict()
    vader_matched["gold_label"] = vader_matched["text"].map(gold_lookup)
    roberta_matched["gold_label"] = roberta_matched["text"].map(gold_lookup)

    vader_matched = vader_matched.dropna(subset=["gold_label"])
    roberta_matched = roberta_matched.dropna(subset=["gold_label"])

    print(f"Gold standard: {len(gold)} messages")
    print(f"Matched VADER:   {len(vader_matched)}")
    print(f"Matched RoBERTa: {len(roberta_matched)}")

    results = []

    # Majority baseline: always predict most common gold label
    gold_all = vader_matched["gold_label"].values
    majority_label = pd.Series(gold_all).value_counts().idxmax()
    majority_preds = np.full_like(gold_all, fill_value=majority_label)
    res_maj = evaluate_model(gold_all, majority_preds, "Majority")
    results.append(res_maj)

    # Random baseline: uniform random among 3 classes
    rng = np.random.RandomState(42)
    random_preds = rng.choice(LABELS, size=len(gold_all))
    res_rand = evaluate_model(gold_all, random_preds, "Random")
    results.append(res_rand)

    res_v = evaluate_model(
        vader_matched["gold_label"].values,
        vader_matched["vader_label"].values,
        "VADER",
    )
    results.append(res_v)

    res_r = evaluate_model(
        roberta_matched["gold_label"].values,
        roberta_matched["roberta_label"].values,
        "RoBERTa",
    )
    results.append(res_r)

    results_df = pd.DataFrame(results)
    out_path = TABLES_DIR / "evaluation_results.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")

    vader_matched.to_csv(ROOT / "data_processed" / "gold_vader_matched.csv", index=False)
    roberta_matched.to_csv(ROOT / "data_processed" / "gold_roberta_matched.csv", index=False)
    print("Saved matched predictions for jargon analysis.")


if __name__ == "__main__":
    main()
