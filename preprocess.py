"""Clean messages.csv and produce a filtered dataset for sentiment analysis."""

import re
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
IN_CSV = ROOT / "data_processed" / "messages.csv"
OUT_CSV = ROOT / "data_processed" / "messages_filtered.csv"

BOT_RE = re.compile(r"^cscareers\.dev#\d{4}$", re.IGNORECASE)
DISCORD_EMOJI_RE = re.compile(r"<a?:\w+:\d+>")
URL_RE = re.compile(r"https?://\S+")
TIMESTAMP_LEFTOVER_RE = re.compile(r"\[\d{4}-\d{2}-\d{2} \d{1,2}:\d{2} [AP]M\]")

MIN_TOKENS = 10


def clean_text(text: str) -> str:
    """Strip emojis, URLs, leftover timestamps, and collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = DISCORD_EMOJI_RE.sub("", text)
    text = URL_RE.sub("", text)
    text = TIMESTAMP_LEFTOVER_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_bots_and_triggers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove bot messages + the preceding trigger message, and ! commands."""
    is_bot = df["author"].apply(lambda a: bool(BOT_RE.match(str(a))))
    is_command = df["message"].apply(lambda m: str(m).strip().startswith("!") if pd.notna(m) else False)

    drop_idx = set()

    bot_indices = df.index[is_bot].tolist()
    for idx in bot_indices:
        drop_idx.add(idx)
        pos = df.index.get_loc(idx)
        if pos > 0:
            drop_idx.add(df.index[pos - 1])

    drop_idx.update(df.index[is_command].tolist())

    return df.drop(index=drop_idx).reset_index(drop=True)


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop messages with same author + text within 60 seconds."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    drop_idx = set()

    grouped = df.groupby(["author", "text"])
    for _, group in grouped:
        if len(group) <= 1:
            continue
        times = group["timestamp"].values
        indices = group.index.values
        for i in range(1, len(times)):
            delta = (times[i] - times[i - 1]) / pd.Timedelta(seconds=1)
            if abs(delta) <= 60:
                drop_idx.add(indices[i])

    return df.drop(index=drop_idx).reset_index(drop=True)


def main():
    if not IN_CSV.exists():
        sys.exit(f"ERROR: {IN_CSV} not found. Run parse_data.py first.")

    print("Loading messages.csv...")
    df = pd.read_csv(IN_CSV, parse_dates=["timestamp"])
    print(f"  Loaded {len(df):,} messages")

    print("Removing bot messages and triggers...")
    n_before = len(df)
    df = remove_bots_and_triggers(df)
    print(f"  Removed {n_before - len(df):,} bot/trigger messages -> {len(df):,} remaining")

    print("Cleaning text...")
    tqdm.pandas(desc="Cleaning")
    df["text"] = df["message"].progress_apply(clean_text)

    print("Applying minimum token filter (>=10 tokens)...")
    df["token_count"] = df["text"].apply(lambda t: len(t.split()))
    n_before = len(df)
    df = df[df["token_count"] >= MIN_TOKENS].reset_index(drop=True)
    print(f"  Removed {n_before - len(df):,} short messages -> {len(df):,} remaining")

    print("Deduplicating...")
    n_before = len(df)
    df = deduplicate(df)
    print(f"  Removed {n_before - len(df):,} duplicates -> {len(df):,} remaining")

    out = df[["timestamp", "channel", "text"]].copy()
    out = out.sort_values("timestamp").reset_index(drop=True)

    out.to_csv(OUT_CSV, index=False)

    print(f"\nFinal: {len(out):,} filtered messages")
    print(f"Date range: {out['timestamp'].min()} to {out['timestamp'].max()}")
    print(f"Messages per channel:")
    for ch, count in out["channel"].value_counts().items():
        print(f"  {ch}: {count:,}")
    print(f"\nSaved to {OUT_CSV}")


if __name__ == "__main__":
    main()
