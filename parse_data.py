"""Parse DiscordChatExporter plaintext exports into a single messages.csv."""

import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data_processed"
OUT_CSV = OUT_DIR / "messages.csv"

SKIP_PATTERNS = ["process"]

# Matches DCE timestamp headers: [2024-05-02 1:19 AM] or [11/14/2020 11:45 PM]
# Also handles narrow no-break space (U+202F) before AM/PM
HEADER_RE = re.compile(
    r"^\[(\d[\d/\-]+\s+\d{1,2}:\d{2}\s*[AP]M)\]\s*(.+)$"
)

BLOCK_MARKERS = {"{Reactions}", "{Attachments}", "{Embed}"}
HEADER_LINE_RE = re.compile(r"^={5,}$")


def extract_channel_name(filename: str) -> str:
    """Extract channel name from DCE export filename."""
    stem = filename.replace(".txt", "")

    if "__" in stem:
        return stem.split("__")[0]

    m = re.search(r"- ([^-\[]+?)\s*\[\d+\]$", stem)
    if m:
        return m.group(1).strip()

    return stem


def parse_file(filepath: Path, channel: str) -> list[dict]:
    """Parse a single DCE plaintext file into message dicts."""
    messages = []
    current = None
    in_block = False
    reactions_lines = []

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            stripped = line.strip()

            if HEADER_LINE_RE.match(stripped):
                continue
            if stripped.startswith("Guild:") or stripped.startswith("Channel:") or stripped.startswith("Topic:"):
                continue

            m = HEADER_RE.match(stripped)
            if m:
                if current is not None:
                    if in_block and reactions_lines:
                        current["reactions"] = "; ".join(reactions_lines)
                    messages.append(current)

                ts_str = m.group(1)
                author = m.group(2).strip()
                author = re.sub(r"\s*\(pinned\)$", "", author)

                ts_normalized = re.sub(r"\s+", " ", ts_str).strip()
                ts = None
                for fmt in ("%Y-%m-%d %I:%M %p", "%m/%d/%Y %I:%M %p"):
                    try:
                        ts = datetime.strptime(ts_normalized, fmt)
                        break
                    except ValueError:
                        continue
                if ts is None:
                    continue  # skip unparseable lines

                current = {
                    "timestamp": ts,
                    "author": author,
                    "message": "",
                    "reactions": "",
                    "channel": channel,
                }
                in_block = False
                reactions_lines = []
                continue

            if stripped in BLOCK_MARKERS:
                if stripped == "{Reactions}":
                    reactions_lines = []
                    in_block = "reactions"
                else:
                    in_block = stripped
                continue

            if stripped == "" and in_block:
                if in_block == "reactions" and reactions_lines and current is not None:
                    current["reactions"] = "; ".join(reactions_lines)
                in_block = False
                continue

            if in_block:
                if in_block == "reactions" and stripped:
                    reactions_lines.append(stripped)
                continue

            if current is not None and stripped:
                if current["message"]:
                    current["message"] += " " + stripped
                else:
                    current["message"] = stripped

    if current is not None:
        if in_block == "reactions" and reactions_lines:
            current["reactions"] = "; ".join(reactions_lines)
        messages.append(current)

    return messages


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(RAW_DIR.glob("*.txt"))
    if not txt_files:
        sys.exit(f"ERROR: No .txt files found in {RAW_DIR}")

    all_messages = []
    skipped = []

    for fp in tqdm(txt_files, desc="Parsing files"):
        channel = extract_channel_name(fp.name)

        if any(p in channel.lower() for p in SKIP_PATTERNS):
            skipped.append(fp.name)
            continue

        msgs = parse_file(fp, channel)
        all_messages.extend(msgs)

    df = pd.DataFrame(all_messages)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    df.to_csv(OUT_CSV, index=False)

    print(f"\nParsed {len(df):,} messages from {len(txt_files) - len(skipped)} channels")
    print(f"Skipped {len(skipped)} process channels: {skipped}")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Channels: {sorted(df['channel'].unique())}")
    print(f"\nSaved to {OUT_CSV}")


if __name__ == "__main__":
    main()
