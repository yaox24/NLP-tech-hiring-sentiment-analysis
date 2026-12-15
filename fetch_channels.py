"""List all channels in a Discord guild using DiscordChatExporter and save to channels.json."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
DCE = ROOT / "DiscordChatExporter.Cli.win-x64" / "DiscordChatExporter.Cli.exe"
OUT_JSON = ROOT / "data" / "channels.json"

DEFAULT_SKIP = [
    "process",
    "bot",
    "commands",
    "announcements",
    "rules",
    "welcome",
    "voice",
]


def load_token() -> str:
    """Load DISCORD_TOKEN from .env file or environment variable."""
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("DISCORD_TOKEN=") and not line.startswith("#"):
                token = line.split("=", 1)[1].strip().strip('"').strip("'")
                if token and token != "your_discord_token_here":
                    return token
    token = os.environ.get("DISCORD_TOKEN", "")
    if not token:
        sys.exit("ERROR: DISCORD_TOKEN not set in .env or environment.")
    return token


def run_dce_channels(guild_id: str, token: str, include_threads: bool = False) -> str:
    """Run the DCE channels command and return stdout."""
    cmd = [
        str(DCE),
        "channels",
        "--guild", guild_id,
        "--token", token,
        "--include-vc", "false",
    ]
    if include_threads:
        cmd += ["--include-threads", "All"]

    print(f"Running: {' '.join(cmd[:4])} --token [REDACTED] ...")
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")

    if result.returncode != 0:
        print("DCE stderr:", result.stderr[:500], file=sys.stderr)
        sys.exit(f"DCE exited with code {result.returncode}")

    return result.stdout


def parse_channels(raw: str) -> list[dict]:
    """Parse DCE channels output into a list of dicts with id, name, category."""
    ansi = re.compile(r"\x1b\[[0-9;]*[mGKHF]")
    clean = ansi.sub("", raw)

    channels = []
    line_re = re.compile(r"(\d{17,19})\s*\|\s*(.+)")

    for line in clean.splitlines():
        line = line.strip()
        m = line_re.match(line)
        if not m:
            continue
        channel_id = m.group(1)
        full_name = m.group(2).strip()

        if " / " in full_name:
            parts = full_name.split(" / ", 1)
            category = parts[0].strip()
            name = parts[1].strip()
        else:
            category = ""
            name = full_name

        category = re.sub(r"^[^\w]+", "", category).strip()

        if name:
            channels.append({
                "id": channel_id,
                "name": name,
                "category": category,
                "export": True,
            })

    return channels


def flag_defaults(channels: list[dict], skip_patterns: list[str]) -> None:
    """Set export=False on channels matching skip patterns."""
    for ch in channels:
        name_lower = ch["name"].lower()
        if any(p in name_lower for p in skip_patterns):
            ch["export"] = False
            ch["skip_reason"] = next(p for p in skip_patterns if p in name_lower)


def main():
    parser = argparse.ArgumentParser(description="List Discord guild channels via DCE.")
    parser.add_argument("--guild", required=True, help="Discord guild (server) ID")
    parser.add_argument("--include-threads", action="store_true",
                        help="Also list active threads")
    parser.add_argument("--no-defaults", action="store_true",
                        help="Don't auto-skip process/bot/etc. channels")
    parser.add_argument("--out", default=str(OUT_JSON),
                        help="Output JSON path (default: data/channels.json)")
    args = parser.parse_args()

    token = load_token()
    raw = run_dce_channels(args.guild, token, args.include_threads)

    print("\n--- Raw DCE output ---")
    print(raw)
    print("----------------------\n")

    channels = parse_channels(raw)

    if not channels:
        print("WARNING: Could not parse any channels from DCE output.")
        print("Saving raw output to data/channels_raw.txt for manual inspection.")
        raw_out = Path(args.out).parent / "channels_raw.txt"
        raw_out.write_text(raw, encoding="utf-8")
        return

    skip_patterns = [] if args.no_defaults else DEFAULT_SKIP
    flag_defaults(channels, skip_patterns)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(channels, indent=2, ensure_ascii=False), encoding="utf-8")

    enabled = [c for c in channels if c["export"]]
    skipped = [c for c in channels if not c["export"]]

    print(f"Found {len(channels)} channels.")
    print(f"  Will export ({len(enabled)}):")
    for c in enabled:
        print(f"    [{c['id']}] {c['name']}  ({c.get('type', '')})")
    if skipped:
        print(f"  Skipped ({len(skipped)}):")
        for c in skipped:
            print(f"    [{c['id']}] {c['name']}  (reason: {c.get('skip_reason', 'pattern')})")

    print(f"\nSaved to {out_path}")
    print("Edit export=false/true in that file, then run export_channels.py.")


if __name__ == "__main__":
    main()
