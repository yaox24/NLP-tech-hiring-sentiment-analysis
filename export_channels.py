"""Export Discord channels in parallel using DiscordChatExporter CLI."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).parent.parent
DCE = ROOT / "DiscordChatExporter.Cli.win-x64" / "DiscordChatExporter.Cli.exe"
CHANNELS_JSON = ROOT / "data" / "channels.json"
RAW_DIR = ROOT / "data" / "raw"

DEFAULT_SKIP_PATTERNS = [
    "process",
    "bot",
    "commands",
    "announcements",
    "rules",
    "welcome",
]

TARGET_HINTS = [
    "layoff",
    "offer",
    "debate",
    "job",
    "rant",
    "discuss",
    "general",
    "career",
    "interview",
    "salary",
    "compensation",
    "tc",
    "hiring",
]

print_lock = Lock()


def log(msg: str) -> None:
    with print_lock:
        print(msg, flush=True)



@dataclass
class ExportJob:
    channel_id: str
    channel_name: str
    output_path: Path


@dataclass
class ExportResult:
    job: ExportJob
    success: bool
    duration: float
    error: str = ""
    stdout: str = ""


def load_token() -> str:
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


def load_channels_from_json(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Run fetch_channels.py first.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_jobs(channels: list[dict], out_dir: Path) -> list[ExportJob]:
    """Build export jobs for channels marked export=True."""
    jobs = []
    for ch in channels:
        if not ch.get("export", True):
            continue
        safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in ch["name"])
        out_path = out_dir / f"{safe_name}__{ch['id']}.txt"
        jobs.append(ExportJob(
            channel_id=ch["id"],
            channel_name=ch["name"],
            output_path=out_path,
        ))
    return jobs


def run_export(job: ExportJob, token: str, after: str = "", before: str = "") -> ExportResult:
    """Run DCE export for a single channel."""
    cmd = [
        str(DCE),
        "export",
        "--channel", job.channel_id,
        "--token", token,
        "--format", "PlainText",
        "--output", str(job.output_path),
        "--include-threads", "None",
        "--utc",
        "--markdown", "false",
    ]
    if after:
        cmd += ["--after", after]
    if before:
        cmd += ["--before", before]

    log(f"  [START] {job.channel_name} [{job.channel_id}]")
    t0 = time.monotonic()

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    duration = time.monotonic() - t0

    if result.returncode == 0:
        log(f"  [DONE ] {job.channel_name} — {duration:.1f}s → {job.output_path.name}")
        return ExportResult(job=job, success=True, duration=duration, stdout=result.stdout)
    else:
        err = (result.stderr or result.stdout or "unknown error").strip()[:300]
        log(f"  [FAIL ] {job.channel_name} — {err}")
        return ExportResult(job=job, success=False, duration=duration, error=err)


def run_parallel(jobs: list[ExportJob], token: str, workers: int,
                 after: str = "", before: str = "") -> list[ExportResult]:
    """Export all jobs in parallel."""
    results = []
    log(f"\nExporting {len(jobs)} channels with {workers} workers...\n")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(run_export, job, token, after, before): job
            for job in jobs
        }
        for future in as_completed(futures):
            results.append(future.result())

    return results


def print_summary(results: list[ExportResult]) -> None:
    ok = [r for r in results if r.success]
    fail = [r for r in results if not r.success]
    total_time = sum(r.duration for r in results)

    print(f"\nExport summary: {len(ok)} succeeded, {len(fail)} failed, {total_time:.1f}s total")
    if fail:
        print("Failures:")
        for r in fail:
            print(f"  {r.job.channel_name}: {r.error}")


def main():
    parser = argparse.ArgumentParser(description="Parallel Discord channel export via DCE.")
    parser.add_argument("--guild", help="Guild ID — use with channels.json")
    parser.add_argument("--channels", nargs="+", metavar="ID",
                        help="Explicit channel IDs (overrides channels.json)")
    parser.add_argument("--channels-json", default=str(CHANNELS_JSON),
                        help=f"Path to channels.json (default: {CHANNELS_JSON})")
    parser.add_argument("--out", default=str(RAW_DIR),
                        help=f"Output directory for exports (default: {RAW_DIR})")
    parser.add_argument("--workers", type=int, default=3,
                        help="Number of parallel export workers (default: 3)")
    parser.add_argument("--after", default="",
                        help="Only messages after this date (YYYY-MM-DD) or message ID")
    parser.add_argument("--before", default="",
                        help="Only messages before this date (YYYY-MM-DD) or message ID")
    parser.add_argument("--skip", nargs="*", default=DEFAULT_SKIP_PATTERNS,
                        help="Channel name substrings to skip")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would be exported without exporting")
    args = parser.parse_args()

    token = load_token()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.channels:
        channels = [{"id": cid, "name": cid, "export": True} for cid in args.channels]
    else:
        all_channels = load_channels_from_json(Path(args.channels_json))
        # Apply skip patterns on top of whatever export=false is already in JSON
        channels = []
        for ch in all_channels:
            if not ch.get("export", True):
                continue
            name_lower = ch["name"].lower()
            if any(p in name_lower for p in (args.skip or [])):
                log(f"  [SKIP] {ch['name']} (matches skip pattern)")
                continue
            channels.append(ch)

    jobs = build_jobs(channels, out_dir)

    if not jobs:
        sys.exit("No channels to export. Check channels.json or --channels flag.")

    print(f"\nChannels queued for export ({len(jobs)}):")
    for j in jobs:
        status = "(exists)" if j.output_path.exists() else ""
        print(f"  [{j.channel_id}] {j.channel_name}  {status}")

    if args.dry_run:
        print("\nDry run — exiting without exporting.")
        return

    results = run_parallel(jobs, token, workers=args.workers,
                           after=args.after, before=args.before)
    print_summary(results)


if __name__ == "__main__":
    main()
