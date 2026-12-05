#!/usr/bin/env python3
"""Show progress of RUNNING Slurm overpass jobs from logs/*.out tqdm lines.

Usage (on ALAN, from repo root):
  python scripts/analysis/job_progress.py
  python scripts/analysis/job_progress.py --watch 30
"""
from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"

# infer gemma3:1b [few_shot]:  99%|...| 993/1000 [
TQDM_RE = re.compile(
    r"infer\s+(?P<model>[^\s\[]+)\s+\[(?P<method>[^\]]+)\]:\s*"
    r"(?P<pct>\d+)%\|[^|]*\|\s*(?P<done>\d+)/(?P<total>\d+)"
)


def squeue_running() -> list[tuple[str, str, str]]:
    """Return [(jobid, partition, jobname), ...] for this user."""
    out = subprocess.check_output(
        ["squeue", "-u", subprocess.check_output(["whoami"], text=True).strip(),
         "-t", "RUNNING", "-h", "-o", "%i|%P|%j"],
        text=True,
    )
    rows = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        jobid, part, name = line.split("|", 2)
        rows.append((jobid, part, name))
    return rows


def latest_progress(jobid: str) -> dict | None:
    matches = sorted(LOGS.glob(f"*_{jobid}.out"))
    if not matches:
        return None
    path = matches[-1]
    last = None
    # Read from the end: last ~200KB is enough for recent tqdm lines
    data = path.read_bytes()
    text = data[-200_000:].decode("utf-8", errors="replace")
    for m in TQDM_RE.finditer(text):
        last = m.groupdict()
        last["log"] = path.name
    return last


def render(once: bool = True) -> None:
    jobs = squeue_running()
    if not jobs:
        print("No RUNNING jobs.")
        return
    print(f"{'JOBID':<12} {'PART':<8} {'DONE':>9} {'PCT':>5}  METHOD / MODEL")
    print("-" * 72)
    for jobid, part, name in jobs:
        prog = latest_progress(jobid)
        if not prog:
            print(f"{jobid:<12} {part:<8} {'?':>9} {'?':>5}  {name}  (no log / no tqdm yet)")
            continue
        done = f"{prog['done']}/{prog['total']}"
        print(
            f"{jobid:<12} {part:<8} {done:>9} {prog['pct']:>4}%  "
            f"{prog['method']} / {prog['model']}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--watch", type=int, metavar="SEC", help="refresh every SEC seconds")
    args = p.parse_args()
    if args.watch:
        while True:
            print("\033[2J\033[H", end="")  # clear screen
            print(time.strftime("%Y-%m-%d %H:%M:%S"))
            render()
            time.sleep(args.watch)
    else:
        render()


if __name__ == "__main__":
    main()
