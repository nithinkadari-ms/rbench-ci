"""Runs a Python test script with its output going to a log; prints where it stopped, not what.

On failure only the exception type and the innermost smoke*.py frame (line and function) are
printed; assertion texts can quote document content, so they stay in the encrypted log.
With --summary the result is appended to tests.json in run_tests.py's format.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

FRAME = re.compile(r'File "([^"]+)", line (\d+), in (\S+)')
KIND = re.compile(r"^(\w+(?:\.\w+)*(?:Error|Exception|Exit|Interrupt))\b", re.M)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--summary", help="tests.json to append a record to")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    started = time.monotonic()
    with open(args.log, "ab") as log:
        try:
            status = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            status = "timeout"
    seconds = round(time.monotonic() - started, 1)
    where = ""
    if status != 0:
        with open(args.log, "r", encoding="utf-8", errors="replace") as log:
            text = log.read()
        frames = [m for m in FRAME.finditer(text) if os.path.basename(m.group(1)).startswith("smoke")]
        if frames:
            last = frames[-1]
            where = f"{os.path.basename(last.group(1))}:{last.group(2)} in {last.group(3)}"
        kinds = KIND.findall(text)
        if kinds:
            where = (where + f" ({kinds[-1]})").strip()
    line = f"{args.name}: {'passed' if status == 0 else 'FAILED'} (exit {status}) in {seconds} s"
    if where:
        line += " at " + where
    print(line)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(line + "\n\n")
    if args.summary:
        records = []
        if os.path.exists(args.summary):
            with open(args.summary, "r", encoding="utf-8") as handle:
                records = json.load(handle)
        records.append({
            "name": args.name,
            "command": os.path.basename(command[-1]) if command else "",
            "status": status,
            "seconds": seconds,
            "tests": {"passed": int(status == 0), "failed": int(status != 0), "ignored": 0, "binaries": 0},
            "failed_tests": [where or "failed"] if status != 0 else [],
            "self_skipped": 0,
            "errors": [],
            "warnings": 0,
        })
        with open(args.summary, "w", encoding="utf-8") as handle:
            json.dump(records, handle, indent=1)
    return 0 if status == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
