"""Runs a cargo command with its output going to a log file, and prints an aggregate.

Printed: the command's exit status, `test result:` totals summed over test binaries, the names
of failed tests, how many tests skipped themselves ("skipping:"), and for build errors the
`error[...]` headlines with their `-->` locations (no source lines, no test output). The full
log stays in the artifact. Exit status is the command's.

With --manifest, also writes the test executable and doc-test records used by the shard gate.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

RESULT = re.compile(r"test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out")
RUNNING = re.compile(r"^\s+Running (.+) \((.+)\)$")
DOC_TEST = re.compile(r"^\s+Doc-tests (\S+)$")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
FAILED = re.compile(r"^test (\S+) \.\.\. FAILED")
ERROR = re.compile(r"^error(\[E\d+\])?: ")
WARNING_LINE = re.compile(r"^warning: ")
LOCATION = re.compile(r"^\s*--> (\S+)")
DOTTED = re.compile(r"\d+(\.\d+)+")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    started = time.monotonic()
    with open(args.log, "ab") as log:
        log.write(("$ " + " ".join(command) + "\n").encode("utf-8"))
        log.flush()
        status = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT)
    seconds = round(time.monotonic() - started, 1)
    totals = {"passed": 0, "failed": 0, "ignored": 0, "binaries": 0}
    failed, errors, skipped, warnings = [], [], 0, 0
    linker = {}
    current_error = None
    runs = []
    # The test executable or doc-test crate being read, and the last `test result:` line seen
    # since its Running (or Doc-tests) line. A test that runs its own executable again in a
    # child process (store, pool, ingest_job, contextual-parse's lib) lets that child print its
    # own result line first; the executable's own summary is the last one before the next
    # Running or Doc-tests line or the end of the log. An executable that stops before its own
    # summary keeps a child's line (some tests filtered out) or none: never a complete run.
    current_run = None
    last_result = None

    def settle():
        if last_result is None:
            return
        result, passed, failures, ignored, _, filtered = last_result.groups()
        if current_run is not None:
            current_run[3:] = [result, passed, failures, ignored, filtered]
        totals["binaries"] += 1
        totals["passed"] += int(passed)
        totals["failed"] += int(failures)
        totals["ignored"] += int(ignored)

    with open(args.log, "r", encoding="utf-8", errors="replace") as log:
        for line in log:
            line = ANSI.sub("", line.rstrip("\n"))
            running = RUNNING.match(line)
            doc_test = DOC_TEST.match(line)
            if running or doc_test:
                settle()
                last_result = None
                if running:
                    exe = os.path.basename(running[2].strip('"'))
                    current_run = ["exec", exe, running[1]]
                else:
                    current_run = ["doc", doc_test[1], "doc-tests"]
                current_run.extend(["-"] * 5)
                runs.append(current_run)
            found = RESULT.match(line)
            if found:
                if current_run is None:
                    # A result line outside any executable's section stands alone.
                    last_result = found
                    settle()
                    last_result = None
                else:
                    last_result = found
                continue
            found = FAILED.match(line)
            if found:
                failed.append(found.group(1))
                continue
            if "skipping:" in line:
                skipped += 1
            if "ld: warning" in line or "LINK : warning" in line or "LNK4" in line:
                key = DOTTED.sub("#", line.strip())[:160]
                linker[key] = linker.get(key, 0) + 1
            if WARNING_LINE.match(line):
                warnings += 1
            if ERROR.match(line):
                current_error = line[:200]
                errors.append(current_error)
                continue
            found = LOCATION.match(line)
            if found and current_error is not None:
                errors[-1] = current_error + "  --> " + found.group(1)
                current_error = None
    settle()
    if args.manifest:
        with open(args.manifest, "w", encoding="utf-8") as manifest:
            manifest.writelines("\t".join(run) + "\n" for run in runs)
    summary = {
        "name": args.name,
        "command": " ".join(command),
        "status": status,
        "seconds": seconds,
        "tests": totals,
        "failed_tests": failed,
        "self_skipped": skipped,
        "errors": errors[:200],
        "warnings": warnings,
        "linker_warnings": linker,
    }
    existing = []
    if os.path.exists(args.summary):
        with open(args.summary, "r", encoding="utf-8") as handle:
            existing = json.load(handle)
    existing.append(summary)
    with open(args.summary, "w", encoding="utf-8") as handle:
        json.dump(existing, handle, indent=1)
    line = f"{args.name}: exit {status} in {seconds} s"
    if totals["binaries"]:
        line += (f"; tests passed {totals['passed']}, failed {totals['failed']}, ignored {totals['ignored']}"
                 f" over {totals['binaries']} test binaries; {skipped} self-skipped")
    if errors:
        line += f"; {len(errors)} errors"
    if linker:
        line += f"; {sum(linker.values())} linker warnings"
    print(line)
    for key in list(linker)[:5]:
        print("  " + key)
    for name in failed[:100]:
        print("  FAILED " + name)
    for error in errors[:40]:
        print("  " + error)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as handle:
            handle.write(line + "\n\n")
            if failed:
                handle.write("failed: " + ", ".join(f"`{n}`" for n in failed[:100]) + "\n\n")
    return status


if __name__ == "__main__":
    sys.exit(main())
