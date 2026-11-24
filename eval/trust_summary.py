"""Summarise trust_eval JSON lines: counts only, never span text (the logs are public).
usage: python -I trust_summary.py OUTDIR  (reads OUTDIR/<mode>__<role>.jsonl)"""
import collections
import glob
import json
import os
import sys


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join(sys.argv[1], "*.jsonl"))):
        mode, role = os.path.basename(path)[:-6].split("__", 1)
        files = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        flagged = [f for f in files if f.get("hidden_count", 0) > 0]
        reasons = collections.Counter(h.get("reason", "?") for f in files for h in f.get("hidden", []))
        status = collections.Counter(f.get("status", "?") for f in files)
        fams = collections.Counter(os.path.basename(f["file"]).split("__", 1)[0] for f in flagged)
        secs = [f.get("seconds", 0.0) for f in files]
        rows.append((mode, role, len(files), len(flagged), sum(f.get("hidden_count", 0) for f in files),
                     dict(reasons), dict(status), dict(fams), sum(secs) / max(1, len(secs))))
    out = ["## Trust checks on CrackedPDFs (test split, 40 groups per family)", "",
           "| mode | role | files | files with hidden text flagged | spans | reasons | status | flagged by family | s/file |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append("| " + " | ".join([r[0], r[1], str(r[2]), f"{r[3]} ({r[3] / max(1, r[2]):.1%})", str(r[4]),
                                       json.dumps(r[5]), json.dumps(r[6]), json.dumps(r[7]), f"{r[8]:.2f}"]) + " |")
    text = "\n".join(out) + "\n"
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        open(summary, "a", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()
