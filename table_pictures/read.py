"""Runs the measuring example over the documents of one job: python read.py <temp> <models>."""
import json
import os
import subprocess
import sys
from pathlib import Path

SIDE_BY_SIDE = 2


def main():
    temp, models = Path(sys.argv[1]), sys.argv[2]
    env = {**os.environ, **json.loads((temp / "env.json").read_text())}
    out = temp / "out"
    files = sorted(p for p in out.iterdir() if p.suffix in (".docx", ".pptx", ".html", ".png"))
    runs = []
    for at in range(SIDE_BY_SIDE):
        given = temp / f"files-{at}.txt"
        given.write_text("".join(f"{p.name}\t{p}\n" for p in files[at::SIDE_BY_SIDE]))
        runs.append(subprocess.Popen(
            [temp / "bin/picture_tables", models, temp / f"off-{at}.jsonl"], env=env, stdin=open(given),
            stdout=subprocess.PIPE, stderr=open(temp / f"err-{at}.log", "w"), text=True))
    said = [run.communicate()[0].strip().splitlines()[-1:] for run in runs]
    with open(out / "off.jsonl", "w") as together:
        for at in range(SIDE_BY_SIDE):
            part = temp / f"off-{at}.jsonl"
            together.write(part.read_text() if part.exists() else "")
    codes = [run.returncode for run in runs]
    print(len(files), "files;", said, "; exit codes", codes)
    sys.exit(any(codes))


if __name__ == "__main__":
    main()
