"""build.yml's "Drop half-built build-script outputs", portable (no GNU sed, Windows paths).

Removes build-script output folders a cancelled run left half-written (an `out` folder without
the `output` file), finished ones whose recorded link-search path is gone (ort-sys pointing at
a download outside the cache), with their fingerprints, and DuckDB source trees without their
`.complete` marker.
"""

import glob
import os
import re
import shutil
import sys

LINK_SEARCH = re.compile(r"^cargo::?rustc-link-search=(?:[a-z]*=)?(.+)$")


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "target"
    removed = 0
    for unit_dir in glob.glob(os.path.join(target, "*", "build", "*")):
        if not os.path.isdir(unit_dir):
            continue
        stale = None
        output = os.path.join(unit_dir, "output")
        if os.path.isdir(os.path.join(unit_dir, "out")) and not os.path.isfile(output):
            stale = "incomplete"
        elif os.path.isfile(output):
            with open(output, "r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    found = LINK_SEARCH.match(line.strip())
                    if found and not os.path.exists(found.group(1)):
                        stale = "missing link-search path"
        if stale:
            unit = os.path.basename(unit_dir)
            profile = os.path.dirname(os.path.dirname(unit_dir))
            print(f"removing {unit} ({stale})")
            shutil.rmtree(unit_dir, ignore_errors=True)
            shutil.rmtree(os.path.join(profile, ".fingerprint", unit), ignore_errors=True)
            removed += 1
    for source in glob.glob(os.path.join(target, "duckdb-sources", "*")):
        if os.path.isdir(source) and not os.path.isfile(os.path.join(source, ".complete")):
            print(f"removing incomplete {os.path.basename(source)}")
            shutil.rmtree(source, ignore_errors=True)
            removed += 1
    print(f"{removed} stale build outputs removed")


if __name__ == "__main__":
    main()
