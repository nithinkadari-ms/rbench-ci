"""Assemble a frozen, verified question suite from earlier build artifacts.

usage: python -I assemble_suite.py SELECTION.json OUT_DIR DATA_DIR [DATA_DIR ...]

SELECTION.json (decrypted; never logged) holds the suite's questions and chats exactly as
verified, and the SHA-256 of every file. Each file is taken from the first DATA_DIR (decrypted
evid-data of the runs listed in the selection, in that order) that has it at the same relative
path with the same hash; a missing file or a hash mismatch fails the job, so the assembled
suite is byte for byte the one that was verified. Prints counts only (logs may be public).
"""

import hashlib
import json
import os
import shutil
import sys
from collections import Counter


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    selection, out, data_dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
    with open(selection, encoding="utf-8") as f:
        sel = json.load(f)
    os.makedirs(out, exist_ok=True)
    missing, mismatched = [], 0
    for rel, want in sel["hashes"].items():
        found = None
        for d in data_dirs:
            p = os.path.join(d, rel)
            if os.path.isfile(p):
                if sha(p) == want:
                    found = p
                    break
                mismatched += 1
        if not found:
            missing.append(rel)
            continue
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(found, dst)
    if missing:
        print(f"FAILED: {len(missing)} of {len(sel['hashes'])} files missing or changed")
        sys.exit(1)
    with open(os.path.join(out, "questions.jsonl"), "w", encoding="utf-8") as f:
        for q in sel["questions"]:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "chats.jsonl"), "w", encoding="utf-8") as f:
        for c in sel["chats"]:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    types = Counter(q["type"] for q in sel["questions"])
    split = Counter(q.get("split") for q in sel["questions"])
    meta = {"stage": sel.get("name", "frozen-suite"), "failed_sources": [],
            "datasets": [], "counts": {"questions": len(sel["questions"])}}
    with open(os.path.join(out, "datasets.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    print("suite", sel.get("name"), "questions", len(sel["questions"]), "chats", len(sel["chats"]),
          "files", len(sel["hashes"]), "hash mismatches skipped", mismatched)
    print("split", dict(split))
    print("per type", dict(sorted(types.items())))


if __name__ == "__main__":
    main()
