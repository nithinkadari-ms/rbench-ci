"""usage: wiki.py OUT N. N English Wikipedia passages."""
import json, os, sys
import pandas as pd
out, n = sys.argv[1], int(sys.argv[2]); os.makedirs(out, exist_ok=True)
c = pd.read_parquet("https://huggingface.co/datasets/mteb/MIRACLRetrieval/resolve/main/en-corpus/dev-00000-of-00028.parquet").iloc[:n]
with open(f"{out}/corpus.jsonl", "w", encoding="utf-8") as f:
    for i, t in enumerate(c["text"]): f.write(json.dumps({"id": i, "text": t}, ensure_ascii=False) + "\n")
