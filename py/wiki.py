"""usage: wiki.py OUT N JOIN. N passages, each JOIN neighbouring English Wikipedia ones."""
import json, os, sys
import pandas as pd
out, n, join = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); os.makedirs(out, exist_ok=True); i = 0; part = []
with open(f"{out}/corpus.jsonl", "w", encoding="utf-8") as f:
    for shard in range(3):
        if i >= n: break
        for t in pd.read_parquet(f"https://huggingface.co/datasets/mteb/MIRACLRetrieval/resolve/main/en-corpus/dev-{shard:05d}-of-00028.parquet", columns=["text"])["text"]:
            part.append(t)
            if len(part) == join:
                f.write(json.dumps({"id": i, "text": " ".join(part)}, ensure_ascii=False) + "\n"); part = []; i += 1
                if i >= n: break
