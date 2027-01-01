"""usage: multi.py LANG OUT LIMIT. Wikipedia passages in one language with judged questions."""
import json, os, sys
import pandas as pd
lang, out, limit = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(out, exist_ok=True)
base = "https://huggingface.co/datasets/mteb/MIRACLRetrievalHardNegatives/resolve/main"
if lang in ("el", "ro", "tr"): base = "https://huggingface.co/datasets/mteb/XQuADRetrieval/resolve/main"; split = "validation"
else: split = "dev"
get = lambda part: pd.read_parquet(f"{base}/{lang}-{part}/{split}-00000-of-00001.parquet")
c, q, r = get("corpus"), get("queries"), get("qrels")
rel = {}
for a, b, s in zip(r["query-id"].astype(str), r["corpus-id"].astype(str), r["score"]): rel.setdefault(a, {})[b] = int(s)
judged = {d for v in rel.values() for d in v}; c["id"] = c["id"].astype(str)
keep = c["id"].isin(judged); rest = c[~keep]
c = pd.concat([c[keep], rest.sample(min(len(rest), max(0, limit - int(keep.sum()))), random_state=7)]).sample(frac=1, random_state=7)
json.dump(rel, open(f"{out}/qrels.json", "w"))
with open(f"{out}/corpus.jsonl", "w", encoding="utf-8") as f:
    for x in c.itertuples(): f.write(json.dumps({"id": x.id, "text": x.text, "title": getattr(x, "title", "") or ""}, ensure_ascii=False) + "\n")
with open(f"{out}/queries.jsonl", "w", encoding="utf-8") as f:
    for a, t in zip(q["id"].astype(str), q["text"]):
        if any(v > 0 for v in rel.get(a, {}).values()): f.write(json.dumps({"id": a, "text": t}, ensure_ascii=False) + "\n")
print(lang, len(c), "passages", int(keep.sum()), "judged")
