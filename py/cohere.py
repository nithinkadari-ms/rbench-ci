"""usage: cohere.py SET N OUT. Public embeddings (1,024 numbers) of a judged set with its real questions; the first N passages."""
import json, os, sys, urllib.request
import numpy as np, pyarrow.parquet as pq
name, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; os.makedirs(out, exist_ok=True)
base = f"https://huggingface.co/datasets/CohereLabs/beir-embed-english-v3/resolve/main/{name}"
get = lambda p: urllib.request.urlretrieve(f"{base}/{p}", "/tmp/x.parquet")[0]
unit = lambda c: (lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(c.flatten().to_numpy().astype(np.float32).reshape(-1, 1024))
ids = []
with open(f"{out}/v.f32", "wb") as f:
    for g in pq.ParquetFile(get("corpus/0000.parquet")).iter_batches(5000, columns=["_id", "emb"]):
        k = min(n - len(ids), g.num_rows); unit(g.column("emb"))[:k].tofile(f); ids += g.column("_id").to_pylist()[:k]
        if len(ids) >= n: break
place = {d: i for i, d in enumerate(ids)}; rel = {}
r = pq.read_table(get("qrels/test.parquet")).to_pydict()
for q, d, s in zip(r["query_id"], r["corpus_id"], r["score"]):
    if s > 0 and d in place: rel.setdefault(q, []).append(place[d])
t = pq.read_table(get("queries/test.parquet")); q = t.column("_id").to_pylist(); v = unit(t.column("emb").combine_chunks())
keep = [i for i, x in enumerate(q) if x in rel][:200]; v[keep].tofile(f"{out}/q.f32"); json.dump([rel[q[i]] for i in keep], open(f"{out}/gold.json", "w"))
print(json.dumps({"test": "embeddings", "set": name, "passages": len(ids), "questions": len(keep)}))
