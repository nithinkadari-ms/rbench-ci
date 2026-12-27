"""usage: dbp.py OUT N. N public 1,536-number embeddings of real texts, and 100 others as questions."""
import os, sys, urllib.request
import numpy as np, pyarrow.parquet as pq
out, n = sys.argv[1], int(sys.argv[2]); os.makedirs(out, exist_ok=True); have = 0; shard = 0; f = open(f"{out}/v.f32", "wb"); q = None
while have < n or q is None:
    p = f"train-{shard:05d}-of-00026.parquet"; shard += 1
    urllib.request.urlretrieve(f"https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M/resolve/main/data/{p}", "/tmp/s.parquet")
    for g in pq.ParquetFile("/tmp/s.parquet").iter_batches(5000, columns=["text-embedding-3-large-1536-embedding"]):
        x = g.column(0).flatten().to_numpy().astype(np.float32).reshape(-1, 1536); x /= np.linalg.norm(x, axis=1, keepdims=True)
        if q is None: q = x[:100]; q.tofile(f"{out}/q.f32"); x = x[100:]
        x = x[:n - have]; x.tofile(f); have += len(x)
        if have >= n: break
    os.remove("/tmp/s.parquet")
f.close(); print(have, "vectors")
