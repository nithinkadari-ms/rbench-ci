"""usage: prep_co.py PART OUT. Cohere's own published embed-english-v3 vectors (1,024 numbers) of the same MS MARCO passages and
questions as prep_ms.py: the same five sets. PART 9: questions, and two other subjects (finance answers, papers on Covid)."""
import json, os, sys, subprocess, time
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, "eval/kbm/py")
from prep_ms import N, SETS, UNIT, plan
B = "https://huggingface.co/datasets/CohereLabs/beir-embed-english-v3/resolve/main/"
part, out = int(sys.argv[1]), sys.argv[2]; os.makedirs(out, exist_ok=True)
def get(p): subprocess.run(["curl", "-sSL", "--fail", "--retry", "8", "--retry-all-errors", "-o", "x.parquet", B + p], check=True); return pq.ParquetFile("x.parquet")
def rows(f, size=20000):
    col = next(c for c in f.schema_arrow.names if c.startswith("emb"))
    for b in f.iter_batches(size, columns=["_id", col]):
        c = b.column(col); v = c.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(b), -1); yield b.column("_id").to_pylist(), v
def unit(v): n = np.linalg.norm(v, axis=1, keepdims=True); return v / n, float(abs(n - 1).max())
if part < 9:
    want = np.full(N, 255, np.uint8)
    for k, s in enumerate(plan()):
        for u in s: want[u * UNIT:(u + 1) * UNIT] = k
    files = [(open(f"{out}/ids{k}.u32", "wb"), open(f"{out}/v{k}.f32", "wb")) for k in range(SETS)]; kept = [0] * SETS; read = 0; off = 0; d = 0
    for ids, v in rows(get(f"msmarco/corpus/{part:04d}.parquet")):
        ids = np.array([int(x) for x in ids], np.uint32); v, o = unit(v); off = max(off, o); read += len(ids); d = v.shape[1]
        for k in range(SETS):
            m = want[ids] == k
            if m.any(): ids[m].tofile(files[k][0]); v[m].tofile(files[k][1]); kept[k] += int(m.sum())
    print(json.dumps({"part": part, "read": read, "kept": kept, "numbers": d, "length_off_by_at_most": round(off, 4)}))
else:
    n = 0
    with open(f"{out}/q.ids", "w") as f, open(f"{out}/q.f32", "wb") as g:
        for ids, v in rows(get("msmarco/queries/dev.parquet")): v, _ = unit(v); f.write("\n".join(ids) + "\n"); v.tofile(g); n += len(ids)
    print(json.dumps({"questions": n}))
    for s in ("fiqa", "trec-covid"):
        n = 0
        with open(f"{out}/{s}.f32", "wb") as g:
            for ids, v in rows(get(f"{s}/corpus/0000.parquet")): v, _ = unit(v); v.tofile(g); n += len(ids)
        print(json.dumps({s: n}))
