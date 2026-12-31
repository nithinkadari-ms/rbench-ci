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
    # Questions never used so far: 7,000 of the training part whose judged passage lies in one of the five sets.
    sets = plan(); home = {}
    for k, u5 in enumerate(sets):
        for u in u5: home[int(u)] = k
    get("msmarco/qrels/train.parquet"); t = pq.read_table("x.parquet"); names = t.column_names; qc = next(c for c in names if "query" in c); pc = next(c for c in names if "corpus" in c or "doc" in c); gold = {}
    for a, b in zip(t.column(qc).to_pylist(), t.column(pc).to_pylist()):
        if int(b) // UNIT in home: gold.setdefault(str(a), []).append(int(b))
    old = set(open(f"{out}/q.ids").read().split()); pick = sorted(set(gold) - old); pick = {pick[i] for i in np.random.default_rng(20261231).permutation(len(pick))[:7000]}
    f = get("msmarco/queries/train.parquet"); emb = next(c for c in f.schema_arrow.names if c.startswith("emb")); n = 0
    with open(f"{out}/train.jsonl", "w", encoding="utf-8") as j, open(f"{out}/train.f32", "wb") as g:
        for b in f.iter_batches(20000, columns=["_id", "text", emb]):
            ids = [str(x) for x in b.column("_id").to_pylist()]; keep = [i for i, x in enumerate(ids) if x in pick]
            if not keep: continue
            c = b.column(emb); v = c.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(b), -1)[keep]; v, _ = unit(v); v.tofile(g); text = b.column("text").to_pylist()
            for i in keep: j.write(json.dumps({"id": ids[i], "text": text[i], "gold": sorted(gold[ids[i]])}, ensure_ascii=False) + "\n"); n += 1
    print(json.dumps({"never_used": n, "to_choose_from": len(set(gold) - old)}))
    for s in ("fiqa", "trec-covid"):
        n = 0
        with open(f"{out}/{s}.f32", "wb") as g:
            for ids, v in rows(get(f"{s}/corpus/0000.parquet")): v, _ = unit(v); v.tofile(g); n += len(ids)
        print(json.dumps({s: n}))
