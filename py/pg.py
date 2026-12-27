"""usage: pg.py DIR DIMS. The same vectors in Postgres: half precision in line, and 1-bit codes with a second look."""
import io, json, os, struct, sys, time
import numpy as np, psycopg
d, D = sys.argv[1], int(sys.argv[2]); v = np.memmap(f"{d}/v.f32", np.float32).reshape(-1, D); q = np.fromfile(f"{d}/q.f32", np.float32).reshape(-1, D); n = len(v)
def topk(x):
    s = np.concatenate([v[i:i + 50000] @ x for i in range(0, n, 50000)]); return set(np.argpartition(-s, 100)[:100].tolist())
truth = [topk(x) for x in q]
gold = [set(g) for g in json.load(open(f'{d}/gold.json'))] if os.path.exists(f'{d}/gold.json') else None
if gold: print(json.dumps({'test': 'pg', 'judged passages in the exact 100': round(float(np.mean([len(g & t) / len(g) for g, t in zip(gold, truth)])), 4)}))
c = psycopg.connect("host=localhost user=postgres password=x dbname=postgres", autocommit=True); e = c.execute
e("CREATE EXTENSION vector"); print(e("SELECT version(), extversion FROM pg_extension WHERE extname='vector'").fetchone())
e(f"CREATE TABLE h (id int, v halfvec({D}) NOT NULL)"); e("ALTER TABLE h ALTER v SET STORAGE PLAIN")
row = np.dtype([("n", ">i2"), ("l1", ">i4"), ("id", ">i4"), ("l2", ">i4"), ("dim", ">i2"), ("z", ">i2"), ("x", ">f2", D)]); t = time.time()
with c.cursor().copy("COPY h FROM STDIN BINARY") as cp:
    cp.write(b"PGCOPY\n\xff\r\n\0" + struct.pack(">ii", 0, 0))
    for i in range(0, n, 10000):
        p = v[i:i + 10000]; a = np.zeros(len(p), row); a["n"] = 2; a["l1"] = 4; a["id"] = np.arange(i, i + len(p)); a["l2"] = 4 + 2 * D; a["dim"] = D; a["x"] = p; cp.write(a.tobytes())
    cp.write(struct.pack(">h", -1))
load = time.time() - t; e(f"CREATE TABLE b AS SELECT id, binary_quantize(v)::bit({D}) AS b FROM h"); e("CREATE UNIQUE INDEX ON h (id)"); e("VACUUM ANALYZE h"); e("VACUUM ANALYZE b")
# as the passages are stored: full precision, out of line, with some text beside it
e(f"CREATE TABLE f AS SELECT id, repeat('some passage text ', 70) AS t, v::vector({D}) AS v FROM h"); e("CREATE UNIQUE INDEX ON f (id)"); e("VACUUM ANALYZE f")
size = {t: e(f"SELECT pg_table_size('{t}')").fetchone()[0] // 10**6 for t in "hbf"}; print(json.dumps({"test": "pg", "n": n, "dims": D, "load_s": round(load), "mb": size}))
lit = lambda x: "[" + ",".join(f"{y:.7g}" for y in x) + "]"
ways = {"half, <=> (our plan)": f"SELECT id FROM h ORDER BY v <=> %s::halfvec({D}) LIMIT 100", "half, <#> (lengths are 1)": f"SELECT id FROM h ORDER BY v <#> %s::halfvec({D}) LIMIT 100"}
for pool in (300, 1000, 3000): ways[f"1 bit, best {pool} scored again"] = f"WITH q AS MATERIALIZED (SELECT %s::halfvec({D}) AS v), c AS MATERIALIZED (SELECT id FROM b ORDER BY b <~> (SELECT binary_quantize(v)::bit({D}) FROM q) LIMIT {pool}) SELECT h.id FROM c JOIN h USING (id) ORDER BY h.v <#> (SELECT v FROM q) LIMIT 100"
for pool in (1000, 3000): ways[f"1 bit, best {pool} scored again from the full vectors"] = ways[f"1 bit, best {pool} scored again"].replace("SELECT h.id FROM c JOIN h USING (id) ORDER BY h.v <#> (SELECT v FROM q)", f"SELECT f.id FROM c JOIN f USING (id) ORDER BY f.v <#> (SELECT v::vector({D}) FROM q)")
for workers in (0, 3):
    e(f"SET max_parallel_workers_per_gather = {workers}"); e("SET min_parallel_table_scan_size = 0"); e("SET parallel_setup_cost = 0"); e("SET parallel_tuple_cost = 0")
    for name, sql in ways.items():
        ms = []; hit = 0; judged = []
        for r in range(2):
            for at, (x, t) in enumerate(zip(q, truth)):
                a = time.perf_counter(); got = [y[0] for y in e(sql, (lit(x),)).fetchall()]
                if r: ms.append((time.perf_counter() - a) * 1000); hit += len(t & set(got)); judged.append(len(gold[at] & set(got)) / len(gold[at]) if gold else 0)
        ms.sort(); print(json.dumps({"test": "pg", "n": n, "way": name, "processes": workers + 1, "ms": [round(ms[len(ms) // 2], 1), round(ms[int(len(ms) * .95)], 1)], "recall@100": round(hit / len(q) / 100, 4), "judged passages in the 100": round(float(np.mean(judged)), 4) if gold else None}), flush=True)
# ten searches at once
import threading
def many(sql, times):
    k = psycopg.connect("host=localhost user=postgres password=x dbname=postgres", autocommit=True); k.execute("SET max_parallel_workers_per_gather = 0")
    for x in q[:20]: a = time.perf_counter(); k.execute(sql, (lit(x),)).fetchall(); times.append((time.perf_counter() - a) * 1000)
for name in ("half, <=> (our plan)", "1 bit, best 1000 scored again", "1 bit, best 3000 scored again"):
    times = []; th = [threading.Thread(target=many, args=(ways[name], times)) for _ in range(10)]; [t.start() for t in th]; [t.join() for t in th]; times.sort()
    print(json.dumps({"test": "pg, 10 at once, one process each", "n": n, "way": name, "ms": [round(times[len(times) // 2], 1), round(times[int(len(times) * .95)], 1)]}), flush=True)
print("\n".join(r[0] for r in e("EXPLAIN (ANALYZE, BUFFERS) " + ways["half, <=> (our plan)"], (lit(q[0]),)).fetchall())[:1500])
