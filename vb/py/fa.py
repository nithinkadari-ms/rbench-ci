"""FAISS through its own Python wheel. fa.py build CFG SET [HELD] | run CFG SETS JSON | life CFG JSON QUESTIONS | writer CFG | after CFG
JSON: {"k":100,"nprobe":..,"ef":..,"factor":..,"look":0}. Factory strings are given as CFG with "," written "_"."""
import json, os, sys, time, threading, struct
from concurrent.futures import ThreadPoolExecutor
import numpy as np, faiss
D, ROWS, PER = 1536, 600000, 60
N = int(os.environ.get("VB_ROWS", ROWS)); os.makedirs("out", exist_ok=True); os.makedirs("ix", exist_ok=True)
DEPTHS = [100, 150, 200, 250, 300, 400, 500, 700, 1000, 1500, 2000, 3000]


def say(**v):
    line = json.dumps(v); print(line, flush=True); open("out/results.jsonl", "a").write(line + "\n")


def memory():
    t = dict(l.split(":", 1) for l in open("/proc/self/status")); g = lambda k: int(t[k].split()[0]) // 1024
    return {"peak_mb": g("VmHWM"), "now_mb": g("VmRSS"), "own_mb": g("RssAnon"), "files_mb": g("RssFile")}


def vectors(k): return np.memmap(f"set{k}/v.f32", np.float32, "r").reshape(-1, D)[:N]


def asked(sets):
    q = np.concatenate([np.fromfile(f"give/set{k}/q.f32", np.float32).reshape(-1, D) for k in range(5)]); ids, home, judged, truth = [], [], [], []
    for l in open("give/truth.jsonl"):
        x = json.loads(l); ids.append(x["id"]); home.append(x["home"]); judged.append([p[0] * ROWS + p[1] for p in x["judged"]]); truth.append([p[0] * ROWS + p[1] for p in x["best_100"]])
    p = "truth0.u32" if sets == 1 else "truth5.u32"
    if os.path.exists(p): truth = np.fromfile(p, np.uint32).reshape(-1, 100).tolist()
    else: assert sets == 5
    return q, ids, home, judged, truth


def path(cfg, k): return f"ix/fa-{cfg}-{k}.faiss"


def make(cfg):
    if cfg == "signs": return faiss.IndexBinaryFlat(D)
    metric = faiss.METRIC_L2 if cfg.endswith("@L2") else faiss.METRIC_INNER_PRODUCT; ix = faiss.index_factory(D, cfg.removesuffix("@L2").replace("_", ","), metric); base = faiss.downcast_index(ix.index) if isinstance(ix, faiss.IndexPreTransform) else ix
    if isinstance(base, faiss.IndexHNSW): base.hnsw.efConstruction = int(os.environ.get("VB_EFC", 200))
    return ix


def bits(v): return np.packbits(np.asarray(v) > 0, axis=1)


def params(ix, how):
    base = faiss.downcast_index(ix.index) if isinstance(ix, faiss.IndexPreTransform) else ix; p = None
    sel = how.get("sel")
    if isinstance(base, faiss.IndexHNSW): p = faiss.SearchParametersHNSW(efSearch=how["ef"], **({"sel": sel} if sel else {}))
    elif isinstance(base, (faiss.IndexIVFRaBitQ,)): p = faiss.IVFRaBitQSearchParameters(); p.nprobe = how["nprobe"]; p.qb = how.get("qb", 8)
    elif isinstance(base, (faiss.IndexIVF, faiss.IndexIVFFastScan)): p = faiss.SearchParametersIVF(nprobe=how["nprobe"])
    if p is None and sel: p = faiss.SearchParameters(sel=sel)
    if p is not None and sel and not isinstance(base, faiss.IndexHNSW): p.sel = sel
    if isinstance(ix, faiss.IndexPreTransform) and p is not None: p = faiss.SearchParametersPreTransform(index_params=p)
    return p


def set_up(ix, how):
    base = faiss.downcast_index(ix.index) if isinstance(ix, faiss.IndexPreTransform) else ix
    if hasattr(base, "qb") and "qb" in how: base.qb = how["qb"]


def file_ids():
    """The same file ids as vb::file_id, as text."""
    M = (1 << 64) - 1
    def mix(z): z = (z + 0x9E3779B97F4A7C15) & M; z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M; z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M; return z ^ (z >> 31)
    import uuid
    return np.array([[str(uuid.UUID(int=(mix(k << 32 | f) << 64) | mix((k << 32 | f) ^ 0xABCDEF0123456789))) for f in range(ROWS // PER)] for k in range(5)], object)


class Look:
    def __init__(self):
        import psycopg, queue
        from pgvector.psycopg import register_vector
        self.ids = file_ids(); self.q = queue.Queue()
        for _ in range(4): c = psycopg.connect("host=localhost user=postgres password=x", autocommit=True, prepare_threshold=0); register_vector(c); self.q.put(c)
    def best(self, v, ids, k=100):
        ids = np.asarray(ids, np.int64); r = ids % ROWS; files = "{" + ",".join(self.ids[ids // ROWS, r // PER].tolist()) + "}"; ords = "{" + ",".join(map(str, (r % PER).tolist())) + "}"; c = self.q.get()
        try:
            rows = c.execute("""WITH c AS MATERIALIZED (SELECT * FROM unnest(%s::uuid[], %s::integer[]) AS t(file_id, ordinal))
              SELECT f.set_no, f.number, l.ordinal FROM c JOIN leaves l ON l.file_id = c.file_id AND l.version = 1 AND l.ordinal = c.ordinal JOIN files f ON f.id = l.file_id AND f.version = l.version WHERE f.status = 'ready'
              ORDER BY l.embedding <=> %s, l.file_id, l.ordinal LIMIT %s""", (files, ords, v, k), binary=True).fetchall()
        finally: self.q.put(c)
        return [a * ROWS + b * PER + o for a, b, o in rows]


def one(ix, how, p, v, k):
    if isinstance(ix, faiss.IndexBinary): d, i = ix.search(bits(v[None]), k); return d[0].astype(np.float32), i[0]
    d, i = ix.search(v[None], k, params=p) if p is not None else ix.search(v[None], k); d = d[0] if ix.metric_type == faiss.METRIC_L2 else -d[0]; return d, i[0]


def spread(ms): a = np.sort(ms); at = lambda p: round(float(a[round((len(a) - 1) * p)]), 2); return {"n": len(a), "p50": at(.5), "p95": at(.95), "max": at(1)}


def score(name, sets, found, A):
    _, ids, home, judged, truth = A; out = []; longest = max(map(len, found))
    for d in [x for x in DEPTHS if x <= max(longest, 100)]:
        share = []; exact = have = 0; lost = []
        for i, f in enumerate(found):
            got = set(f[:d]); share.append(sum(p in got for p in truth[i]) / len(truth[i]))
            if sets == 1 and home[i] != 0: continue
            j = [p for p in judged[i] if p in set(truth[i])]; h = sum(p in got for p in j); exact += len(j); have += h
            if h < len(j): lost.append(ids[i])
        s = np.array(share); out.append({"depth": d, "share": round(float(s.mean()), 5), "worst": float(s.min()), "under_90": int((s < .9).sum()), "complete": int((s == 1).sum()), "judged_exact": exact, "judged_lost": exact - have})
        if lost: open("out/lost.jsonl", "a").write(json.dumps({"name": name, "sets": sets, "depth": d, "questions": lost}) + "\n")
    say(step="accuracy", name=name, sets=sets, questions=len(found), at=out)


def measure(name, sets, search, A, opened):
    what = os.environ.get("VB_DO", "speed,accuracy"); q = A[0]; order = np.random.default_rng(7).permutation(len(q)); at = 0; secs = float(os.environ.get("VB_SECS", 20)); rest = memory()
    if "cold" in what:
        ms = []
        for i in range(50): t = time.perf_counter(); search(q[i * 7]); ms.append((time.perf_counter() - t) * 1e3)
        say(step="cold", name=name, sets=sets, open_ms=round(opened * 1e3), first_search_ms=round(ms[0]), first_50=spread(ms), memory=memory()); return
    if "speed" in what:
        lock = threading.Lock(); warm = min(200, len(q) // 20)
        with ThreadPoolExecutor(4, initializer=lambda: faiss.omp_set_num_threads(1)) as ex: list(ex.map(lambda i: search(q[i]), order[:warm]))
        at = warm
        for callers, most in ((1, 1200), (10, 2600), (25, 2900)):
            to = min(at + min(most, len(q) // 4), len(q)); pos = [at]; ms = []; start = time.perf_counter()
            def work():
                faiss.omp_set_num_threads(1); mine = []
                while time.perf_counter() - start < secs:
                    with lock:
                        i = pos[0]; pos[0] += 1
                    if i >= to: break
                    t = time.perf_counter(); search(q[order[i]]); mine.append((time.perf_counter() - t) * 1e3)
                with lock: ms.extend(mine)
            hands = [threading.Thread(target=work) for _ in range(callers)]; [h.start() for h in hands]; [h.join() for h in hands]; wall = time.perf_counter() - start; at = min(pos[0], to)
            say(step="speed", name=name, sets=sets, callers=callers, ms=spread(ms), per_second=round(len(ms) / wall, 1))
    if "accuracy" in what:
        n = min(int(os.environ.get("VB_ASK", len(q))), len(q)); t = time.time()
        with ThreadPoolExecutor(4, initializer=lambda: faiss.omp_set_num_threads(1)) as ex: found = [[int(x) for x in f if x >= 0] for f in ex.map(lambda i: search(q[i]), range(n))]
        say(step="accuracy pass", name=name, sets=sets, seconds=round(time.time() - t), short_lists=sum(len(f) < 100 for f in found)); score(name, sets, found, A)
    say(step="memory", name=name, sets=sets, open_ms=round(opened * 1e3), after_open=rest, after_searches=memory())


cmd, cfg = sys.argv[1], sys.argv[2]
if cmd == "build":
    k = int(sys.argv[3]); held = int(sys.argv[4]) if len(sys.argv) > 4 else 0; faiss.omp_set_num_threads(4); v = vectors(k); n = N - held; t = time.time(); ix = make(cfg)
    if cfg != "signs" and not ix.is_trained: ix.train(np.ascontiguousarray(v[np.sort(np.random.default_rng(1).choice(n, min(n, 160000), replace=False))]))
    trained = time.time() - t
    for a in range(0, n, 20000): b = np.ascontiguousarray(v[a:min(a + 20000, n)]); ix.add(bits(b) if cfg == "signs" else b)
    took = time.time() - t; p = path(cfg, 9 if held else k); (faiss.write_index_binary if cfg == "signs" else faiss.write_index)(ix, p)
    say(step="built", lib="faiss", cfg=cfg, set=k, rows=ix.ntotal, train_s=round(trained), build_s=round(took), disk_mb=os.path.getsize(p) // 10**6, memory=memory(), simd=faiss.get_compile_options().strip())
elif cmd == "run":
    sets, how = int(sys.argv[3]), json.loads(sys.argv[4]); t = time.time(); faiss.omp_set_num_threads(1); all_ = [(faiss.read_index_binary if cfg == "signs" else faiss.read_index)(path(cfg, k)) for k in range(sets)]; [set_up(x, how) for x in all_ if cfg != "signs"]; ps = [None if cfg == "signs" else params(x, how) for x in all_]
    opened = time.time() - t; A = asked(sets); look = Look() if how.get("look") else None; k = how.get("k", 100)
    def search(v):
        parts = [one(x, how, p, v, k) for x, p in zip(all_, ps)]
        if sets == 1: ids = parts[0][1]
        else: d = np.concatenate([p[0] for p in parts]); i = np.concatenate([p[1] + s * ROWS for s, p in enumerate(parts)]); ids = i[np.argsort(d, kind="stable")[:k]]
        ids = ids[ids >= 0]; return look.best(v, ids) if look else ids
    measure({"lib": "faiss", "cfg": cfg, **how}, sets, search, A, opened)
elif cmd == "life":
    # The same steps as the Rust programs; deletes are a mark tested during the search (IDSelectorBitmap) unless the index can remove rows itself.
    import subprocess
    how, Q = json.loads(sys.argv[3]), int(sys.argv[4]); ix = faiss.read_index(path(cfg, 9)); set_up(ix, how); A = asked(1); q = A[0]; v = vectors(0); held = 1020; first = N - held; name = {"lib": "faiss", "cfg": cfg, **how}
    base = faiss.downcast_index(ix.index) if isinstance(ix, faiss.IndexPreTransform) else ix; graph = isinstance(base, faiss.IndexHNSW); look = Look() if how.get("look") else None; k = how.get("k", 100)
    alive = np.ones(N, bool); state = {"map": np.packbits(alive, bitorder="little")}; gate = threading.RLock(); readers = threading.Semaphore(64)
    class Rw:
        def __enter__(s): [readers.acquire() for _ in range(64)]
        def __exit__(s, *a): [readers.release() for _ in range(64)]
    def search(x):
        m = state["map"]; h = dict(how, sel=faiss.IDSelectorBitmap(m))
        with readers: _, i = one(ix, h, params(ix, h), x, k)
        i = i[i >= 0]; return look.best(x, i) if look else i
    def exact(mask):
        mask.astype(np.uint8).tofile("alive.u8"); p = f"life-py-{zlib_sum(mask)}-{Q}.u32"
        if not os.path.exists(p): subprocess.run(["bin/ours", "truth", "alive.u8", str(Q), p], check=True, stdout=subprocess.DEVNULL)
        return np.fromfile(p, np.uint32).reshape(-1, 100)
    import zlib
    def zlib_sum(m): return format(zlib.crc32(np.packbits(m).tobytes()), "x")
    def check(what, mask):
        T = exact(mask); ms = []
        def f(i): t = time.perf_counter(); r = [int(x) for x in search(q[i])]; ms.append((time.perf_counter() - t) * 1e3); s = set(r); return sum(int(p) in s for p in T[i]) / 100, sum(not mask[x] for x in r)
        with ThreadPoolExecutor(4, initializer=lambda: faiss.omp_set_num_threads(1)) as ex: r = list(ex.map(f, range(Q)))
        say(step="life accuracy", name=name, after=what, share=round(float(np.mean([x[0] for x in r])), 5), worst=min(x[0] for x in r), not_alive_returned=sum(x[1] for x in r), ms_4_callers=spread(ms), memory=memory())
    back = [0]; cur = [0]; dead = np.zeros(N // PER, bool)
    def during(what, work):
        stop = [False]; ms = []; err = []
        def f():
            faiss.omp_set_num_threads(1)
            try:
                while not stop[0]:
                    cur[0] += 1; gone = dead.copy(); t = time.perf_counter(); r = np.asarray(search(q[cur[0] % len(q)])); ms.append((time.perf_counter() - t) * 1e3); back[0] += int(gone[r // PER].sum())
            except Exception as e: err.append(repr(e)[:80])
        h = [threading.Thread(target=f) for _ in range(4)]; [x.start() for x in h]; time.sleep(1); done = work(); time.sleep(.5); stop[0] = True; [x.join() for x in h]
        say(step="life", name=name, what=what, work=done, search_meanwhile_ms=spread(ms), deleted_came_back=back[0], errors=len(err))
    during("nothing", lambda: time.sleep(5)); start_mask = alive.copy(); start_mask[first:] = False; check("start, 1,020 rows held back", start_mask)
    def add():
        ms = []
        for a in range(first, N, PER):
            t = time.perf_counter()
            with Rw(): ix.add(np.ascontiguousarray(v[a:a + PER]))
            ms.append((time.perf_counter() - t) * 1e3)
        return {"ms_per_file": spread(ms), "added_not_found_by_own_vector": sum(i not in set(int(x) for x in search(np.array(v[i]))) for i in range(first, N))}
    during("add 1,020 passages in files of 60", add); check("add", alive); r = np.random.default_rng(99)
    for share in (10, 30):
        F = N // PER; left = np.flatnonzero(~dead); want = r.choice(left, F * share // 100 - int(dead.sum()), replace=False)
        def drop():
            ms = []; t0 = time.time()
            for g in [want[i:i + 1] for i in range(min(100, len(want)))] + [want[i:i + 100] for i in range(100, len(want), 100)]:
                t = time.perf_counter()
                for f in g: alive[f * PER:(f + 1) * PER] = False
                state["map"] = np.packbits(alive, bitorder="little")
                if len(g) == 1: ms.append((time.perf_counter() - t) * 1e3)
                dead[g] = True
            return {"files": len(want), "ms_one_file": spread(ms), "seconds": round(time.time() - t0)}
        during(f"delete up to {share}%", drop); check(f"{share}% deleted", alive)
elif cmd == "writer":
    ix = faiss.read_index(path(cfg, 9)); v = vectors(0); p = path(cfg, 9); i = 0
    while True:
        ix.add(np.ascontiguousarray(v[N - 1020 + i % 1020][None])); i += 1; print("saving", flush=True)
        if "safe" in sys.argv: faiss.write_index(ix, p + ".new"); os.replace(p + ".new", p)
        else: faiss.write_index(ix, p)
        print("saved", flush=True)
elif cmd == "after":
    try: ix = faiss.read_index(path(cfg, 9)); set_up(ix, {}); P = params(ix, {"ef": 256, "nprobe": 64}); v = vectors(0); f = sum((i * 2971 % (N - 2000)) in one(ix, {}, P, np.array(v[i * 2971 % (N - 2000)]), 10)[1] for i in range(200)); st = {"opens": True, "size": ix.ntotal, "of_200_rows_found": int(f)}
    except Exception: st = {"opens": False}
    say(step="after a kill", lib="faiss", cfg=cfg, state=st)
