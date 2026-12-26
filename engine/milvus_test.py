"""Index comparison, steps 1 to 10 for milvus standalone (one container: embedded etcd, local files). usage: milvus_test.py STEP DATA OUT"""
import json, os, random, subprocess, sys, threading, time, urllib.request
here = os.path.dirname(os.path.abspath(__file__)); kit = os.path.join(here, "..", "kit"); sys.path.insert(0, here)
from meas import *
from pymilvus import MilvusClient, DataType, Function, FunctionType
step, data, out = sys.argv[1:4]; vol = os.path.abspath("vol"); IMG = "milvusdb/milvus:v3.0.8"; URI = "http://localhost:19530"
qs = [json.loads(l) for l in open(f"{data}/queries.jsonl")]; FILES = json.load(open(f"{data}/meta.json"))["files"]; DOCS = FILES * 40
res = {}; ANALYZER = {"tokenizer": "whitespace"}
def save(**k): res.update(k); json.dump(res, open(f"{out}/part_{step}.json", "w")); print(json.dumps(k), flush=True)
sh = lambda *a, **k: subprocess.run(a, capture_output=True, text=True, **k)
def up(user="", memory=None, wait=300):
    """start a fresh container on the same volume; seconds until healthy, or None"""
    sh("docker", "rm", "-f", "mv"); os.makedirs(vol, exist_ok=True); sh("sudo", "chmod", "777", vol)
    open("etcd.yaml", "w").write("listen-client-urls: http://0.0.0.0:2379\nadvertise-client-urls: http://0.0.0.0:2379\nquota-backend-bytes: 4294967296\nauto-compaction-mode: revision\nauto-compaction-retention: '1000'\n")
    open("user.yaml", "w").write(user or "# none\n")
    a = ["docker", "run", "-d", "--name", "mv", "--security-opt", "seccomp:unconfined", "-e", "ETCD_USE_EMBED=true", "-e", "ETCD_DATA_DIR=/var/lib/milvus/etcd", "-e", "ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml",
         "-e", "COMMON_STORAGETYPE=local", "-e", "DEPLOY_MODE=STANDALONE", "-v", f"{vol}:/var/lib/milvus", "-v", os.path.abspath("etcd.yaml") + ":/milvus/configs/embedEtcd.yaml", "-v", os.path.abspath("user.yaml") + ":/milvus/configs/user.yaml", "-p", "19530:19530", "-p", "9091:9091"]
    if memory: a += ["--memory", memory, "--memory-swap", memory]
    r = sh(*a, "--user", "0:0", IMG, "milvus", "run", "standalone"); assert r.returncode == 0, r.stderr
    t = time.time()
    while time.time() - t < wait:
        try:
            if urllib.request.urlopen("http://localhost:9091/healthz", timeout=2).status == 200: return round(time.time() - t, 1)
        except Exception: pass
        if sh("docker", "inspect", "-f", "{{.State.Running}}", "mv").stdout.strip() != "true": return None
        time.sleep(0.25)
    return None
def mem():
    pids = [l.split()[1] for l in sh("docker", "top", "mv", "-eo", "user,pid,comm").stdout.split("\n")[1:] if l.strip()]; tot = {"processes": len(pids)}
    for p in pids:
        for k, v in status(p).items(): tot[k] = tot.get(k, 0) + v
    return tot
def cg():
    i = sh("docker", "inspect", "-f", "{{.Id}}", "mv").stdout.strip(); p = f"/sys/fs/cgroup/system.slice/docker-{i}.scope/"; g = lambda f: open(p + f).read().strip() if os.path.exists(p + f) else None
    return {"max": g("memory.max"), "peak": g("memory.peak"), "events": g("memory.events"), "oom": sh("docker", "inspect", "-f", "{{.State.OOMKilled}} {{.State.ExitCode}}", "mv").stdout.strip()}
def vdisk():
    d = {l.split("\t")[1].replace(vol, "") or "/": int(l.split("\t")[0]) for l in sh("sudo", "du", "-b", "--max-depth=2", vol).stdout.strip().split("\n") if "\t" in l}; return d
def files(): return set(sh("sudo", "find", vol, "-type", "f", "-not", "-path", "*/etcd/*").stdout.split("\n")) - {""}
def deep(word):
    """files that hold the word once decoded: parquet read with pyarrow, the message log's tables read with sst_dump"""
    import pyarrow.parquet as pq, io
    hit = {"parquet_files": 0, "parquet_with_word": [], "log_tables": 0, "log_tables_with_word": [], "unread": 0}
    sh("sudo", "chmod", "-R", "a+rX", vol)
    for f in sorted(files()):
        rel = f.replace(vol, "")
        try:
            if f.endswith(".sst"):
                hit["log_tables"] += 1
                if subprocess.run(f"sst_dump --file={f} --command=scan 2>/dev/null | grep -a -q -F {word}", shell=True).returncode == 0: hit["log_tables_with_word"].append(rel)
            elif "/data/" in f:
                b = open(f, "rb").read()
                if b[:4] != b"PAR1": continue
                hit["parquet_files"] += 1; t = pq.read_table(io.BytesIO(b))
                if any(word in str(v) for c in t.columns if "string" in str(c.type) or "binary" in str(c.type) for v in (c.to_pylist() if "string" in str(c.type) else [])): hit["parquet_with_word"].append(rel[-90:])
        except Exception as e: hit["unread"] += 1; hit["why"] = repr(e)[:150]
    return hit
def cl(): return MilvusClient(uri=URI, timeout=300)
class Peak(threading.Thread):
    def __init__(s): super().__init__(daemon=True); s.m = {}; s.on = True; s.start()
    def run(s):
        while s.on:
            for k, v in mem().items(): s.m[k] = max(s.m.get(k, 0), v)
            time.sleep(0.5)
    def end(s): s.on = False; s.join(); return s.m
def make(c, name, partition_key=False, mmap=None, load=False):
    s = c.create_schema(auto_id=False, enable_dynamic_field=False); s.add_field("id", DataType.INT64, is_primary=True); s.add_field("file", DataType.INT32)
    if partition_key: s.add_field("base", DataType.INT64, is_partition_key=True)
    else: s.add_field("base", DataType.INT32)
    s.add_field("text", DataType.VARCHAR, max_length=8000, enable_analyzer=True, analyzer_params=ANALYZER); s.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    s.add_function(Function(name="bm25", input_field_names=["text"], output_field_names=["sparse"], function_type=FunctionType.BM25))
    x = c.prepare_index_params(); p = {"bm25_k1": 1.2, "bm25_b": 0.75}; e = {"mmap.enabled": "true"} if mmap else {}
    x.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25", params={**p, **e}); x.add_index("base", index_type="INVERTED"); x.add_index("file", index_type="INVERTED")
    kw = {"num_partitions": 20} if partition_key else {}
    c.create_collection(name, schema=s, properties={"mmap.enabled": "true"} if mmap else None, consistency_level="Bounded", **kw); c.create_index(name, x)
    if load: c.load_collection(name)
def insert(c, name, rows, n=2000):
    b = []; tot = 0
    for r in rows:
        b.append(r)
        if len(b) == n: tot += c.insert(name, b)["insert_count"]; b = []
    if b: tot += c.insert(name, b)["insert_count"]
    return tot
def settle(c, name, limit=1500):
    """flush, wait until every index is built and compactions are over"""
    t = time.time(); c.flush(name, timeout=600)
    while time.time() - t < limit:
        d = [c.describe_index(name, i) for i in c.list_indexes(name)]
        if all(x.get("state") == "Finished" and not x.get("pending_index_rows") for x in d): break
        time.sleep(1)
    return round(time.time() - t, 1)
def search(c, name, q, based, limit=150, level=None):
    t = time.perf_counter(); kw = {"filter": f"base in {q['bases']}"} if based else {}
    if level: kw["consistency_level"] = level
    r = c.search(name, data=[q["text"]], anns_field="sparse", limit=limit, search_params={"params": {"drop_ratio_search": 0.0}}, **kw)
    return (time.perf_counter() - t) * 1000, [h["id"] for h in r[0]]
def count(c, name="p", f=""): return c.query(name, filter=f, output_fields=["count(*)"], consistency_level="Strong")[0]["count(*)"]
def mark(c, w, name="p"): return len(search(c, name, {"text": w}, False, level="Strong")[1])
segs = lambda c, name="p": [{k: getattr(s, k, None) if not isinstance(s, dict) else s.get(k) for k in ("segment_id", "num_rows", "state", "level")} for s in c.list_loaded_segments(name)]
def tolerant(f, *a):
    try: return f(*a)
    except Exception as e: return (str(e) or repr(e))[:300]
text_of = lambda file: next(lines(f"{data}/corpus.jsonl", file * 40 + 1))["text"][:60]
def measure(c, name, tag, callers=(1, 8, 25), rep=3):
    answers = {}
    for k, based in (("all", False), ("based", True)): r, answers[k] = steps(lambda q, b: search(c, name, q, b), qs, tag + k, based, callers, rep); save(**r)
    save(**{tag + "quality": score(kit, data, answers, f"{out}/answers_{tag or 'main'}.json")})
if step == "build":
    s = up(); save(image=sh("docker", "image", "inspect", "-f", "{{.Size}}", IMG).stdout.strip(), start_empty_s=s); time.sleep(45); save(idle_nothing_mb=mem(), disk_empty=vdisk())
    c = cl(); save(version=c.get_server_version()); make(c, "p"); pk = Peak(); t = time.time(); n = insert(c, "p", lines(f"{data}/corpus.jsonl")); a = time.time() - t; w = settle(c, "p"); b = time.time() - t
    save(insert_s=round(a, 1), settle_s=w, build_s=round(b, 1), build_peak_mb=pk.end(), inserted=n)
    save(not_loaded=tolerant(lambda: search(c, "p", qs[0], False)), idle_built_not_loaded_mb=mem())
    t = time.time(); c.load_collection("p"); save(load_s=round(time.time() - t, 2), docs=count(c), marker=mark(c, "marker000123"), segments=tolerant(segs, c), disk=vdisk(), index=[tolerant(c.describe_index, "p", i) for i in c.list_indexes("p")])
    assert res["docs"] == DOCS and res["marker"] == 4
elif step == "search":
    s = up(); t = time.time(); first = None
    while time.time() - t < 300 and first is None:
        try: c = cl(); search(c, "p", qs[0], False); first = round(time.time() - t, 2)
        except Exception as e: err = repr(e)[:200]; time.sleep(0.2)
    save(healthy_s=s, first_answer_after_healthy_s=first, idle_loaded_mb=mem(), docs=count(c)); pk = Peak(); measure(c, "p", ""); save(search_peak_mb=pk.end())
elif step == "variants":
    s = up(); c = cl(); t = time.time(); c.release_collection("p"); time.sleep(20); save(released_mb=mem())
    c.alter_collection_properties("p", {"mmap.enabled": True}); [c.alter_index_properties("p", i, {"mmap.enabled": True}) for i in c.list_indexes("p")]
    t = time.time(); c.load_collection("p"); save(mmap_load_s=round(time.time() - t, 2), mmap_idle_mb=mem()); measure(c, "p", "mmap_", (1, 8), 3); save(mmap_after_mb=mem())
    c.release_collection("p"); time.sleep(5); make(c, "pk", partition_key=True); insert(c, "pk", lines(f"{data}/corpus.jsonl")); w = settle(c, "pk"); c.load_collection("pk"); save(pk_settle_s=w, pk_docs=count(c, "pk"), pk_segments=len(segs(c, "pk")), pk_mb=mem()); measure(c, "pk", "partkey_", (1, 8), 3)
    c.drop_collection("pk"); time.sleep(10); before = mem(); rows = list(lines(f"{data}/corpus.jsonl", 0, 4000)); t = time.time()
    done = 0
    try:
        for k in range(100): make(c, f"b{k}", load=True); insert(c, f"b{k}", rows[k * 40:k * 40 + 40]); done += 1
    except Exception as e: save(many_error=repr(e)[:300])
    took = time.time() - t; time.sleep(20); save(many_bases={"collections": done, "seconds": round(took, 1), "before": before, "after": mem(), "one_search_ms": round(search(c, "b0", {"text": "marker000000"}, False, level="Strong")[0], 1)})
    for k in range(done): c.drop_collection(f"b{k}")
    c.load_collection("p")
elif step in ("small", "smallmmap"):
    for m in ("512m", "1g", "2g", "4g"):
        s = up(memory=m, wait=120); r = {"healthy_s": s}
        if s:
            t = time.time(); ok = False
            while time.time() - t < 90 and not ok:
                try: c = MilvusClient(uri=URI, timeout=10); search(c, "p", qs[0], False); ok = True; r["first_answer_s"] = round(time.time() - t, 1)
                except Exception as e: r["error"] = repr(e)[:300]; time.sleep(1)
            if ok:
                r.pop("error", None)
                try: r["docs"] = count(c); x, _ = steps(lambda q, b: search(c, "p", q, b), qs, "all", False, (1, 8), 1); r.update(x)
                except Exception as e: r["error"] = repr(e)[:300]
        r["cgroup"] = tolerant(cg); save(**{f"small_{m}": r})
        if s and ok and "error" not in r: break
elif step == "cold":
    sh("docker", "stop", "mv"); subprocess.run(["sudo", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"]); t = time.time(); s = up(); ok = None
    while ok is None and time.time() - t < 400:
        try: c = cl(); search(c, "p", qs[0], False); ok = round(time.time() - t, 1)
        except Exception: time.sleep(0.2)
    ms = [search(c, "p", q, False)[0] for q in qs[1:51]]; save(cold_healthy_s=s, cold_first_answer_s=ok, cold_first50=[round(v, 2) for v in pct(ms)[:2]])
elif step == "fresh":
    s = up(); c = cl(); c.load_collection("p"); stop = False; lat = []; marker = f"marker{FILES:06d}"; before = mark(c, marker); new = list(lines(f"{data}/new_file.jsonl"))
    def reader(k):
        r = random.Random(k); cc = cl()
        while not stop: ms, _ = search(cc, "p", r.choice(qs), False); lat.append((time.time(), ms))
    ts = [threading.Thread(target=reader, args=(k,)) for k in range(8)]; [x.start() for x in ts]; time.sleep(10); t0 = time.time()
    c.insert("p", new); ack = time.time() - t0; f = mark(c, marker); s1 = time.time() - t0
    more = [dict(r, id=r["id"] + 1000 + 40 * k, file=FILES + 1 + k) for k in range(250) for r in new]; t = time.time(); insert(c, "p", more, 400); s2 = time.time() - t; time.sleep(3); t1 = time.time(); stop = True; [x.join() for x in ts]
    a = [m for x, m in lat if x < t0]; b = [m for x, m in lat if t0 <= x <= t1]
    save(fresh_before=before, fresh_ack_s=round(ack, 3), fresh_s=round(s1, 3), fresh_found=f, load_250_files_s=round(s2, 2), docs=count(c), p95_quiet=round(pct(a)[1], 1), p95_during_load=round(pct(b)[1], 1), n=[len(a), len(b)]); assert before == 0 and f == 4
    # kill -9 while files are written
    n0 = count(c); done = 0; dead = []
    def writer():
        global done
        cc = cl(); src = list(lines(f"{data}/corpus.jsonl", 0, 2000)); k = 0
        while True:
            try: cc.insert("p", [dict(x, id=x["id"] % 40 + 10_000_000 + 40 * k, file=20000 + k) for x in src[(k % 50) * 40:(k % 50) * 40 + 40]], timeout=5); done += 1; k += 1
            except Exception as e: dead.append(repr(e)[:200]); return
    w = threading.Thread(target=writer); w.start(); time.sleep(8); sh("docker", "kill", "-s", "KILL", "mv"); w.join(60); s = up(); t = time.time(); ok = None
    while ok is None and time.time() - t < 400:
        try: c = cl(); n = count(c); ok = round(time.time() - t, 1)
        except Exception: time.sleep(0.5)
    save(crash={"files_acknowledged": done, "healthy_s": s, "first_answer_after_healthy_s": ok, "docs": n, "docs_expected": [n0 + 40 * done, n0 + 40 * done + 40], "m123": mark(c, "marker000123"), "search_ids": len(search(c, "p", qs[1], False)[1])})
elif step == "delete":
    gc = "dataCoord:\n  gc:\n    interval: 10\n    dropTolerance: 10\n    missingTolerance: 60\nrocksmq:\n  retentionTimeInMinutes: 1\n  compactionInterval: 60\n  timtickerInterval: 20\n"; w = ["marker000123", text_of(123), "marker000222", text_of(222)]
    s = up(); c = cl(); c.load_collection("p"); c.flush("p"); f0 = files(); base = {x for x in f0 if "insert_log" in x or "text_log" in x or "index" in x or "bm25" in x or "parquet" in x or "vx" in x}
    save(before={"docs": count(c), "m123": mark(c, w[0]), "m222": mark(c, w[2])}, raw_before=raw(vol, w, True), dirs=sorted({"/".join(x.replace(vol, "").split("/")[:4]) for x in f0})[:60], n_files=len(f0), sample=sorted(base)[:25], segments_before=tolerant(segs, c), decoded_before=deep(w[0]))
    for n in (1, 100):
        t = time.time(); d = c.delete("p", filter="file == 123" if n == 1 else f"file >= 124 && file <= 222"); cn = count(c); m = [mark(c, w[0]), mark(c, w[2])]; gone = time.time() - t
        save(**{f"delete_{n}": str(d)[:100], f"delete_{n}_hidden_s": round(gone, 3), f"after_{n}": {"docs": cn, "m123": m[0], "m222": m[1]}})
    assert res["after_1"]["m123"] == 0 and res["after_100"]["m222"] == 0 and res["before"]["docs"] - res["after_100"]["docs"] == 4000
    c.flush("p"); save(raw_after_delete=raw(vol, w, True), old_files_left_after_delete=len(base & files()))
    t = time.time(); j = c.compact("p"); st = None
    while time.time() - t < 900:
        st = c.get_compaction_state(j) if j and j > 0 else "none"
        if st in ("Completed", "none"): break
        time.sleep(0.5)
    save(compact={"id": str(j), "state": str(st), "seconds": round(time.time() - t, 2)}); time.sleep(60); settle(c, "p"); left = base & files(); save(default_settings_60s_after_compact={"old_files_left": len(left), "of": len(base)}, raw_60s=raw(vol, w, True), decoded_60s=deep(w[0]), segments_after=tolerant(segs, c), disk_after=vdisk())
    s = up(gc); c = cl(); c.load_collection("p"); t = time.time(); hist = []
    while time.time() - t < 900:
        left = base & files(); x = deep(w[0]); hist.append([round(time.time() - t), len(left), len(x["parquet_with_word"]), len(x["log_tables_with_word"])])
        if not any(hist[-1][1:]): break
        time.sleep(15)
    save(gc_10s_setting={"history": hist[::max(1, len(hist) // 12)] + hist[-1:], "left_sample": [x[-120:] for x in sorted(left)[:12]], "log": [l[-400:] for l in sh("docker", "logs", "mv").stdout.split("\n") + sh("docker", "logs", "mv").stderr.split("\n") if left and sorted(left)[0].split("/")[-2] in l and ("GC" in l or "gc" in l)][-6:]}, raw_after_gc=raw(vol, w, True), decoded_after_gc=deep(w[0]), disk_gc=vdisk(), docs_after_gc=count(c), m300=mark(c, "marker000300") if FILES > 300 else None)
elif step == "delete2":
    # the order the code needs: turn the delete records into per-segment ones first, then rewrite the segments; short retention everywhere
    s = up("dataCoord:\n  gc:\n    interval: 10\n    dropTolerance: 10\n    missingTolerance: 60\nrocksmq:\n  retentionTimeInMinutes: 1\n  compactionInterval: 60\n  timtickerInterval: 20\n"); c = cl(); c.load_collection("p"); w = "marker000123"
    save(before={"docs": count(c), "m123": mark(c, w)}, decoded_before=deep(w)); t0 = time.time(); el = lambda: round(time.time() - t0, 1)
    c.delete("p", filter="file == 123"); m = mark(c, w); save(hidden_s=el(), after={"docs": count(c), "m123": m}); c.flush("p"); save(flushed_s=el())
    def job(**k):
        j = c.compact("p", **k); st = "none"
        while j and j > 0 and el() < 1500:
            st = c.get_compaction_state(j)
            if st == "Completed": break
            time.sleep(0.5)
        return [str(j), str(st), el()]
    save(l0=job(is_l0=True)); save(segments_l0=tolerant(segs, c)); save(rewrite=job()); hist = []
    while el() < 1500:
        x = deep(w); cache = [f for f in raw(vol, [w], True)[w] if "sst" not in f]; hist.append([el(), len(x["parquet_with_word"]), len(x["log_tables_with_word"]), len(cache)]); save(history_s_data_log_cache=hist)
        if not any(hist[-1][1:]): break
        time.sleep(20)
    save(segments_end=tolerant(segs, c), decoded_end=deep(w), docs_end=count(c), m300=mark(c, "marker000300"))
elif step == "vectors":
    import numpy as np
    r = np.random.default_rng(7); N, D = 100_000, 1024; cen = r.standard_normal((1000, D), dtype=np.float32); v = cen[r.integers(0, 1000, N)] + 0.7 * r.standard_normal((N, D), dtype=np.float32); v /= np.linalg.norm(v, axis=1, keepdims=True)
    q = v[r.integers(0, N, 200)] + 0.02 * r.standard_normal((200, D), dtype=np.float32); q /= np.linalg.norm(q, axis=1, keepdims=True); truth = np.argsort(-(q @ v.T), axis=1)[:, :150]
    s = up(); c = cl(); c.release_collection("p"); time.sleep(15); save(before_mb=mem())
    for tag, typ, par, sp, props in (("flat", "FLAT", {}, {}, {}), ("hnsw", "HNSW", {"M": 16, "efConstruction": 200}, {"ef": 300}, {}), ("hnsw_mmap", "HNSW", {"M": 16, "efConstruction": 200}, {"ef": 300}, {"mmap.enabled": "true"}), ("ivf_sq8", "IVF_SQ8", {"nlist": 1024}, {"nprobe": 32}, {})):
        try:
            sc = c.create_schema(auto_id=False); sc.add_field("id", DataType.INT64, is_primary=True); sc.add_field("v", DataType.FLOAT_VECTOR, dim=D); x = c.prepare_index_params(); x.add_index("v", index_type=typ, metric_type="IP", params={**par, **props}); b = vdisk()["/"]
            c.create_collection("v", schema=sc, properties=props or None); c.create_index("v", x); t = time.time()
            for i in range(0, N, 2000): c.insert("v", [{"id": i + k, "v": v[i + k]} for k in range(2000)])
            a = time.time() - t; settle(c, "v"); tb = time.time() - t; t = time.time(); c.load_collection("v"); tl = time.time() - t; n = count(c, "v"); m1 = mem(); ms = []; rec = []
            def one(k):
                t = time.perf_counter(); h = c.search("v", data=[q[k]], anns_field="v", limit=150, search_params={"params": sp}); return (time.perf_counter() - t) * 1000, len(set(truth[k]) & {y["id"] for y in h[0]}) / 150
            for k in range(20): one(k)
            z = [one(k) for k in range(200)]
            save(**{"vec_" + tag: {"docs": n, "insert_s": round(a, 1), "ready_s": round(tb, 1), "load_s": round(tl, 2), "ms": [round(y, 2) for y in pct([y[0] for y in z])], "recall": round(float(np.mean([y[1] for y in z])), 4), "loaded_mb": m1, "disk_added": vdisk()["/"] - b, "segments": len(tolerant(segs, c, "v"))}}); c.drop_collection("v"); time.sleep(8)
        except Exception as e: save(**{"vec_" + tag: repr(e)[:300]}); tolerant(c.drop_collection, "v")
