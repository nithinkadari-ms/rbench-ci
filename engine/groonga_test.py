"""Index comparison, steps 1 to 10 for the groonga library, used in process. usage: groonga_test.py STEP DATA OUT"""
import json, os, random, shutil, signal, subprocess, sys, threading, time
here = os.path.dirname(os.path.abspath(__file__)); kit = os.path.join(here, "..", "kit"); sys.path.insert(0, here)
from meas import *
step, data, out = sys.argv[1:4]; dbd = f"{out}/idx"; path = f"{dbd}/db"
if step != "build": os.environ["BM25_AVGDL"] = open(f"{out}/avgdl").read()
from grn import DB, L
qs = [json.loads(l) for l in open(f"{data}/queries.jsonl")]
FILES = json.load(open(f"{data}/meta.json"))["files"]; DOCS = FILES * 40
res = {}
def save(**k):
    res.update(k); json.dump(res, open(f"{out}/part_{step}.json", "w")); print(json.dumps(k), flush=True)
def row(x): return {"_key": x["id"], "file": x["file"], "base": x["base"], "len": len(x["text"].split()), "text": x["text"]}
SCORER = "scorer_bm25"
SORT = "-_score,_key"
def search(db, q, based, scorer=None, limit=150):
    t = time.perf_counter(); f = " --filter '" + " || ".join(f"base == {b}" for b in q["bases"]) + "'" if based else ""
    r = db.cmd(f"select Passages --match_columns '{(scorer or SCORER) + '(text)' if (scorer or SCORER) != 'plain' else 'text'}' --query '{' OR '.join(q['text'].split())}'{f} --sort_keys {SORT} --output_columns _key --limit {limit} --cache no")
    ids = [x[0] for x in r[0][2:]]
    return (time.perf_counter() - t) * 1000, ids
def count(db, word=None):
    r = db.cmd("select Passages " + (f"--match_columns text --query {word} " if word else "") + "--limit 0 --output_columns _key --cache no"); return r[0][0][0]
def text_of(file): return next(lines(f"{data}/corpus.jsonl", file * 40 + 1))["text"][:60]
SCHEMA = """table_create Passages TABLE_HASH_KEY Int64
column_create Passages file COLUMN_SCALAR Int32
column_create Passages base COLUMN_SCALAR Int32
column_create Passages len COLUMN_SCALAR Int32
column_create Passages text COLUMN_SCALAR Text
table_create Files TABLE_HASH_KEY Int32
column_create Files idx COLUMN_INDEX Passages file
table_create Bases TABLE_HASH_KEY Int32
column_create Bases idx COLUMN_INDEX Passages base
table_create Terms TABLE_PAT_KEY ShortText --default_tokenizer TokenDelimit"""
if step == "build":
    shutil.rmtree(dbd, ignore_errors=True); os.makedirs(dbd); total = 0; t = time.time(); db = DB(path, create=True)
    save(version=L.grn_get_version().decode())
    for l in SCHEMA.split("\n"): db.cmd(l)
    db.cmd(f"plugin_register {here}/bm25")
    def rows():
        global total
        for x in lines(f"{data}/corpus.jsonl"): r = row(x); total += r["len"]; yield r
    db.load("Passages", rows()); loaded = time.time() - t; t2 = time.time()
    db.cmd("column_create Terms idx COLUMN_INDEX Passages text"); index_s = time.time() - t2; db.cmd("io_flush"); took = time.time() - t
    open(f"{out}/avgdl", "w").write(repr(total / DOCS))
    save(build_s=round(took, 1), load_s=round(loaded, 1), index_s=round(index_s, 1), build_mem_mb=status(), docs=count(db), disk=disk(dbd),
         marker=count(db, "marker000123"), files={f: os.path.getsize(f"{dbd}/{f}") for f in sorted(os.listdir(dbd))}, inspect=str(db.cmd("object_inspect Terms.idx"))[:1500])
    assert res["docs"] == DOCS and res["marker"] == 4
elif step == "search":
    t = time.time(); db = DB(path); search(db, qs[0], False); save(open_s=round(time.time() - t, 3), idle_mb=status(), docs=count(db))
    answers = {}
    for name, based in (("all", False), ("based", True)):
        r, answers[name] = steps(lambda q, b: search(db, q, b), qs, name, based); save(**r)
    save(search_mem_mb=status(), quality=score(kit, data, answers, f"{out}/answers.json"), quality_note="own BM25 plugin on the engine's scorer interface")
    SCORER = "scorer_tf_idf"; answers = {}
    for name, based in (("all", False), ("based", True)):
        r, answers[name] = steps(lambda q, b: search(db, q, b), qs, "tfidf_" + name, based, (1,), 1); save(**r)
    save(quality_builtin_tf_idf=score(kit, data, answers, f"{out}/answers_tfidf.json"))
elif step in ("cold", "small"):
    t = time.time(); db = DB(path); search(db, qs[0], False); o = round(time.time() - t, 3)
    if step == "cold":
        ms = [search(db, q, False)[0] for q in qs[1:51]]; save(cold_open_s=o, cold_first50=[round(v, 2) for v in pct(ms)[:2]])
    else:
        ok = lambda f: open(f).read().strip() if os.path.exists(f) else None
        cg = "/sys/fs/cgroup" + open("/proc/self/cgroup").read().strip().split("::")[-1]
        r, a = steps(lambda q, b: search(db, q, b), qs, "small512_all", False, (1, 8), 3)
        save(small_open_s=o, limit=ok(cg + "/memory.max"), cg_peak=ok(cg + "/memory.peak"), small_docs=count(db), small_mem=status(), **r)
elif step == "why":
    db = DB(path); n = {q["id"]: db.cmd(f"select Passages --match_columns text --query '{' OR '.join(q['text'].split())}' --limit 0 --cache no")[0][0][0] for q in qs}
    for SCORER, SORT in (("scorer_bm25", "-_score,_key"), ("scorer_bm25", "-_score"), ("plain", "-_score"), ("plain", "_id")):
        got = [(q, search(db, q, False)[0]) for q in qs[:50] + qs][50:]; k = {}
        for q, ms in got: k.setdefault(q["kind"], []).append(ms)
        save(**{f"{SCORER} {SORT}": {"all": [round(x, 2) for x in pct([m for _, m in got])], **{a: [round(pct(b)[0], 2), round(pct(b)[1], 2)] for a, b in k.items()}}})
    k = {}
    for q in qs: k.setdefault(q["kind"], []).append(n[q["id"]])
    save(matches={a: [sorted(b)[len(b) // 2], max(b)] for a, b in k.items()})
elif step == "delete":
    db = DB(path); w = ["marker000123", text_of(123), "marker000222", text_of(222)]
    save(before={"docs": count(db), "m123": count(db, w[0]), "m222": count(db, w[2])}, raw_before=raw(dbd, w), disk_before=disk(dbd))
    for n in (1, 100):
        first = 123 if n == 1 else 124; last = 123 if n == 1 else 222
        t = time.time(); db.cmd(f"delete --table Passages --filter 'file >= {first} && file <= {last}'") if n > 1 else db.cmd("delete --table Passages --filter 'file == 123'")
        gone = time.time() - t; c = {"docs": count(db), "m123": count(db, w[0]), "m222": count(db, w[2])}; t = time.time(); db.cmd("io_flush")
        save(**{f"delete_{n}_hidden_s": round(gone, 3), f"delete_{n}_flush_s": round(time.time() - t, 3), f"after_{n}": c, f"raw_after_{n}": raw(dbd, w)})
    assert res["after_1"]["m123"] == 0 and res["after_100"] == {"docs": res["before"]["docs"] - 4000, "m123": 0, "m222": 0}
    t = time.time(); r = db.cmd("defrag"); db.cmd("io_flush"); save(defrag_s=round(time.time() - t, 2), defrag=str(r)[:200], raw_after_defrag=raw(dbd, w), disk_defrag=disk(dbd))
    t = time.time(); db.cmd("reindex Terms.idx"); db.cmd("io_flush"); save(reindex_s=round(time.time() - t, 2), raw_after_reindex=raw(dbd, w), docs_reindex=count(db))
    # what really rewrites everything in place: new text column, new word table, old ones removed
    t = time.time()
    for l in ("table_remove Terms", "column_create Passages text2 COLUMN_SCALAR Text", "column_copy Passages text Passages text2", "column_remove Passages text", "column_rename Passages text2 text",
              "table_create Terms TABLE_PAT_KEY ShortText --default_tokenizer TokenDelimit", "column_create Terms idx COLUMN_INDEX Passages text", "io_flush"): db.cmd(l)
    save(rewrite_s=round(time.time() - t, 2), raw_after_rewrite=raw(dbd, w), rewrite_docs=count(db), rewrite_m300=count(db, "marker000300"), disk_rewrite=disk(dbd), rewrite_mem=status())
elif step == "fresh":
    db = DB(path); stop = False; lat = []; new = [row(x) for x in lines(f"{data}/new_file.jsonl")]; marker = f"marker{FILES:06d}"; before = count(db, marker)
    def reader(k):
        r = random.Random(k)
        while not stop: ms, _ = search(db, r.choice(qs), False); lat.append((time.time(), ms))
    ts = [threading.Thread(target=reader, args=(k,)) for k in range(8)]; [x.start() for x in ts]; time.sleep(10); t0 = time.time()
    t = time.time(); db.load("Passages", new); found = count(db, marker); s1 = time.time() - t
    more = [dict(r, _key=r["_key"] + 1000 + 40 * k, file=FILES + 1 + k) for k in range(250) for r in new]
    t = time.time(); db.load("Passages", more); s2 = time.time() - t; t1 = time.time(); stop = True; [x.join() for x in ts]
    a = [m for x, m in lat if x < t0]; b = [m for x, m in lat if t0 <= x <= t1]
    save(fresh_before=before, fresh_s=round(s1, 3), fresh_found=found, load_250_files_s=round(s2, 2), docs=count(db), p95_quiet=round(pct(a)[1], 1), p95_during_load=round(pct(b)[1], 1), n=[len(a), len(b)])
    assert before == 0 and found == 4
    # another process writes, this one only reads
    p = subprocess.run([sys.executable, __file__, "writer", data, out], capture_output=True, text=True); save(other_process_write_seen=count(db, "zzotherprocess"), writer=p.stdout[-200:] + p.stderr[-300:])
elif step == "writer":
    db = DB(path); db.load("Passages", [{"_key": 99999999, "file": 99999, "base": 0, "len": 1, "text": "zzotherprocess"}]); print("ok")
elif step == "crashload":
    db = DB(sys.argv[4], wal=int(sys.argv[5])); src = list(lines(f"{data}/corpus.jsonl", 0, 2000)); k = 0
    while True:
        db.load("Passages", [dict(row(x), _key=x["id"] % 40 + 10_000_000 + 40 * k, file=20000 + k) for x in src[(k % 50) * 40:(k % 50) * 40 + 40]]); k += 1
        with open(sys.argv[4] + ".done", "w") as f: f.write(str(k))
elif step == "crashcheck":
    p2, wal, base, clear = sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7] == "1"; stage = lambda x: print("STAGE " + x, flush=True); done = int(open(p2 + ".done").read()); r = {"wal": wal, "files_acknowledged": done}; t = time.time()
    try:
        db = DB(p2, wal=wal); r["open_s"] = round(time.time() - t, 2); stage("opened"); r["docs"] = count(db); r["docs_expected"] = [base + done * 40, base + done * 40 + 40]; stage("counted " + json.dumps(r))
        if clear: r["lock_clear"] = str(db.cmd("lock_clear", ok=False))
        t = time.time(); r["m123"] = count(db, "marker000123"); ids = set(search(db, qs[1], False)[1]); r["search_ids"] = len(ids); stage("searched"); r["last_ack_found"] = db.cmd(f"select Passages --filter '_key >= {10_000_000 + 40 * (done - 1)} && _key < {10_000_000 + 40 * done}' --limit 0 --cache no")[0][0][0]
        d = db.cmd("index_column_diff Terms idx", ok=False); r["index_diff_terms"] = len(d) if isinstance(d, list) else str(d)[:200]; r["diff_s"] = round(time.time() - t, 2); stage("compared")
        rc, body = db.send('load --table Passages --values \'[{"_key":88888888,"file":88888,"base":0,"len":1,"text":"zzaftercrash"}]\''); r["write_after"] = [rc, body[:200]]; r["write_found"] = count(db, "zzaftercrash")
    except Exception as e: r["error"] = repr(e)[:300]
    log = open(p2 + ".log").read().split("\n") if os.path.exists(p2 + ".log") else []; r["log"] = [l[:200] for l in log if "|e|" in l or "|C|" in l or "|A|" in l or "|E|" in l or "|W|" in l or "lock" in l.lower() or "recover" in l][-6:]
    print("RESULT " + json.dumps(r), flush=True)
elif step == "crash":
    tries = []; base = count(DB(path))
    def check(p2, wal, clear, limit):
        try:
            o = subprocess.run([sys.executable, __file__, "crashcheck", data, out, p2, str(wal), str(base), clear], capture_output=True, text=True, timeout=limit); line = [l for l in o.stdout.split("\n") if l.startswith("RESULT ")]
            return json.loads(line[0][7:]) if line else {"wal": wal, "died": o.returncode, "err": o.stderr[-400:], "stage": o.stdout[-300:]}
        except subprocess.TimeoutExpired as e: return {"wal": wal, "hung": f"no end in {limit} s", "after_stage": (e.stdout or b"").decode()[-400:]}
    for wal in (0, 1):
        for i in range(8 if wal == 0 else 5):
            d = f"{out}/crash"; shutil.rmtree(d, ignore_errors=True); subprocess.check_call(["cp", "-r", "--sparse=always", dbd, d]); p2 = f"{d}/db"
            c = subprocess.Popen([sys.executable, __file__, "crashload", data, out, p2, str(wal)], stderr=subprocess.PIPE, text=True); time.sleep(6 + i * 0.37)
            alive = c.poll() is None; c.send_signal(signal.SIGKILL); c.wait()
            r = check(p2, wal, "0", 90)
            if "hung" in r: r["after_lock_clear"] = check(p2, wal, "1", 90)
            r["loader_alive_at_kill"] = alive; tries.append(r); res["crash"] = tries; json.dump(res, open(f"{out}/part_crash.json", "w")); print(json.dumps(r), flush=True)
    shutil.rmtree(f"{out}/crash", ignore_errors=True)
elif step == "vectors":
    import ctypes as C, numpy as np
    r = np.random.default_rng(7); N, D = 100_000, 1024; cen = r.standard_normal((1000, D), dtype=np.float32)
    v = cen[r.integers(0, 1000, N)] + 0.7 * r.standard_normal((N, D), dtype=np.float32); v /= np.linalg.norm(v, axis=1, keepdims=True)
    q = v[r.integers(0, N, 50)] + 0.02 * r.standard_normal((50, D), dtype=np.float32); q /= np.linalg.norm(q, axis=1, keepdims=True)
    d = f"{out}/vec"; os.makedirs(d); db = DB(f"{d}/db", create=True); db.cmd("table_create V TABLE_HASH_KEY Int64"); db.cmd("column_create V v COLUMN_VECTOR Float32")
    H = C.CDLL(f"{here}/bm25.so"); H.load_vectors.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_void_p, C.c_int, C.c_int]; t = time.time()
    assert H.load_vectors(db.ctx(), b"V", b"V.v", v.ctypes.data, N, D) == 0; db.cmd("io_flush"); save(vec_load_s=round(time.time() - t, 1), vec_disk=disk(d), vec_mem=status())
    truth = np.argsort(-(q @ v.T), axis=1)[:, :150]; ms = []; rec = []
    for k in range(50):
        t = time.perf_counter(); a = db.cmd(f"select V --columns[d].stage initial --columns[d].type Float32 --columns[d].value 'distance_inner_product(v, {json.dumps([float(x) for x in q[k]])})' --sort_keys d --limit 150 --output_columns _key --cache no")
        ms.append((time.perf_counter() - t) * 1000); rec.append(len(set(truth[k]) & {x[0] for x in a[0][2:]}) / 150)
    save(vec_exact_ms=[round(x, 1) for x in pct(ms)], vec_exact_recall=round(float(np.mean(rec)), 4), vec_mem_after=status(), vec_approx=None, vec_approx_reason="approximate search exists only through a language-model plugin that embeds the text itself")
