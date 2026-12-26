"""usage (as root): pdb.py STEP DATA. Runs the ParadeDB image and prints RESULT lines. STEP: main, vectors, standby"""
import glob, json, os, random, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import psycopg
step, data = sys.argv[1], sys.argv[2]; IMAGE = "paradedb/paradedb:0.28.4-pg17"; VOL = "/var/lib/docker/volumes/pdbvol/_data"
DSN = "host=127.0.0.1 port=5432 user=postgres password=x dbname=postgres"
sh = lambda c, ok=True: subprocess.run(c, shell=True, check=ok, capture_output=True, text=True).stdout.strip()
def emit(n, v): print("RESULT", n, json.dumps(v), flush=True)
def start(extra="", conf=""):
    sh("docker rm -f pdb", False); sh(f"docker run -d --name pdb --shm-size=2g {extra} -e POSTGRES_PASSWORD=x -v pdbvol:/var/lib/postgresql/data -p 5432:5432 {IMAGE} {('postgres ' + conf) if conf else ''}")
def connect(wait=180):
    t = time.time()
    while True:
        try:
            c = psycopg.connect(DSN, autocommit=True, connect_timeout=5); c.execute("select 1"); return c
        except psycopg.Error:
            if time.time() - t > wait: raise
            time.sleep(0.02)
def one(sql, *a):
    with connect() as c:
        r = c.execute(sql, a or None); return r.fetchone() if r.description else None
def rows(sql, *a):
    with connect() as c: return c.execute(sql, a or None).fetchall()
def pids(): return [int(p) for p in sh("docker top pdb -o pid", False).split()[1:]]
def field(pid, *keys):
    try: return sum(int(l.split()[1]) for l in open(f"/proc/{pid}/smaps_rollup") if l.split(":")[0] in keys) / 1024
    except OSError: return 0
def mem():
    ps = pids(); return {"pss_mb": round(sum(field(p, "Pss") for p in ps)), "private_mb": round(sum(field(p, "Private_Dirty", "Private_Clean") for p in ps)), "shared_buffers_etc_mb": round(sum(field(p, "Pss_Shmem") for p in ps)), "processes": len(ps)}
class Peak:
    def __enter__(self):
        self.on, self.top, self.priv = True, 0, 0
        def loop():
            while self.on:
                m = mem(); self.top = max(self.top, m["pss_mb"]); self.priv = max(self.priv, m["private_mb"]); time.sleep(0.3)
        self.t = threading.Thread(target=loop); self.t.start(); return self
    def __exit__(self, *a): self.on = False; self.t.join()
    def out(self): return {"peak_pss_mb": self.top, "peak_private_mb": self.priv}
def timed(sql, *a):
    t = time.time(); one(sql, *a); return round(time.time() - t, 3)
pct = lambda ms, p: round(sorted(ms)[min(len(ms) - 1, int(len(ms) * p))], 2)
qs = [json.loads(l) for l in open(f"{data}/queries.jsonl")] if os.path.exists(f"{data}/queries.jsonl") else []
ALL = "SELECT id FROM {t} WHERE body ||| %s::text ORDER BY pdb.score(id) DESC LIMIT 150"
BASED = "SELECT id FROM {t} WHERE body ||| %s::text AND base = ANY(%s::int[]) ORDER BY pdb.score(id) DESC LIMIT 150"
def search(c, q, based, t="passages"):
    s = time.perf_counter(); r = c.execute((BASED if based else ALL).format(t=t), (q["text"], q["bases"]) if based else (q["text"],)).fetchall(); return (time.perf_counter() - s) * 1000, [x[0] for x in r]
def load(conns, based, qs, t="passages"):
    free = list(conns); lock = threading.Lock()
    def run(q):
        with lock: c = free.pop()
        try: return search(c, q, based, t)
        finally:
            with lock: free.append(c)
    s = time.time()
    with ThreadPoolExecutor(len(conns)) as p: got = list(p.map(run, qs))
    return [m for m, _ in got], len(qs) / (time.time() - s), {str(q["id"]): i for q, (_, i) in zip(qs, got)}
def bench(name, names=(("all", False), ("based", True)), t="passages", callers=(1, 8, 25), qs=qs):
    res, answers = {}, {}
    with Peak() as peak:
        for key, based in names:
            for n in callers:
                conns = [connect() for _ in range(n)]; load(conns[:1], based, qs[:50], t); runs = []
                for _ in range(3): ms, qps, ans = load(conns, based, qs, t); runs.append((pct(ms, .5), pct(ms, .95), pct(ms, .99), round(qps, 1)))
                runs.sort(); m = runs[1]; res[f"{key}_{n}"] = {"p50": m[0], "p95": m[1], "p99": m[2], "qps": m[3], "p50_spread": [runs[0][0], runs[2][0]]}
                if n == 25:
                    back = [c.info.backend_pid for c in conns]; inner = {}
                    for p in pids():
                        try: inner[int([l for l in open(f"/proc/{p}/status") if l.startswith("NSpid")][0].split()[-1])] = p
                        except (OSError, IndexError): pass
                    pr = sorted(field(inner[b], "Private_Dirty", "Private_Clean") for b in back if b in inner); res[f"{key}_backend_private_mb"] = {"median": round(pr[len(pr) // 2], 1), "max": round(pr[-1], 1)} if pr else None
                for c in conns: c.close()
            answers[key] = ans
    res["memory"] = peak.out(); json.dump(answers, open("answers.json", "w"))
    if len(names) == 2: res["quality"] = json.loads(sh(f"{sys.executable} kit/score.py {data} answers.json"))
    emit(name, res)
def count(w, t="passages"): return one(f"SELECT count(*) FROM {t} WHERE body ||| %s::text", w)[0]
def segs(i="ix"): return [dict(zip(("mutable", "docs", "deleted", "bytes"), (r[0], *(int(x or 0) for x in r[1:])))) for r in rows(f"SELECT mutable, num_docs, num_deleted, byte_size FROM pdb.index_info('{i}') WHERE visible")]
def seg_sum(i="ix"): s = segs(i); return {"segments": len(s), "mutable": sum(x["mutable"] for x in s), "docs": sum(x["docs"] for x in s), "deleted": sum(x["deleted"] for x in s)}
def add(cur, path_rows, file=None, tag=""):
    for x in path_rows: cur.execute("INSERT INTO passages VALUES (%s,%s,%s,%s)", (x["id"], x["file"] if file is None else file, x["base"], x["text"] + tag))
def raw(word, rel):
    """Files of the relation, and of the write-ahead log, that hold the word."""
    one("CHECKPOINT"); path = one("SELECT pg_relation_filepath(%s)", rel)[0]; hit = lambda fs: sum(word.encode() in open(f, "rb").read() for f in fs if os.path.isfile(f))
    return {"relation": hit(glob.glob(f"{VOL}/{path}*")), "wal": hit(glob.glob(f"{VOL}/pg_wal/*"))}
size = lambda r: one("SELECT pg_relation_size(%s)", r)[0]
lsn = lambda: one("SELECT pg_wal_lsn_diff(pg_current_wal_lsn(), '0/0')::bigint")[0]
def fill(table="passages"):
    with connect() as c, c.cursor() as cur, cur.copy(f"COPY {table} FROM STDIN") as cp:
        for l in open(f"{data}/corpus.jsonl"): x = json.loads(l); cp.write_row((x["id"], x["file"], x["base"], x["text"]))
def drop(): sh("sync; echo 3 > /proc/sys/vm/drop_caches")
def ready():
    """First start writes the tuning and restarts; wait for that."""
    end = time.time() + 180
    while "PostgreSQL init process complete" not in sh("docker logs pdb 2>&1", False) and time.time() < end: time.sleep(0.5)
    connect().close()

def main():
    start(); ready(); emit("version", {"search": one("SELECT extversion FROM pg_extension WHERE extname='pg_search'")[0], "pgvector": one("SELECT extversion FROM pg_extension WHERE extname='vector'")[0], "pg": one("SHOW server_version")[0], "so_bytes": int(sh("docker exec pdb sh -c 'stat -c %s $(pg_config --pkglibdir)/pg_search.so'")), "vector_so_bytes": int(sh("docker exec pdb sh -c 'stat -c %s $(pg_config --pkglibdir)/vector.so'")),
        "settings": dict(rows("SELECT name, setting || coalesce(unit,'') FROM pg_settings WHERE name IN ('shared_buffers','work_mem','maintenance_work_mem','max_parallel_workers_per_gather','max_parallel_maintenance_workers','effective_cache_size','max_connections')"))})
    one("CREATE TABLE passages (id bigint PRIMARY KEY, file int, base int, body text)"); one("CREATE INDEX ON passages(file)"); t = time.time(); fill(); copy = round(time.time() - t, 1); w = lsn()
    with Peak() as p: b = timed("CREATE INDEX ix ON passages USING paradedb (id, file, base, (body::pdb.whitespace))")
    n = sum(1 for _ in open(f"{data}/corpus.jsonl")); wal = lsn() - w; v = timed("VACUUM ANALYZE passages")
    emit("build", {"copy_s": copy, "index_s": b, "vacuum_s": v, **p.out(), "index_bytes": size("ix"), "heap_bytes": size("passages"), "wal_bytes_of_index_build": wal, "docs": one("SELECT count(*) FROM passages WHERE id @@@ pdb.all()")[0], "corpus_lines": n, **seg_sum()})
    for name, q, a in (("all", ALL, (qs[2]["text"],)), ("based", BASED, (qs[2]["text"], qs[2]["bases"]))): emit("plan_" + name, [r[0] for r in rows("EXPLAIN (ANALYZE, VERBOSE) " + q.format(t="passages"), *a)])
    sh("docker stop -t 60 pdb"); t = time.time(); sh("docker start pdb"); c = connect(); search(c, qs[0], False); emit("open", {"seconds_server_start_to_first_answer": round(time.time() - t, 3), "idle": mem()}); c.close()
    t = time.time(); c = connect(); conn = time.time() - t; f = search(c, qs[1], False)[0]; g = search(c, qs[1], False)[0]; emit("new_connection_ms", {"connect": round(conn * 1000, 1), "first_search": round(f, 1), "second": round(g, 1)}); c.close()
    bench("search")
    sh("docker stop -t 60 pdb"); drop(); sh("docker start pdb"); c = connect(); ms = [search(c, q, False)[0] for q in qs[:50]]; emit("cold", {"first50_p50": pct(ms, .5), "first50_p95": pct(ms, .95), "max": round(max(ms), 1)}); c.close()
    # small memory
    sh("docker stop -t 60 pdb"); drop(); start("-m 512m --memory-swap 512m", "-c shared_buffers=128MB -c work_mem=15MB -c maintenance_work_mem=64MB")
    try: bench("small512")
    except Exception as e: emit("small512_fail", str(e)[:400])
    emit("small512_state", sh("docker inspect -f '{{.State.OOMKilled}} {{.State.Running}}' pdb") + " log: " + sh("docker logs pdb 2>&1 | grep -iE 'kill|crash|terminat' | tail -3", False)); start(); connect().close()
    # statistics after a filter and score of deleted
    out = {"before": [count("marker000123"), count("marker000222"), one("SELECT count(*) FROM passages")[0]]}
    for k in (1, 100):
        w = lsn(); t = time.time(); one("DELETE FROM passages WHERE file >= 123 AND file < %s", 123 + k); hid = round(time.time() - t, 3); a = (count("marker000123"), count("marker000222")); s0 = seg_sum(); v = timed("VACUUM passages"); s1 = seg_sum()
        out[f"delete_{k}"] = {"hidden_s": hid, "marker123_222": a, "rows": one("SELECT count(*) FROM passages")[0], "index_before_vacuum": s0, "vacuum_s": v, "index_after_vacuum": s1, "wal_bytes": lsn() - w, "index_bytes": size("ix")}
    emit("delete", out)
    word = "zlpvbskchfptkqwfxkbjrlhqhdgzzsggbbjjhhmn"; base_row = json.loads(open(f"{data}/corpus.jsonl").readline()); w0 = lsn(); st = []
    def note(what, sec=None): st.append({"after": what, "seconds": sec, "found_by_search": count(word), "raw_heap": raw(word, "passages"), "raw_index": raw(word, "ix"), "index": seg_sum()})
    with connect() as c: c.execute("INSERT INTO passages SELECT 90000000 + g, 999998, 3, 'filler' || g || ' words around the special one' FROM generate_series(1, 3000) g"); c.execute("INSERT INTO passages VALUES (99999999, 999999, 3, %s)", (base_row["text"] + " " + word,))
    note("insert"); note("vacuum 0", timed("VACUUM passages")); note("delete", timed("DELETE FROM passages WHERE file = 999999"))
    for k in range(1, 4): note(f"vacuum {k}", timed("VACUUM passages")); time.sleep(3)
    note("vacuum full heap and all indexes", timed("VACUUM FULL passages")); note("wal switch and checkpoint", timed("SELECT pg_switch_wal()"))
    emit("canary", st); one("DELETE FROM passages WHERE file = 999998"); emit("rebuild", {"reindex_concurrently_s": timed("REINDEX INDEX CONCURRENTLY ix"), "reindex_s": timed("REINDEX INDEX ix"), "index_bytes": size("ix")}); one("VACUUM ANALYZE passages")
    # fresh while searching
    new = [json.loads(l) for l in open(f"{data}/new_file.jsonl")]; stop, phase, lat = [False], [0], [[], [], [], []]
    def loop(k):
        c = connect(); i = k * 60
        while not stop[0]: p = phase[0]; lat[p].append(search(c, qs[i % len(qs)], False)[0]); i += 1
        c.close()
    th = [threading.Thread(target=loop, args=(k,)) for k in range(8)]; [x.start() for x in th]; time.sleep(4); phase[0] = 1; mark = f"marker{new[0]['file']:06d}"; t = time.time()
    with psycopg.connect(DSN) as c, c.cursor() as cur: add(cur, new)
    ins = time.time() - t
    while count(mark) < 4 and time.time() - t < 30: pass
    found = time.time() - t; n = count(mark); time.sleep(3); phase[0] = 2; t = time.time(); each = []
    for f in range(100):
        s = time.time()
        with psycopg.connect(DSN) as c, c.cursor() as cur: add(cur, [{**x, "id": 50_000_000 + f * 100 + i} for i, x in enumerate(new)], 20000 + f)
        each.append((time.time() - s) * 1000)
    many = time.time() - t; phase[0] = 3; time.sleep(4); stop[0] = True; [x.join() for x in th]
    show = lambda v: {"n": len(v), "p50": pct(v, .5), "p95": pct(v, .95), "max": round(max(v), 1)} if v else None
    emit("fresh", {"found": n, "insert_commit_s": round(ins, 3), "found_s": round(found, 3), "before": show(lat[0]), "during_one_file": show(lat[1]), "during_100_files": show(lat[2]), "after": show(lat[3]), "hundred_files_s": round(many, 2), "ms_per_file": show(each), "index": seg_sum()})
    # crash
    runs = []; random.seed(7)
    for k in range(8):
        done = [-1]; stop = [False]
        def writer():
            f = 0
            try:
                with psycopg.connect(DSN) as c:
                    while not stop[0]:
                        with c.cursor() as cur: add(cur, [{**x, "id": 60_000_000 + k * 1_000_000 + f * 100 + i} for i, x in enumerate(new)], 30000 + k, f" crash{k:02d}x{f:05d}")
                        c.commit(); done[0] = f; f += 1
            except psycopg.Error: pass
        th = threading.Thread(target=writer); th.start(); time.sleep(random.uniform(0.5, 3)); sh("docker kill -s KILL pdb"); stop[0] = True; th.join(); t = time.time(); sh("docker start pdb"); connect().close(); up = round(time.time() - t, 2)
        lost = sum(count(f"crash{k:02d}x{f:05d}") != 40 for f in range(done[0] + 1)); ok = rows("SELECT check_name, passed FROM pdb.verify_index('ix', heapallindexed := true)")
        runs.append({"committed_files": done[0] + 1, "lost": lost, "restart_s": up, "verify_ok": all(r[1] for r in ok), "marker500": count("marker000500")})
    emit("crash", runs)
    # one partition per base, each with its own index
    one("CREATE TABLE pp (id bigint, file int, base int, body text) PARTITION BY LIST (base)")
    for b in range(20): one(f"CREATE TABLE pp{b} PARTITION OF pp FOR VALUES IN ({b})")
    fill("pp"); t = timed("CREATE INDEX pix ON pp USING paradedb (id, file, base, (body::pdb.whitespace))"); one("VACUUM ANALYZE pp"); kids = [r[0] for r in rows("SELECT inhrelid::regclass::text FROM pg_inherits WHERE inhparent = 'pix'::regclass")]
    emit("per_base_build", {"index_s": t, "indexes": len(kids), "bytes": sum(size(k) for k in kids)}); single = [q for q in qs if len(q["bases"]) == 1]
    bench("per_base_search", (("based", True),), "pp", (1, 8, 25), single); w = lsn(); d = timed("DELETE FROM pp WHERE base = 3 AND file = 123"); f = timed("VACUUM FULL pp3"); emit("per_base_delete", {"delete_s": d, "vacuum_full_partition_s": f, "wal_bytes": lsn() - w, "marker": count("marker000123", "pp"), "rows": one("SELECT count(*) FROM pp3")[0]})
    # index cut into segments by base (beta option)
    one("DROP TABLE pp"); one("TRUNCATE passages"); one("DROP INDEX ix"); fill(); t = timed("CREATE INDEX ix ON passages USING paradedb (id, file, base, (body::pdb.whitespace)) WITH (partition_by = 'base', target_segment_count = 20)"); one("VACUUM ANALYZE passages")
    emit("cut_by_base_build", {"index_s": t, "bytes": size("ix"), **seg_sum()}); bench("cut_by_base_search"); emit("log_errors", sh("docker logs pdb 2>&1 | grep -E 'ERROR|PANIC|FATAL' | sort | uniq -c | sort -rn | head -15", False).splitlines())

def vectors():
    import numpy as np
    from pgvector.psycopg import register_vector
    from pgvector import Vector
    V = np.fromfile(f"{data}/vec.f32", "<f4").reshape(-1, 1024); Q = np.fromfile(f"{data}/q.f32", "<f4").reshape(-1, 1024); T = np.fromfile(f"{data}/truth.u32", "<u4").reshape(-1, 150)
    start(); ready(); one("CREATE TABLE vecs (id int PRIMARY KEY, base int, v vector(1024))"); c = connect(); register_vector(c); t = time.time()
    with c.cursor() as cur, cur.copy("COPY vecs FROM STDIN WITH (FORMAT BINARY)") as cp:
        cp.set_types(["int4", "int4", "vector"])
        for i, v in enumerate(V): cp.write_row((i, i % 20, v))
    emit("vec_load", {"seconds": round(time.time() - t, 1), "table_bytes": one("SELECT pg_table_size('vecs')")[0], "rows": one("SELECT count(*) FROM vecs")[0]}); one("VACUUM ANALYZE vecs")
    TB = {}
    for i, q in enumerate(Q): s = V[3::20] @ q; TB[i] = set((np.argsort(-s, kind="stable")[:150] * 20 + 3).tolist())
    def run(name, sql, setup=()):
        for based in (False, True):
            c = connect(); register_vector(c); [c.execute(s) for s in setup]; text = sql.replace("WHERE", "WHERE base = 3" if based else ""); ms, hit, got = [], 0, 0
            for p in range(2):
                for i, q in enumerate(Q):
                    s = time.perf_counter(); r = c.execute(text, (Vector(q),)).fetchall()
                    if p: ms.append((time.perf_counter() - s) * 1000); hit += len({x[0] for x in r} & (TB[i] if based else set(T[i].tolist()))); got += len(r)
            plan = [x[0].strip()[:60] for x in c.execute("EXPLAIN " + text, (Vector(Q[0]),)).fetchall()][:6]; emit("vec_search", {"kind": name, "one_base": based, "recall150": round(hit / 15000, 4), "rows": got / 100, "p50": pct(ms, .5), "p95": pct(ms, .95), "plan": plan, "all_processes": mem()}); c.close()
    full = "SELECT id FROM vecs WHERE ORDER BY v <=> %s LIMIT 150"
    run("exact, 2 extra workers", full); run("exact, 1 process", full, ["SET max_parallel_workers_per_gather = 0"])
    one("CREATE TABLE hv (id int, base int, v halfvec(1024) NOT NULL)"); one("ALTER TABLE hv ALTER COLUMN v SET STORAGE PLAIN"); one("INSERT INTO hv SELECT id, base, v::halfvec(1024) FROM vecs"); one("VACUUM ANALYZE hv"); emit("halfvec_table", {"bytes": one("SELECT pg_table_size('hv')")[0]})
    plain = "SELECT id FROM hv WHERE ORDER BY v <=> %s::halfvec(1024) LIMIT 150"
    run("exact halfvec in line, 2 extra workers", plain); run("exact halfvec in line, 1 process", plain, ["SET max_parallel_workers_per_gather = 0"])
    with Peak() as p: b = timed("CREATE INDEX vp ON vecs USING paradedb (id, base, v vector_cosine_ops)")
    emit("vec_build", {"kind": "paradedb ivf", "seconds": b, "bytes": size("vp"), **p.out()}); one("VACUUM ANALYZE vecs")
    for k in (25, 100, 200, 400): run(f"paradedb ivf probe {k}", full, [f"SET paradedb.vector_cluster_max_probe = {k}"])
    one("DROP INDEX vp")
    with Peak() as p: b = timed("CREATE INDEX vh ON vecs USING hnsw ((v::halfvec(1024)) halfvec_cosine_ops)")
    emit("vec_build", {"kind": "pgvector hnsw halfvec", "seconds": b, "bytes": size("vh"), **p.out()}); half = "SELECT id FROM vecs WHERE ORDER BY v::halfvec(1024) <=> %s::halfvec(1024) LIMIT 150"
    for k in (150, 400): run(f"pgvector hnsw ef {k}", half, [f"SET hnsw.ef_search = {k}", "SET hnsw.iterative_scan = strict_order"])

def crash():
    start(); ready(); one("CREATE TABLE passages (id bigint PRIMARY KEY, file int, base int, body text)"); one("CREATE INDEX ON passages(file)"); fill(); one("CREATE INDEX ix ON passages USING paradedb (id, file, base, (body::pdb.whitespace))"); one("VACUUM ANALYZE passages")
    new = [json.loads(l) for l in open(f"{data}/new_file.jsonl")]; n0 = one("SELECT count(*) FROM passages")[0]; runs = []; random.seed(int(sys.argv[3])); total = 0
    check = lambda: [(r[0].split(": ")[1], (r[2] or "")[:260]) for r in rows("SELECT * FROM pdb.verify_index('ix', heapallindexed := true)") if not r[1]]
    for k in range(30):
        done = [-1]; stop = [False]
        def writer():
            f = 0
            try:
                with psycopg.connect(DSN) as c:
                    while not stop[0]:
                        with c.cursor() as cur: add(cur, [{**x, "id": 60_000_000 + k * 1_000_000 + f * 100 + i} for i, x in enumerate(new)], 30000 + k, f" crash{k:02d}x{f:05d}")
                        c.commit(); done[0] = f; f += 1
            except psycopg.Error: pass
        th = threading.Thread(target=writer); th.start(); time.sleep(random.uniform(0.3, 3)); sh("docker kill -s KILL pdb"); stop[0] = True; th.join(); sh("docker start pdb"); connect().close()
        lost = sum(count(f"crash{k:02d}x{f:05d}") != 40 for f in range(done[0] + 1)); half = count(f"crash{k:02d}x{done[0] + 1:05d}"); bad = check(); r = {"committed": done[0] + 1, "lost": lost, "unfinished_file_rows": half, "failed_checks": bad}
        if bad:
            tag = f"crash{k:02d}x{done[0] + 1:05d}"; r["wrong_rows"] = one("SELECT count(*) FROM (SELECT body FROM passages WHERE body ||| %s::text) t WHERE body NOT LIKE %s", tag, f"%{tag}%")[0]
            one("VACUUM passages"); r["failed_after_vacuum"] = check()
        total += done[0] + 1 + (half == 40); r["rows_ok"] = one("SELECT count(*) FROM passages")[0] == n0 + total * 40; runs.append(r)
    emit("crash30", {"rounds": len(runs), "committed_files": sum(r["committed"] for r in runs), "lost_files": sum(r["lost"] for r in runs), "rounds_with_failed_check": [r for r in runs if r["failed_checks"]], "still_failed_after_vacuum": sum(bool(r.get("failed_after_vacuum")) for r in runs), "rows_ok": all(r["rows_ok"] for r in runs), "half_written": sorted({r["unfinished_file_rows"] for r in runs})})

def standby():
    start("--network-alias pdb --network kbnet"); ready(); one("CREATE TABLE passages (id bigint PRIMARY KEY, file int, base int, body text)"); fill(); one("CREATE INDEX ix ON passages USING paradedb (id, file, base, (body::pdb.whitespace))")
    sh("docker exec pdb sh -c 'echo host replication all all trust >> $PGDATA/pg_hba.conf'"); one("SELECT pg_reload_conf()")
    sh(f"docker run --rm --network kbnet -e PGPASSWORD=x -v sbvol:/sb --user root {IMAGE} sh -c 'chown postgres /sb && gosu postgres pg_basebackup -h pdb -U postgres -D /sb/d -R -X stream && chmod 700 /sb/d'"); sh(f"docker run -d --name sb --network kbnet --shm-size=1g -v sbvol:/sb -e PGDATA=/sb/d --user postgres --entrypoint postgres {IMAGE} -D /sb/d"); time.sleep(10)
    q = lambda s: (lambda r: (r.stdout + r.stderr).strip()[:700])(subprocess.run(["docker", "exec", "sb", "psql", "-U", "postgres", "-Atc", s], capture_output=True, text=True)); find = "SELECT count(*) FROM passages WHERE body ||| 'marker000123'"
    out = {"primary": count("marker000123"), "standby_in_recovery": q("SELECT pg_is_in_recovery()"), "standby_rows": q("SELECT count(*) FROM passages"), "standby_search": q(find)}; q("SELECT pg_promote()"); time.sleep(3)
    out["promoted_search"] = q(find); t = time.time(); out["reindex"] = q("REINDEX INDEX ix"); out["reindex_s"] = round(time.time() - t, 2); out["after_reindex"] = q(find); emit("standby", out)
{"main": main, "vectors": vectors, "standby": standby, "crash": crash}[step]()
