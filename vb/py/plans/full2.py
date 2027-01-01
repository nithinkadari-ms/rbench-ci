"""Other files fill the database's disk while its log (max_wal_size 1 GB, the default) is still small; then files are loaded and four callers search.
With and without a stop that looks at the free disk. In the end the other files are removed: does the database come back, and is everything there?"""
import threading, struct, psycopg
machine(); DSN = "host=localhost user=postgres password=x connect_timeout=3"; D = 1536; IMG = "pgvector/pgvector:0.8.0-pg17"; rnd = random.Random(SEED)
def sh(c, ok=True): r = subprocess.run(c, shell=True, capture_output=True, text=True); assert not ok or r.returncode == 0, r.stderr[-200:]; return r.stdout.strip()
import numpy as np
V = np.random.default_rng(1).standard_normal((60, D), np.float32); V /= np.linalg.norm(V, axis=1, keepdims=True); VB = [struct.pack(">hh", D, 0) + v.astype(">f4").tobytes() for v in V]; Q = "[" + ",".join(f"{x:.5f}" for x in V[0]) + "]"
HEAD = b"PGCOPY\n\xff\r\n\0" + b"\0" * 8
def payload(first, with_code):
    out = [HEAD]
    for i in range(60):
        x = b"\1" * 200 if with_code else VB[i]; out.append(struct.pack(">hiqi", 2, 8, first + i, len(x)) + x)
    return b"".join(out) + struct.pack(">h", -1)
def trial(n, guard):
    sh("docker rm -f pg; sudo umount fullmnt; rm -f disk.img", False); mb = 4000; sh(f"truncate -s {mb}M disk.img; mkfs.ext4 -q -m 0 disk.img; mkdir -p fullmnt; sudo mount -o loop disk.img fullmnt; sudo chmod 777 fullmnt")
    sh(f"docker run -d --name pg --shm-size=2g -e POSTGRES_PASSWORD=x -e PGDATA=/data/db -p 5432:5432 -v {os.path.abspath('fullmnt')}:/data {IMG} -c shared_buffers=1GB -c max_wal_size=1GB -c max_connections=50"); pg_wait(); time.sleep(2)
    def put0(c, f):
        with c.transaction():
            for t, code in (("dsv_a", False), ("dsc_a", True)):
                with c.cursor().copy(f"COPY {t} FROM STDIN (FORMAT binary)") as w: w.write(payload(f * 60, code))
    with psycopg.connect(DSN, autocommit=True) as c:
        c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        for d in "ab": c.execute(f"CREATE TABLE dsv_{d} (id bigint PRIMARY KEY, v vector({D}) NOT NULL)"); c.execute(f"ALTER TABLE dsv_{d} ALTER v SET STORAGE PLAIN"); c.execute(f"CREATE TABLE dsc_{d} (id bigint PRIMARY KEY, code bytea NOT NULL)")
        c.execute("CREATE TABLE jobs (id bigint PRIMARY KEY, lease timestamptz)"); c.execute("INSERT INTO jobs VALUES (1, now())")
        for f in range(200, 400): put0(c, f)
        c.execute("CHECKPOINT")
    st = lambda: (lambda x: x.f_bavail * x.f_frsize)(os.statvfs("fullmnt")); left = rnd.randrange(150, 600); sh(f"fallocate -l {st() // 2**20 - left}M fullmnt/other"); wal0 = sh("sudo du -sm fullmnt/db/pg_wal | cut -f1")
    limit = mb * 2**20; over = 0.90 * limit; under = 0.85 * limit; stop = threading.Event(); paused = threading.Event(); first_error = [None]; S = []; J = []; looks = []; files = [0]; done = []; errors = [0]; kinds = {}; lock = threading.Lock()
    def used(c): return limit - st() + 2**30
    def put(c, d, f):
        with c.transaction():
            for t, code in ((f"dsv_{d}", False), (f"dsc_{d}", True)):
                with c.cursor().copy(f"COPY {t} FROM STDIN (FORMAT binary)") as w: w.write(payload(f * 60, code))
    def loader(k):
        c = None; f = k
        while not stop.is_set():
            try:
                if c is None or c.closed: c = psycopg.connect(DSN, autocommit=True)
                if guard:
                    t = time.time(); u = used(c); looks.append((time.time() - t) * 1000)
                    if u > over: paused.set()
                    if paused.is_set():
                        if u < under: paused.clear()
                        else: time.sleep(0.5); continue
                put(c, "ab"[f % 2], 1000 + f); f += 2; files[0] += 1; done.append(1000 + f - 2)
            except Exception as e:
                with lock: errors[0] += 1; first_error[0] = first_error[0] or time.time(); s = str(e).split("\n")[0][:70]; kinds[s] = kinds.get(s, 0) + 1
                c = None; time.sleep(0.5)
    def small(sql, into, pause):
        c = None; r = random.Random(into is S)
        while not stop.is_set():
            t = time.time()
            try:
                if c is None or c.closed: c = psycopg.connect(DSN, autocommit=True)
                sql(c, r); into.append((t, True, time.time() - t))
            except Exception: into.append((t, False, time.time() - t)); c = None; time.sleep(0.2)
            time.sleep(pause)
    look = lambda c, r: c.execute("SELECT id FROM dsv_a WHERE id = ANY(%s) ORDER BY v <=> %s::vector LIMIT 100", ([r.randrange(200 * 60, 400 * 60) for _ in range(300)], Q)).fetchall()
    lease = lambda c, r: c.execute("UPDATE jobs SET lease = now() WHERE id = 1")
    T = [threading.Thread(target=loader, args=(k,)) for k in (0, 1)] + [threading.Thread(target=small, args=(look, S, 0.01)) for _ in range(4)] + [threading.Thread(target=small, args=(lease, J, 0.2))]
    begin = time.time(); [t.start() for t in T]
    while time.time() - begin < 400 and not first_error[0] and not paused.is_set(): time.sleep(0.5)
    full = first_error[0] or time.time(); time.sleep(30)
    state = sh("docker inspect -f '{{.State.Status}}' pg", False); log = sh("docker logs pg 2>&1", False); panics = log.count("PANIC"); restarts = log.count("all server processes terminated")
    # The owner frees room by deleting a dataset.
    freed = None; began = time.time(); why = ""
    while time.time() - began < 30 and freed is None:
        try:
            if sh("docker inspect -f '{{.State.Status}}' pg", False) != "running": sh("docker start pg", False); time.sleep(3)
            with psycopg.connect(DSN, autocommit=True) as c: c.execute("DROP TABLE dsv_b, dsc_b"); c.execute(f"CREATE TABLE dsv_b (id bigint PRIMARY KEY, v vector({D}) NOT NULL)"); c.execute("CREATE TABLE dsc_b (id bigint PRIMARY KEY, code bytea NOT NULL)")
            freed = round(time.time() - began, 1)
        except Exception as e: why = str(e).split("\n")[0][:90]; time.sleep(1)
    before = files[0]; stop.set(); [t.join() for t in T]; again = None
    # The other files go; what is left of the database?
    sh("rm -f fullmnt/other"); back = None; t0 = time.time(); kept = None
    while time.time() - t0 < 60 and back is None:
        try:
            if sh("docker inspect -f '{{.State.Status}}' pg", False) != "running": sh("docker start pg", False); time.sleep(2)
            with psycopg.connect(DSN, autocommit=True) as c: kept = c.execute("SELECT count(*) FROM dsv_a").fetchone()[0]; back = round(time.time() - t0, 1)
        except Exception: time.sleep(1)
    want = 200 * 60 + sum(f % 2 == 0 for f in done) * 60
    def part(x, a, b): y = [i for i in x if a <= i[0] < b]; ms = sorted(i[2] * 1000 for i in y if i[1]); return {"ok": sum(i[1] for i in y), "failed": sum(not i[1] for i in y), "p95_ms": round(ms[int(len(ms) * .95)], 1) if ms else None}
    note(step="full disk, log still small", trial=n, guard=guard, disk_mb=mb, free_at_start_mb=left, log_at_start_mb=int(wal0), back_after_room_s=back, rows_missing_afterwards=None if kept is None else want - kept, seconds_to_full=round(full - begin), files_loaded=before, load_errors=errors[0], kinds=kinds, searches_before=part(S, 0, full), searches_30s_after=part(S, full, full + 30), leases_30s_after=part(J, full, full + 30), container_after_40s=state, panics=panics, crashes=restarts, dataset_deleted_after_s=freed, delete_error=why, files_loaded_after_delete=again, free_mb_at_end=int(sh("df -m --output=avail fullmnt | tail -1")), look_ms=[round(float(np.median(looks)), 2), round(max(looks), 1)] if looks else None)
for n in range(6):
    for g in rnd.sample([False, True], 2):
        try: trial(n, g)
        except Exception as e: note(step="trial failed", trial=n, guard=g, why=str(e)[-200:])
