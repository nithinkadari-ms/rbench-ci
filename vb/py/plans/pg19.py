machine(); fetch([0, 1, 2, 3, 4]); ours("truth", "-", 7080, "truth0.u32", must=True)
# Three databases, each with data of its own, all without page checksums (Postgres 19 turns them on by itself, 17 does not).
O = ("-e", "POSTGRES_INITDB_ARGS=--no-data-checksums")
IM = {"17, pgvector 0.8.0": ("pgvector/pgvector:0.8.0-pg17", "a"), "17, pgvector 1.0.0": ("pgvector/pgvector:1.0.0-pg17", "b"), "19, pgvector 1.0.0": ("pgvector/pgvector:1.0.0-pg19", "c")}
def use(v): pg_new(*IM[v], "4GB", (), O if v.startswith("19") else ())  # Postgres 17 knows no such switch and has none by itself
def sql(t): return subprocess.run(["docker", "exec", "pg", "psql", "-U", "postgres", "-h", "localhost", "-Atc", t], capture_output=True, text=True).stdout.strip()
for k in range(5):
    for v in IM: use(v); ours("load", k, must=True); flow("prepare", k, "codes full_in", must=True); sql("TRUNCATE leaves"); pg_stop()
    os.remove(f"set{k}/v.f32") if k else None
for v in IM: use(v); note(step="settings", version=v, server=sql("SHOW server_version"), checksums=sql("SHOW data_checksums"), pgvector=sql("SELECT extversion FROM pg_extension WHERE extname = 'vector'")); pg_stop()
W = [("codes", 6000, 0, 1000, "full_in.bitmap", 16), ("signs", 0, 0, 3000, "full_in.bitmap", 16)]; r = random.Random(5); jobs = [(v, w) for v in IM for w in W]
for t in range(3):
    r.shuffle(jobs)
    for v, w in jobs: use(v); flow("run", w[0], 5, *w[1:], env=fresh({"VB_TAG": v})); pg_stop()
for t in range(3):
    r.shuffle(jobs)
    for v, w in jobs: use(v); cold(lambda env: flow("run", w[0], 5, *w[1:], env={**env, "VB_TAG": v})); pg_stop()
