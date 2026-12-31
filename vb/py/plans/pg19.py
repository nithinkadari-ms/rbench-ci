machine(); fetch([0, 1, 2, 3, 4])
# Two databases, each with data of its own, both without page checksums (Postgres 19 turns them on by itself; 17 has none and knows
# no switch for it). pgvector's version differs too: 0.8.0 is what we use, 1.0.0 is what 19 would come with.
IM = {"17, pgvector 0.8.0": ("pgvector/pgvector:0.8.0-pg17", "a"), "19, pgvector 1.0.0": ("pgvector/pgvector:1.0.0-pg19", "c")}
def use(v): pg_new(*IM[v], "4GB", ("-c", "max_wal_size=2GB"), ("-e", "POSTGRES_INITDB_ARGS=--no-data-checksums") if v.startswith("19") else ())
def sql(t): return subprocess.run(["docker", "exec", "pg", "psql", "-U", "postgres", "-h", "localhost", "-Atc", t], capture_output=True, text=True).stdout.strip()
for k in range(5):
    for v in IM: use(v); ours("load", k, must=True); flow("prepare", k, "codes full_in", must=True); sql("TRUNCATE leaves"); pg_stop()
    os.remove(f"set{k}/v.f32"); note(step="disk", free_gb=shutil.disk_usage(".").free // 10**9)
for v in IM: use(v); note(step="settings", version=v, server=sql("SHOW server_version"), checksums=sql("SHOW data_checksums"), pgvector=sql("SELECT extversion FROM pg_extension WHERE extname = 'vector'")); pg_stop()
W = [("codes", 6000, 0, 1000, "full_in.bitmap", 16), ("signs", 0, 0, 3000, "full_in.bitmap", 16)]; r = random.Random(5); jobs = [(v, w) for v in IM for w in W]
for t in range(3):
    r.shuffle(jobs)
    for v, w in jobs: use(v); flow("run", w[0], 5, *w[1:], env=fresh({"VB_TAG": v})); pg_stop()
for t in range(3):
    r.shuffle(jobs)
    for v, w in jobs: use(v); cold(lambda env: flow("run", w[0], 5, *w[1:], env={**env, "VB_TAG": v})); pg_stop()
