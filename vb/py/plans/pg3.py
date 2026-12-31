machine(); fetch([0, 1, 2, 3, 4]); ours("truth", "-", 7080, "truth0.u32", must=True); note(step="seed", seed=SEED)
# Three databases with data of their own, none with page checksums, so that the two causes are kept apart.
IM = {"17, pgvector 0.8.0": ("pgvector/pgvector:0.8.0-pg17", "a"), "17, pgvector 1.0.0": ("pgvector/pgvector:1.0.0-pg17", "b"), "19, pgvector 1.0.0": ("pgvector/pgvector:1.0.0-pg19", "c")}
def use(v): pg_new(*IM[v], "4GB", ("-c", "max_wal_size=1GB"), ("-e", "POSTGRES_INITDB_ARGS=--no-data-checksums") if v.startswith("19") else ())
def sql(t): return subprocess.run(["docker", "exec", "pg", "psql", "-U", "postgres", "-h", "localhost", "-Atc", t], capture_output=True, text=True).stdout.strip()
for k in range(5):
    for v in IM: use(v); st("load", k, must=True); pg_stop()
    os.remove(f"set{k}/v.f32") if k else None; note(step="disk", free_gb=shutil.disk_usage(".").free // 10**9)
for v in IM: use(v); note(step="settings", version=v, server=sql("SHOW server_version"), checksums=sql("SHOW data_checksums"), pgvector=sql("SELECT extversion FROM pg_extension WHERE extname = 'vector'"), io=sql("SHOW io_method")); st("plan"); pg_stop()
def way(v, s, k): return lambda e: (use(v), st("run", "none", s, k, env={**e, "VB_TAG": v}), pg_stop())
for s in (5, 1): rounds([way(v, s, k) for v in IM for k in (1000, 3000)], seed=SEED + s)
def cool(v, s): return lambda: (use(v), cold(lambda env: st("run", "none", s, 1000, env={**env, "VB_TAG": v})), pg_stop())
r = random.Random(SEED + 7)
for t in range(3):
    jobs = [cool(v, s) for v in IM for s in (5, 1)]; r.shuffle(jobs); [j() for j in jobs]
for v in IM: use(v); st("run", "none", 1, 1000, env={"VB_DO": "accuracy", "VB_TAG": v}); st("life", "none", 1000, env={"VB_TAG": v}); pg_stop()
