machine(); fetch([0, 1, 2, 3, 4]); ours("truth", "-", 7080, "truth0.u32", must=True)
IM = {"17": ("pgvector/pgvector:0.8.0-pg17", "pg17"), "19 workers": ("pgvector/pgvector:1.0.0-pg19", "pg19", "4GB", ("-c", "io_method=worker", "-c", "io_min_workers=8", "-c", "io_max_workers=16")), "19 uring": ("pgvector/pgvector:1.0.0-pg19", "pg19", "4GB", ("-c", "io_method=io_uring"), ("--security-opt", "seccomp=unconfined"))}
def use(v):
    try: pg_new(*IM[v])
    except SystemExit:
        if v != "19 workers": raise
        pg_new(*IM[v][:3], ("-c", "io_method=worker", "-c", "io_workers=16")); note(step="workers set the older way")
def sql(t): return subprocess.run(["docker", "exec", "pg", "psql", "-U", "postgres", "-h", "localhost", "-Atc", t], capture_output=True, text=True).stdout.strip()
for k in range(5):
    for v in ("17", "19 uring"): use(v); ours("load", k, must=True); flow("prepare", k, "codes deep full_in", must=True); sql("TRUNCATE leaves"); pg_stop()
    os.remove(f"set{k}/v.f32") if k else None
for v in IM: use(v); note(step="settings", version=v, server=sql("SHOW server_version"), io_method=sql("SHOW io_method"), workers=sql("SELECT string_agg(name || '=' || setting, ' ') FROM pg_settings WHERE name LIKE 'io_%worker%'")); flow("plan"); pg_stop()
W = [("codes", 6000, 0, 1000, "full_in.ahead", 64), ("codes", 6000, 0, 1000, "full_in.bitmap", 64), ("codes", 6000, 1000, 150, "full_in.bitmap", 64)]
vs = list(IM)
for r in range(3):
    for i in range(3): v = vs[(i + r) % 3]; use(v); [flow("run", w[0], 5, *w[1:], env=fresh({"VB_TAG": v})) for w in (W[r:] + W[:r])]; pg_stop()
for v in vs: use(v); [cold(lambda env: flow("run", w[0], 5, *w[1:], env={**env, "VB_TAG": v})) for w in W]; pg_stop()
