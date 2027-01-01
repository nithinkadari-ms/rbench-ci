machine(); fetch([0, 1, 2, 3, 4]); ours("truth", "-", 7080, "truth0.u32", must=True); PG = "pgvector/pgvector:0.8.0-pg17"; pg_new(PG, "pg17"); note(step="seed", seed=SEED)
def qd(b, *a, **k): return step([f"bin/{b}", *map(str, a)], **k)
for k in range(5): qd("qd3", "load", k, "file", must=True); os.remove(f"set{k}/v.f32") if k else None
# The candidates of every way, bit for bit, and faults made on purpose.
for s in (1, 5):
    for w, m in (("plain", 1), ("v3", 1), ("best", 1), ("best+split", 1), ("best+batch", 11), ("best+split+batch", 3), ("best+split+batch+share8", 3)): qd("qd", "same", w, s, m)
    for f in ("part", "cut", "swap"): qd("qd", "same", "best+split+batch+share8", s, 3, env={"QD_FAULT": f, "VB_ASK": "600"})
# The program of 31 December itself: its numbers must come back.
for s in (1, 5): st("run", "none", s, env=fresh())
def way(b, w, h, s, m): return lambda e: qd(b, "scan", w, h, s, m, env=e)
ONE = [("qd3", "today"), ("qd", "today"), ("qd", "v3"), ("qd", "best"), ("qd", "best+split"), ("qd", "best+split+share8")]
MANY = [("qd3", "today"), ("qd", "best"), ("qd", "best+batch"), ("qd", "best+batch+onelook"), ("qd", "best+split+batch+onelook"), ("qd", "best+split+batch+onelook+share8")]
for s in (5, 1):
    for h in ("none", "read"): rounds([way(b, w, h, s, 1) for b, w in ONE], seed=SEED + s + len(h))
    for m in (3, 11): rounds([way(b, w, "none", s, m) for b, w in MANY], seed=SEED + 10 * m + s)
# The answers after the exact look: the same sum for every way.
for s in (1, 5):
    for w, m in (("today", 1), ("best+split+share8", 1), ("best+split+batch+onelook+share8", 3), ("best+split+batch+onelook+share8", 11)): qd("qd", "scan", w, "none", s, m, env={"VB_DO": "accuracy"})
    for w in ("today", "best+split+share8"): qd("qd", "scan", w, "read", s, 1, env={"VB_DO": "accuracy"})
