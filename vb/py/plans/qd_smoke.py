machine(); fetch([0]); ours("truth", "-", 7080, "truth0.u32", must=True); PG = "pgvector/pgvector:0.8.0-pg17"; pg_new(PG, "pg17"); note(step="seed", seed=SEED)
def qd(b, *a, **k): return step([f"bin/{b}", *map(str, a)], **k)
qd("qd3", "load", 0, "file", must=True)
for b in ("qd", "qd3"):
    for w, m in (("plain", 1), ("v3", 1), ("best", 1), ("best+split", 1), ("best+split+batch", 3), ("best+split+batch+share8", 3)): qd(b, "same", w, 1, m, env={"VB_ASK": "2000"})
for f in ("part", "cut", "swap"): qd("qd", "same", "best+split+batch+share8", 1, 3, env={"QD_FAULT": f, "VB_ASK": "600"})
for w, m in (("today", 1), ("best+split+batch+share8", 3), ("best+split+batch+onelook+share8", 3)): qd("qd", "scan", w, "none", 1, m, env={"VB_DO": "accuracy"})
for b, w, m in (("qd3", "today", 1), ("qd", "today", 1), ("qd", "best", 1), ("qd", "best+split", 1), ("qd", "best+split+share8", 1), ("qd3", "today", 3), ("qd", "best+batch", 3), ("qd", "best+batch+onelook", 3), ("qd", "best+split+batch+onelook+share8", 3)): qd(b, "scan", w, "none", 1, m, env={"VB_SECS": "4"})
