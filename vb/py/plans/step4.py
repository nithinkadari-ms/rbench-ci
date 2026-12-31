machine(); fetch([0, 1, 2, 3, 4]); ours("truth", "-", 7080, "truth0.u32", must=True); PG = "pgvector/pgvector:0.8.0-pg17"; pg_new(PG, "pg17"); note(step="seed", seed=SEED)
for k in range(5): st("load", k, "table file", must=True); os.remove(f"set{k}/v.f32") if k else None
st("plan"); H = ("none", "mapped", "read", "table")
def way(h, sets): return lambda e: st("run", h, sets, env=e)
for s in (5, 1): rounds([way(h, s) for h in H], seed=SEED + s); colds([way(h, s) for h in H], seed=SEED + 10 + s)
for h in ("none", "read", "table"): way(h, 5)({"VB_DO": "accuracy"}); way(h, 1)({"VB_DO": "accuracy"})
# The same with 4 GB of memory for everything together: the database gets 1 GB of it.
pg_new(PG, "pg17", "1GB"); hog(4)
for s in (5, 1): rounds([way(h, s) for h in H], 2, {"VB_TAG": "4 GB"}, seed=SEED + 20 + s); colds([way(h, s) for h in H], 2, {"VB_TAG": "4 GB"}, seed=SEED + 30 + s)
let_go()
