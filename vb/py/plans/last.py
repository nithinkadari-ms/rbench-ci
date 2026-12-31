machine(); fetch([0, 1, 2, 3, 4]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_new("pgvector/pgvector:0.8.0-pg17", "pg17")
for k in range(5): ours("load", k, must=True); flow("prepare", k, "codes deep full_in", must=True); os.remove(f"set{k}/v.f32") if k else None
W = [("signs", 0, 0, 3000, "today"), ("signs", 0, 0, 1500, "today"), ("codes", 6000, 0, 1000, "full_in.bitmap", 16), ("codes", 6000, 1000, 150, "full_in.bitmap", 16)]
def way(w, sets): return lambda e: flow("run", w[0], sets, *w[1:], env=e)
rounds([way(w, 5) for w in W]); rounds([way(w, 1) for w in W])
for s in (5, 1):
    for w in W: cold(lambda env: way(w, s)(env))
for w, s in ((W[2], 1), (W[2], 5), (W[3], 1), (W[3], 5)): way(w, s)({"VB_DO": "accuracy"})
