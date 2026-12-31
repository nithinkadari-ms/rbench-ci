machine(); fetch([0, 1, 2, 3, 4]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_new("pgvector/pgvector:0.8.0-pg17", "pg17")
for k in range(5): ours("load", k, must=True); flow("prepare", k, "codes deep half_in full_in", must=True); os.remove(f"set{k}/v.f32") if k else None
flow("plan")
W = [("signs", 0, 0, 3000, "today"), ("signs", 0, 0, 1500, "today"), ("codes", 6000, 0, 500, "today"), ("codes", 6000, 0, 500, "sorted"), ("codes", 6000, 0, 500, "full_in"), ("codes", 6000, 0, 500, "full_in.ahead", 64), ("codes", 6000, 0, 500, "half_in"), ("codes", 6000, 0, 500, "half_in.ahead", 64), ("codes", 6000, 1000, 150, "today"), ("codes", 6000, 1000, 150, "half_in"), ("codes", 6000, 1000, 150, "half_in.ahead", 64)]
def way(w, sets): return lambda e: flow("run", w[0], sets, *w[1:], env=e)
rounds([way(w, 5) for w in W]); rounds([way(w, 1) for w in W])
for w in W: cold(lambda env: way(w, 5)(env))
for w in (W[0], W[2], W[5], W[8]): cold(lambda env: way(w, 1)(env))
