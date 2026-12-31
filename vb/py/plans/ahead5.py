machine(); fetch([0, 1, 2, 3, 4]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_new("pgvector/pgvector:0.8.0-pg17", "pg17")
for k in range(5): ours("load", k, must=True); flow("prepare", k, "codes deep full_in", must=True); os.remove(f"set{k}/v.f32") if k else None
flow("plan")
W = [("signs", 0, 0, 3000, "today"), ("codes", 6000, 0, 1000, "today"), ("codes", 6000, 0, 1000, "full_in.ahead", 64), ("codes", 6000, 0, 1000, "full_in.bitmap", 16), ("codes", 6000, 0, 1000, "full_in.bitmap", 128), ("codes", 6000, 1000, 150, "full_in.ahead", 64), ("codes", 6000, 1000, 150, "full_in.bitmap", 64)]
def way(w, sets): return lambda e: flow("run", w[0], sets, *w[1:], env={**e, "VB_TAG": f"ahead {w[5] if len(w) > 5 else 0}"})
rounds([way(w, 5) for w in W]); rounds([way(w, 1) for w in W])
for w in W: cold(lambda env: way(w, 5)(env))
way(W[4], 5)({"VB_DO": "accuracy", "VB_ASK": "1420"})
