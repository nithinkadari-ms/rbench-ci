os.environ["VB_ROWS"] = "60000"
machine(); fetch([0]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_new("pgvector/pgvector:0.8.0-pg17", "pg17"); ours("load", 0, must=True); flow("prepare", 0, "codes deep half_out half_in full_in", must=True); flow("plan")
A = {"VB_ASK": "1400", "VB_SECS": "4"}
for w in (("signs", 1, 0, 0, 3000, "today"), ("signs", 1, 0, 0, 1500, "sorted"), ("codes", 1, 6000, 0, 500, "today"), ("codes", 1, 6000, 0, 500, "sorted"), ("codes", 1, 6000, 0, 500, "half_out"), ("codes", 1, 6000, 0, 500, "half_in"), ("codes", 1, 6000, 0, 500, "half_in.ahead", 64), ("codes", 1, 6000, 0, 500, "full_in"), ("codes", 1, 6000, 1000, 150, "today"), ("codes", 1, 6000, 1000, 150, "half_in.ahead", 64)): flow("run", *w, env=A)
rounds([lambda e: flow("run", "codes", 1, 6000, 0, 500, "today", env=e), lambda e: flow("run", "codes", 1, 6000, 1000, 150, "half_in", env=e)], 2, {"VB_SECS": "4"})
pg_stop(); pg_new("pgvector/pgvector:1.0.0-pg19", "pg19"); ours("load", 0, must=True); flow("prepare", 0, "codes deep half_in", must=True); flow("plan"); flow("run", "codes", 1, 6000, 0, 500, "today", env=A); flow("run", "codes", 1, 6000, 0, 500, "half_in.ahead", 64, env=A)
