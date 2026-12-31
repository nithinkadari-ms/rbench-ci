os.environ["VB_ROWS"] = "60000"
machine(); fetch([0, 1]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_new("pgvector/pgvector:0.8.0-pg17", "pg17"); [(ours("load", k, must=True), flow("prepare", k, "codes deep full_in half_in", must=True)) for k in (0, 1)]
W = [("signs", 0, 0, 3000, "today"), ("signs", 0, 0, 3000, "full_in.bitmap", 16), ("codes", 6000, 0, 1000, "today"), ("codes", 6000, 0, 1000, "full_in.bitmap", 16), ("codes", 6000, 0, 1000, "half_in.bitmap", 16), ("codes", 6000, 1000, 150, "full_in.bitmap", 16)]
def way(w, sets): return lambda e: flow("run", w[0], sets, *w[1:], env=e)
A = {"VB_ASK": "1400", "VB_SECS": "3"}; rounds([way(w, 1) for w in W], 2, {"VB_SECS": "3"}); colds([way(w, 1) for w in W[:2]], 2)
for w in W: way(w, 1)({**A, "VB_DO": "accuracy"})
for what, w in (("four", W[5]), ("half_in", W[4]), ("full_in", W[3]), ("leaves", W[0])): flow("spoil", what); way(w, 1)({"VB_DO": "accuracy", "VB_ASK": "1400", "VB_TAG": "spoiled " + what})
