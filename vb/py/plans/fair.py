machine(); fetch([0, 1, 2, 3, 4]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_new("pgvector/pgvector:0.8.0-pg17", "pg17")
for k in range(5): ours("load", k, must=True); flow("prepare", k, "codes deep full_in half_in", must=True); os.remove(f"set{k}/v.f32") if k else None
# Both ways of choosing candidates on both ways of storing the vectors, so that each piece can be read alone.
W = [("signs", 0, 0, 3000, "today"), ("signs", 0, 0, 3000, "today.loop"), ("signs", 0, 0, 1500, "today"), ("signs", 0, 0, 3000, "full_in.bitmap", 16), ("signs", 0, 0, 1500, "full_in.bitmap", 16), ("codes", 6000, 0, 1000, "today"), ("codes", 6000, 0, 1000, "full_in.bitmap", 16), ("codes", 6000, 0, 1000, "half_in.bitmap", 16), ("codes", 6000, 1000, 150, "full_in.bitmap", 16)]
def way(w, sets): return lambda e: flow("run", w[0], sets, *w[1:], env=e)
for s in (5, 1): rounds([way(w, s) for w in W], seed=s); colds([way(w, s) for w in W], seed=10 + s)
for w in (W[0], W[3], W[6], W[7], W[8]): way(w, 1)({"VB_DO": "accuracy"})
for w in (W[6], W[8]): way(w, 5)({"VB_DO": "accuracy"})
# Faults planted in the stored vectors and in the 4-bit file: the whole flow must show each.
for what, w in (("four", W[8]), ("half_in", W[7]), ("full_in", W[6]), ("leaves", W[0])): flow("spoil", what); note(step="after the fault in", what=what); way(w, 1)({"VB_DO": "accuracy", "VB_ASK": "2000", "VB_TAG": "spoiled " + what})
