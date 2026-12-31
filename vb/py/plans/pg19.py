machine(); fetch([0, 1, 2, 3, 4]); ours("truth", "-", 7080, "truth0.u32", must=True)
IM = {"17": ("pgvector/pgvector:0.8.0-pg17", "pg17"), "19": ("pgvector/pgvector:1.0.0-pg19", "pg19")}
def use(v): pg_new(*IM[v]); note(step="database", version=v)
for k in range(5):
    for v in ("17", "19"): use(v); ours("load", k, must=True); flow("prepare", k, "codes deep half_in", must=True); pg_stop()
    os.remove(f"set{k}/v.f32") if k else None
W = [("signs", 0, 0, 3000, "today"), ("codes", 6000, 0, 500, "today"), ("codes", 6000, 0, 500, "half_in"), ("codes", 6000, 0, 500, "half_in.ahead", 64), ("codes", 6000, 1000, 150, "half_in")]
for sets in (5, 1):
    for r in range(3):
        for v in (("17", "19") if r % 2 == 0 else ("19", "17")):
            use(v); [flow("run", w[0], sets, *w[1:], env=fresh({"VB_TAG": v})) for w in (W[r:] + W[:r])]; pg_stop()
for v in ("17", "19"): use(v); [flow("run", w[0], 1, *w[1:], env={"VB_DO": "accuracy", "VB_ASK": "1420", "VB_TAG": v}) for w in (W[0], W[1], W[2])]; [cold(lambda env: flow("run", w[0], 5, *w[1:], env={**env, "VB_TAG": v})) for w in (W[0], W[2])]; pg_stop()
