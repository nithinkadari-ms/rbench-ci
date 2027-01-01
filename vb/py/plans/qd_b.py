def truth0():
    """The exact best 100 of set 0 for the 7,080 judged questions, by numpy, without any code of the Rust programs; equal products by place."""
    import numpy as np
    q = np.concatenate([np.fromfile(f"give/set{k}/q.f32", np.float32).reshape(-1, 1536) for k in range(5)]); v = np.memmap("set0/v.f32", np.float32, "r").reshape(-1, 1536); P = np.full((len(q), 100), -9, np.float32); I = np.zeros((len(q), 100), np.int64)
    for a in range(0, len(v), 25000):
        d = q @ np.ascontiguousarray(v[a:a + 25000]).T; top = np.argpartition(-d, 100, axis=1)[:, :100]; p2 = np.concatenate([P, np.take_along_axis(d, top, 1)], 1); i2 = np.concatenate([I, top + a], 1); o = np.lexsort((i2, -p2), axis=1)[:, :100]; P = np.take_along_axis(p2, o, 1); I = np.take_along_axis(i2, o, 1)
    I.astype(np.uint32).tofile("truth0.u32"); note(step="exact answer", questions=len(q))
machine(); fetch([0, 1, 2, 3, 4]); truth0(); PG = "pgvector/pgvector:0.8.0-pg17"; pg_new(PG, "pg17"); note(step="seed", seed=SEED)
def qd(b, *a, **k): return step([f"bin/{b}", *map(str, a)], **k)
for k in range(5): qd("qd3", "load", k, "file", must=True); os.remove(f"set{k}/v.f32") if k else None
# The candidates of every way, bit for bit, and faults made on purpose.
for s in (1, 5):
    for w, m in (("plain", 1), ("v3", 1), ("best", 1), ("best+split", 1), ("best+batch", 11), ("best+split+batch", 3), ("best+split+batch+share8", 3), ("v3+glance", 1), ("best+glance", 1), ("best+glance+split+batch+share8", 3)): qd("qd", "same", w, s, m)
    for f in ("part", "cut", "swap"): qd("qd", "same", "best+split+batch+share8", s, 3, env={"QD_FAULT": f, "VB_ASK": "600"})
# The program of 31 December itself: its numbers must come back.
for s in (1, 5): st("run", "none", s, env=fresh())
def way(b, w, h, s, m): return lambda e: qd(b, "scan", w, h, s, m, env=e)
ONE = [("qd3", "today"), ("qd", "today"), ("qd", "best"), ("qd", "best+glance"), ("qd", "best+glance+split"), ("qd", "best+glance+split+share8")]
MANY = [("qd3", "today"), ("qd", "best+glance"), ("qd", "best+glance+batch"), ("qd", "best+glance+batch+onelook"), ("qd", "best+glance+split+batch+onelook"), ("qd", "best+glance+split+batch+onelook+share8")]
for s in (5, 1):
    for h in ("none", "read"): rounds([way(b, w, h, s, 1) for b, w in ONE], seed=SEED + s + len(h))
    for m in (3, 11): rounds([way(b, w, "none", s, m) for b, w in MANY], seed=SEED + 10 * m + s)
# The answers after the exact look: the same sum for every way.
for s in (1, 5):
    for w, m in (("today", 1), ("best+split+batch+onelook+share8", 3), ("best+glance+split+share8", 1), ("best+glance+split+batch+onelook+share8", 11)): qd("qd", "scan", w, "none", s, m, env={"VB_DO": "accuracy"})
    for w in ("today", "best+glance+split+share8"): qd("qd", "scan", w, "read", s, 1, env={"VB_DO": "accuracy"})
