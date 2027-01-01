def truth0():
    """The exact best 100 of set 0 for the 7,080 judged questions, by numpy, without any code of the Rust programs; equal products by place."""
    import numpy as np
    q = np.concatenate([np.fromfile(f"give/set{k}/q.f32", np.float32).reshape(-1, 1536) for k in range(5)]); v = np.memmap("set0/v.f32", np.float32, "r").reshape(-1, 1536); P = np.full((len(q), 100), -9, np.float32); I = np.zeros((len(q), 100), np.int64)
    for a in range(0, len(v), 25000):
        d = q @ np.ascontiguousarray(v[a:a + 25000]).T; top = np.argpartition(-d, 100, axis=1)[:, :100]; p2 = np.concatenate([P, np.take_along_axis(d, top, 1)], 1); i2 = np.concatenate([I, top + a], 1); o = np.lexsort((i2, -p2), axis=1)[:, :100]; P = np.take_along_axis(p2, o, 1); I = np.take_along_axis(i2, o, 1)
    I.astype(np.uint32).tofile("truth0.u32"); note(step="exact answer", questions=len(q))
machine(); fetch([0]); truth0(); PG = "pgvector/pgvector:0.8.0-pg17"; pg_new(PG, "pg17"); note(step="seed", seed=SEED)
def qd(b, *a, **k): return step([f"bin/{b}", *map(str, a)], **k)
qd("qd3", "load", 0, "file", must=True)
for b in ("qd", "qd3"):
    for w, m in (("plain", 1), ("v3", 1), ("best", 1), ("best+split", 1), ("best+split+batch", 3), ("best+split+batch+share8", 3)): qd(b, "same", w, 1, m, env={"VB_ASK": "2000"})
for f in ("part", "cut", "swap"): qd("qd", "same", "best+split+batch+share8", 1, 3, env={"QD_FAULT": f, "VB_ASK": "600"})
for w, m in (("today", 1), ("best+split+batch+share8", 3), ("best+split+batch+onelook+share8", 3)): qd("qd", "scan", w, "none", 1, m, env={"VB_DO": "accuracy"})
for b, w, m in (("qd3", "today", 1), ("qd", "today", 1), ("qd", "best", 1), ("qd", "best+split", 1), ("qd", "best+split+share8", 1), ("qd3", "today", 3), ("qd", "best+batch", 3), ("qd", "best+batch+onelook", 3), ("qd", "best+split+batch+onelook+share8", 3)): qd(b, "scan", w, "none", 1, m, env={"VB_SECS": "4"})
