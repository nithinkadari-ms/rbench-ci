os.environ["VB_ROWS"] = "60000"
machine(); fetch([0]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_start(); ours("load", 0, must=True)
A = {"VB_ASK": "600", "VB_SECS": "4"}
ours("exact", 1, env=A); ours("first", 3000, 1, env=A); ours("run", 1500, 1, env=A); cold(lambda env: ours("run", 1500, 1, env=env))
for c in ("signs", "RR1536_RaBitQ", "RR1536_RaBitQfs", "RR1536_RaBitQfs2", "RR1536_RaBitQfs4", "RR1536_RaBitQ4", "HNSW32_SQfp16", "HNSW32_RaBitQ4@L2", "IVF256_SQfp16", "RR1536_IVF256_RaBitQfs4"): fa("build", c, 0)
for c in ("signs", "RR1536_RaBitQ", "RR1536_RaBitQfs", "RR1536_RaBitQfs2", "RR1536_RaBitQfs4", "RR1536_RaBitQ4"): fa("run", c, 1, {"k": 1500, "qb": 8}, env=A)
fa("run", "HNSW32_SQfp16", 1, {"k": 100, "ef": 200}, env=A); fa("run", "HNSW32_RaBitQ4@L2", 1, {"k": 300, "ef": 400}, env=A); fa("run", "IVF256_SQfp16", 1, {"k": 100, "nprobe": 32}, env=A); fa("run", "RR1536_IVF256_RaBitQfs4", 1, {"k": 300, "nprobe": 32, "look": 1, "qb": 8}, env=A)
L = {}
fa("build", "RR1536_RaBitQfs4", 0, 1020); fa("life", "RR1536_RaBitQfs4", {"k": 300, "look": 1, "qb": 8}, 200); fa("build", "HNSW32_SQfp16", 0, 1020); fa("life", "HNSW32_SQfp16", {"k": 100, "ef": 200}, 200); killed("fa", 3, "RR1536_RaBitQfs4")
ours("life", 1500, 200)
