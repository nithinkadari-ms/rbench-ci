machine(); fetch([0]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_start(); ours("load", 0, must=True)
S = {"VB_DO": "speed"}; C = {"VB_DO": "cold"}
ours("exact", 1, env=S); ours("run", 1500, 1); ours("run", 3000, 1); dk("twice", 1, 6000, 500, "look")
fa("build", "RR1536_RaBitQfs", 0); fa("run", "RR1536_RaBitQfs", 1, {"k": 500, "qb": 8, "look": 1})
cold(lambda env: ours("run", 1500, 1, env=env)); cold(lambda env: dk("twice", 1, 6000, 500, "look", env=env)); cold(lambda env: fa("run", "RR1536_RaBitQfs", 1, {"k": 500, "qb": 8, "look": 1}, env=env)); pg_stop()
lance("build", "rq5", 0); [lance("run", "rq5", 1, n, 5, 0, 100) for n in (100, 1000)]; drop(); lance("run", "rq5", 1, 1000, 5, 0, 100, env=C)
us("build", "f16-32-256", 0); [us("run", "f16-32-256", 1, e, 100) for e in (400, 800, 1600)]; drop(); us("run", "f16-32-256", 1, 800, 100, env=C)
fa("build", "HNSW32_SQfp16", 0); [fa("run", "HNSW32_SQfp16", 1, {"k": 100, "ef": e}) for e in (800, 1600)]
dk("mem", "s1-64-200", 1, "800,1500")
dk("disk-build", "64-200-384", 0); [dk("disk", "64-200-384", 1, l, 4, 0) for l in (400, 800, 1200)]; drop(); dk("disk", "64-200-384", 1, 800, 4, 0, env=C)
