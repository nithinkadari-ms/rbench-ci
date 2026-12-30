machine(); fetch([0]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_start(); ours("load", 0, must=True)
Z = {"VB_DO": "accuracy"}
ours("run", 1500, 1); ours("run", 3000, 1); dk("twice", 1, 6000, 500, "look"); dk("twice", 1, 6000, 300, "look")
for t in ("1000", "6000", "20000", "60000"): dk("twice", 1, 6000, 1500, env={**Z, "VB_TRAIN": t})
fa("build", "RR1536_RaBitQfs", 0); fa("run", "RR1536_RaBitQfs", 1, {"k": 500, "qb": 8, "look": 1}); fa("run", "RR1536_RaBitQfs", 1, {"k": 300, "qb": 8, "look": 1})
cold(lambda env: ours("run", 1500, 1, env=env)); cold(lambda env: fa("run", "RR1536_RaBitQfs", 1, {"k": 500, "qb": 8, "look": 1}, env=env)); cold(lambda env: dk("twice", 1, 6000, 500, "look", env=env))
