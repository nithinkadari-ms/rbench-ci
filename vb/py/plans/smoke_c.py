os.environ["VB_ROWS"] = "60000"
machine(); fetch([0]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_start(); ours("load", 0, must=True)
A = {"VB_ASK": "600", "VB_SECS": "4"}
for c in ("rq5", "rq1", "hnswsq", "pq", "flat"): lance("build", c, 0)
lance("run", "rq5", 1, 20, 0, 0, 1500, env=A); lance("run", "rq1", 1, 20, 10, 0, 100, env=A); lance("run", "hnswsq", 1, 20, 5, 300, 100, env=A); lance("run", "pq", 1, 20, 10, 0, 100, env=A); lance("run", "flat", 1, 0, 0, 0, 100, env=A)
lance("build", "rq5", 0, 1020); lance("life", "rq5", 9, 40, 10, 0, 200); killed("lance", 3, "rq5")
