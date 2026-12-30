machine(); fetch([0]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_start(); ours("load", 0, must=True)
Q = 1000
us("build", "f16-32-256", 0, 1020); us("life", "f16-32-256", 800, Q); os.environ["KILL_WITHIN"] = "3"; killed("us", 10, "f16-32-256"); us("build", "i8-16-128", 0, 1020); killed("us", 5, "i8-16-128", "safe")
dk("life", "s1-64-200", 1500, Q)
lance("build", "rq5", 0, 1020); lance("life", "rq5", 9, 200, 5, 0, Q); os.environ["KILL_WITHIN"] = "1"; subprocess.run("rm -rf ix/lance-rq5-9", shell=True); lance("build", "rq5", 0, 1020); killed("lance", 10, "rq5")
fa("build", "RR1536_RaBitQfs", 0, 1020); fa("life", "RR1536_RaBitQfs", {"k": 500, "look": 1, "qb": 8}, Q); fa("build", "RR1536_RaBitQfs", 0, 1020); killed("fa", 10, "RR1536_RaBitQfs"); fa("build", "HNSW32_SQfp16", 0, 1020); fa("life", "HNSW32_SQfp16", {"k": 100, "ef": 800}, Q)
ours("life", 1500, Q)
