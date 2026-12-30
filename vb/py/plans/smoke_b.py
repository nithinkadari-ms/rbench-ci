os.environ["VB_ROWS"] = "60000"
machine(); fetch([0]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_start(); ours("load", 0, must=True)
A = {"VB_ASK": "600", "VB_SECS": "4"}
ours("exact", 1, env=A); ours("first", 3000, 1, env=A); ours("run", 1500, 1, env=A); cold(lambda env: ours("run", 1500, 1, env=env))
for c in ("f16-16-128", "i8-16-128", "b1-16-128"): us("build", c, 0)
us("run", "f16-16-128", 1, 200, 100, env=A); us("run", "f16-16-128", 1, 200, 100, env={**A, "VB_VIEW": "1"}); us("run", "i8-16-128", 1, 300, 300, "look", env=A); us("run", "b1-16-128", 1, 1500, 1500, "scan", env=A); us("run", "b1-16-128", 1, 1500, 1500, env=A)
dk("mem", "f16-32-100", 1, "100,200", env=A); dk("mem", "s1-32-100", 1, "200,400", env=A); dk("mem", "s4-32-100", 1, "200", env=A)
for b, l in ((1, "full"), (1, "four"), (2, "full"), (4, "full"), (4, "same")): dk("codes", b, 1, 3000, l, env=A)
dk("disk-build", "32-100-192", 0); dk("disk", "32-100-192", 1, 200, 4, 0, env=A)
L = {}
us("build", "i8-16-128", 0, 1020); us("life", "i8-16-128", 200, 200, env=L); killed("us", 3, "i8-16-128"); us("build", "i8-16-128", 0, 1020); killed("us", 2, "i8-16-128", "safe")
dk("life", "f16-32-100", 200, 200)
ours("life", 1500, 200)
