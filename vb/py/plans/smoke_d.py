os.environ["VB_ROWS"] = "60000"; os.environ["VB_LIMIT"] = "900"
machine(); fetch([0]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_start(); ours("load", 0, must=True)
A = {"VB_ASK": "600", "VB_SECS": "4"}
ours("run", 1500, 1, env=A); ours("variant", "mean", 3000, 1, env=A); ours("variant", "mean8", 3000, 1, env=A)
dk("mem", "f16-32-100", 1, "100,200", env=A); dk("mem", "s1-32-100", 1, "200,400", env=A); dk("mem", "s4-32-100", 1, "200", env=A)
for b, l in ((1, "full"), (1, "four"), (1, "same"), (2, "full"), (2, "same"), (4, "full"), (4, "same")): dk("codes", b, 1, 3000, l, env=A)
dk("disk-build", "32-100-384", 0); dk("disk", "32-100-384", 1, 200, 4, 0, env=A)
dk("life", "s1-32-100", 400, 200)
