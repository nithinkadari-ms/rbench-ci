machine(); fetch([0]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_start(); ours("load", 0, must=True)
ours("first", 3000, 1); ours("variant", "mean", 3000, 1); ours("variant", "mean8", 3000, 1); ours("run", 1500, 1); ours("run", 3000, 1)
for f in (3000, 6000, 12000): dk("twice", 1, f, 1500)
for f, k in ((6000, 300), (6000, 500), (6000, 700), (12000, 500)): dk("twice", 1, f, k, "look")
