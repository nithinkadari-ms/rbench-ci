machine(); fetch([0]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_start(); ours("load", 0, must=True)
S = {"VB_DO": "speed"}
ours("exact", 1, env=S); ours("first", 1500, 1, env=S); ours("run", 1500, 1); ours("run", 3000, 1)
for c in ("rq5", "hnswsq", "rq1"): lance("build", c, 0)
for n, r in ((20, 0), (20, 5), (50, 5), (100, 5), (200, 5), (400, 3)): lance("run", "rq5", 1, n, r, 0, 100)
lance("run", "rq5", 1, 200, 0, 0, 1500); lance("run", "rq5", 1, 200, 0, 0, 200, "look"); lance("run", "rq1", 1, 200, 15, 0, 100); lance("run", "rq1", 1, 400, 15, 0, 100)
for n, r, ef in ((20, 0, 200), (20, 5, 500), (100, 5, 500), (100, 10, 1000)): lance("run", "hnswsq", 1, n, r, ef, 100)
drop(); lance("run", "rq5", 1, 200, 5, 0, 100, env={"VB_DO": "cold"})
lance("run", "flat", 1, 0, 0, 0, 100, env=S) if os.path.exists("ix/lance-flat-0") else subprocess.run("ln -s lance-rq5-0 ix/lance-flat-0", shell=True) and lance("run", "flat", 1, 0, 0, 0, 100, env=S)
