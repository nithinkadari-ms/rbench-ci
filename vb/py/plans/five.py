machine(); fetch([0, 1, 2, 3, 4]); pg_start(); [ours("load", k, must=True) for k in range(5)]
S = {"VB_DO": "speed"}; Z = {"VB_DO": "accuracy"}
ours("run", 1500, 5); ours("first", 3000, 5); ours("run", 3000, 5, env=S)
dk("twice", 5, 6000, 1500); dk("twice", 5, 6000, 500, "look"); dk("twice", 5, 6000, 700, "look", env=S)
[fa("build", "RR1536_RaBitQfs", k) for k in range(5)]; fa("run", "RR1536_RaBitQfs", 5, {"k": 500, "qb": 8, "look": 1})
cold(lambda env: ours("run", 1500, 5, env=env)); cold(lambda env: dk("twice", 5, 6000, 500, "look", env=env)); pg_stop()
ours("exact", 5, env={**S, "VB_CALLERS": "1", "VB_SECS": "90"})
[lance("build", "rq5", k) for k in range(5)]; lance("run", "rq5", 5, 1000, 5, 0, 100); subprocess.run("rm -rf ix/lance-*", shell=True)
dk("mem", "s1-64-200", 5, "800,1500")
[us("build", "f16-32-256", k) for k in range(5)]; [us("run", "f16-32-256", 5, e, 100) for e in (800, 1600)]; subprocess.run("rm -rf ix/us-*", shell=True)
for k in range(5): dk("disk-build", "48-100-384", k)
[dk("disk", "48-100-384", 5, l, 4, 0) for l in (400, 800)]
