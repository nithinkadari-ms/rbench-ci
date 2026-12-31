machine(); fetch([0, 1, 2, 3, 4]); pg_start(); [ours("load", k, must=True) for k in range(5)]
S = {"VB_DO": "speed"}
dk("twice", 5, 6000, 500, "look"); ours("run", 1500, 5); dk("twice", 5, 6000, 700, "look"); dk("twice", 5, 6000, 1500, env={"VB_DO": "accuracy"})
ours("first", 3000, 5, env={"VB_DO": "accuracy"}); ours("run", 3000, 5, env=S)
cold(lambda env: dk("twice", 5, 6000, 500, "look", env=env)); cold(lambda env: ours("run", 1500, 5, env=env))
