machine(); fetch([0]); ours("truth", "-", 7080, "truth0.u32", must=True); pg_start(); ours("load", 0, must=True)
dk("life-twice", 6000, 500, 1000, env={"VB_TRAIN": "20000"})
