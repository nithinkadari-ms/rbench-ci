os.environ["VB_ROWS"] = "60000"; T = open(os.path.join(here, "plans", "crash.py")).read()
exec(T.replace("range(10)", "range(2)").replace("range(5)", "range(1)").replace("time.sleep(8 + r.random() * 25)", "time.sleep(r.random() * 3)").replace('"VB_SECS": "12"', '"VB_SECS": "4"').replace("time.sleep(14)", "time.sleep(4)").replace("size=200m", "size=20m").replace("1000, env", "200, env"))
for h in ("none", "read"): st("run", h, 1, env=fresh({"VB_SECS": "3"}))
hog(4); st("run", "table", 1, env=fresh({"VB_SECS": "3", "VB_TAG": "4 GB"})); let_go()
