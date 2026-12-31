os.environ["VB_ROWS"] = "60000"
machine(); fetch([0, 1]); questions("ada2"); F = ("q.f32", "facts.jsonl")
lab("whole", "ada2", 1536, *F, 2, must=True); step([py, f"{here}/check.py", "1536", "2", "q.f32"]); lab("faults", "ada2", 1536, *F); lab("small", "ada2", 1536, *F); lab("drift", "ada2", 1536, *F, 1)
