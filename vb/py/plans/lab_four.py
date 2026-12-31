machine(); fetch([0, 1, 2, 3, 4]); questions("ada2"); F = ("q.f32", "facts.jsonl"); W = ["codes 1000", "then 4 bits 150"]
lab("whole", "ada2", 1536, *F, 5, must=True); step([py, f"{here}/check.py", "1536", "5", "q.f32"]); lab("small", "ada2", 1536, *F); evidence(1, W); evidence(5, W)
