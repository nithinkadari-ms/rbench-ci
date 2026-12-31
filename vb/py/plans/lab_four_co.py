machine(); fetch([0, 1, 2, 3, 4], "c", 1024); questions("cohere"); F = ("q.f32", "facts.jsonl"); W = ["codes 1000", "then 4 bits 150"]
lab("whole", "cohere v3", 1024, *F, 5, must=True); step([py, f"{here}/check.py", "1024", "5", "q.f32"]); lab("small", "cohere v3", 1024, *F); evidence(1, W); evidence(5, W); evidence(1, W, new=True); evidence(5, W, new=True)
