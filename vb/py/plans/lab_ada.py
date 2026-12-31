machine(); fetch([0, 1, 2, 3, 4]); questions("ada2"); F = ("q.f32", "facts.jsonl")
lab("whole", "ada2", 1536, *F, 5, must=True); step([py, f"{here}/check.py", "1536", "5", "q.f32"]); lab("faults", "ada2", 1536, *F); lab("small", "ada2", 1536, *F); lab("drift", "ada2", 1536, *F, 1)
evidence(1, WAYS + FAULTS); evidence(5, WAYS)
