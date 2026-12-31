machine(); fetch([0, 1, 2, 3, 4], "c", 1024); questions("cohere"); F = ("q.f32", "facts.jsonl")
lab("whole", "cohere v3", 1024, *F, 5, must=True); step([py, f"{here}/check.py", "1024", "5", "q.f32"]); lab("faults", "cohere v3", 1024, *F); lab("small", "cohere v3", 1024, *F); lab("drift", "cohere v3", 1024, *F, 1, "o/fiqa.f32", "o/trec-covid.f32")
evidence(1, WAYS); evidence(5, WAYS); evidence(1, WAYS, new=True); evidence(5, WAYS, new=True)
