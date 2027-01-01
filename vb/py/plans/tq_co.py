machine(); fetch([0, 1, 2, 3, 4], "c", 1024); questions("cohere"); step(["bin/tq", "tq", "cohere v3", "1024", "q.f32", "facts.jsonl", "5"], limit=20000, must=True)
