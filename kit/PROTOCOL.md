# Index comparison protocol
Machine: GitHub ubuntu-latest (4 CPU, 16 GB). Data: `gen.py data` (10,000 files, 400,000 passages, 20 bases), `reference.py data`. Smoke first with `--files 500`.
Every engine reports one `result.json`; null plus a reason where it cannot do something. Never estimate a number.
1. build: seconds, peak RSS (MB) of the engine, disk bytes of the index after it is settled.
2. open: restart the engine; seconds until the first answer; RSS idle after that.
3. search top 150 passages (OR of the words, BM25 k1 1.2 b 0.75 if it can be set), ids only, 500 queries after 50 warm-up ones: p50, p95, p99 ms with 1, 8 and 25 parallel callers; queries per second; peak RSS; once over everything ("all"), once limited to the query's `bases` ("based").
4. quality: `score.py` for both. Say whether the BM25 statistics are whole-corpus or per part, and whether a base filter changes them.
5. cold: drop the page cache (`sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'`), restart, first 50 queries p50/p95.
6. small memory: run search with the engine's memory held to 512 MB (cgroup or docker -m, no swap): works, slows by how much, or fails.
7. delete one file (its 40 passages, marker word `marker000123`): seconds until it is not returned; then seconds until its content is really off the disk (look for the marker and a stored text in the raw files, or show from the code when the bytes go), with what command, and its cost. Repeat for 100 files.
8. fresh: add `new_file.jsonl` while searches run: seconds until found; effect on search p95.
9. crash: kill -9 during step 8, restart: is the index usable, are committed files there.
10. vectors, only if the engine has them: 100,000 clustered vectors of 1,024 dimensions (make them with numpy, seed 7, 1,000 centres), top 150: exact and approximate time, recall against exact, RAM, disk.
RSS = the sum over the engine's processes (PSS from /proc/*/smaps_rollup if they share memory). Repeat step 3 three times, report the median run and the spread.
