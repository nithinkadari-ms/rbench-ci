"""Shared measuring helpers: index comparison"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
def status(pid="self"):
    d = {}
    for l in open(f"/proc/{pid}/status"):
        if l.startswith(("VmRSS", "VmHWM", "RssAnon", "RssFile")): d[l.split(":")[0]] = round(int(l.split()[1]) / 1024)
    return d
def disk(path):
    a = b = 0
    for r, _, fs in os.walk(path):
        for f in fs:
            try: s = os.lstat(os.path.join(r, f)); a += s.st_size; b += s.st_blocks * 512
            except FileNotFoundError: pass
    return {"apparent": a, "allocated": b}
def raw(path, words, sudo=False):
    """number of files under path that hold each word as plain bytes"""
    out = {}
    for w in words:
        r = subprocess.run((["sudo"] if sudo else []) + ["grep", "-r", "-a", "-l", "-F", "-e", w, path], capture_output=True, text=True)
        out[w[:40]] = [os.path.relpath(x, path)[-80:] for x in r.stdout.split("\n") if x]
    return out
def pct(ms): m = sorted(ms); return m[len(m) // 2], m[int(len(m) * .95)], m[int(len(m) * .99)]
def steps(run, qs, name, based, callers=(1, 8, 25), repeats=3):
    """run(q, based) -> (ms, ids). returns (numbers, answers)"""
    res = {}; got = None
    for q in qs[:50]: run(q, based)
    for n in callers:
        runs = []
        for _ in range(repeats):
            with ThreadPoolExecutor(n) as p:
                list(p.map(lambda _: run(qs[0], based), range(n * 2)))
                t = time.time(); got = list(p.map(lambda q: run(q, based), qs)); took = time.time() - t
            runs.append((*pct([m for m, _ in got]), len(qs) / took))
        m = sorted(runs)[len(runs) // 2]
        res[f"{name}_{n}"] = {**dict(zip(("p50", "p95", "p99", "qps"), (round(v, 2) for v in m))), "p50_runs": [round(r[0], 2) for r in sorted(runs)]}
    return res, {str(q["id"]): ids for q, (_, ids) in zip(qs, got)}
def score(kit, data, answers, out):
    json.dump(answers, open(out, "w"))
    return json.loads(subprocess.check_output([sys.executable, f"{kit}/score.py", data, out]))
def lines(path, a=0, b=None):
    with open(path) as f:
        for i, l in enumerate(f):
            if b is not None and i >= b: return
            if i >= a: yield json.loads(l)
