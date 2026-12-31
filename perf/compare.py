"""usage: compare.py CORPUS OUT.jsonl LABEL --worker W --settings S.json [--at-once N] [--load N] [--kinds a,b] [--set section.key=value]* [--old] [--first LABEL]
Parses every file through warm workers as the service's pool runs them and keeps, per file: seconds, peak memory, SHA-256 of the
reply, and how long the worker went without telling progress. --load runs that many busy processes beside. --old: settings of the
commit before (without what the new ones add). Prints counts and times only."""
import argparse, collections, glob, hashlib, json, os, statistics as st, subprocess, sys, tempfile, threading, time, uuid
a = argparse.ArgumentParser(); [a.add_argument(x) for x in ("corpus", "out", "label")]
a.add_argument("--worker", required=True); a.add_argument("--settings", required=True); a.add_argument("--kinds", default=""); a.add_argument("--at-once", type=int, default=1)
a.add_argument("--load", type=int, default=0); a.add_argument("--set", action="append", default=[]); a.add_argument("--old", action="store_true"); a.add_argument("--first", default=""); a.add_argument("--fresh", action="store_true"); a.add_argument("--keep", default=""); a.add_argument("--skip-larger", type=float, default=1e9)
a = a.parse_args(); got = json.load(open(a.settings)); config, env = got["config"], dict(map(tuple, got["env"])); LINUX = sys.platform.startswith("linux")
if a.old: config["parser"].pop("file_threads"); config["trust"].pop("beside_conversion", None); env.pop("GLIBC_TUNABLES", None)
for x in a.set:
    key, value = x.split("=", 1); section, name = key.split("."); config[section][name] = json.loads(value)
if not LINUX: import psutil
def memory(pid, reset=False):
    if not LINUX:
        m = psutil.Process(pid).memory_info(); return getattr(m, "peak_wset", m.rss) // 2**20
    if reset:
        try: open(f"/proc/{pid}/clear_refs", "w").write("5")
        except OSError: pass
        return 0
    return next(int(l.split()[1]) // 1024 for l in open(f"/proc/{pid}/status") if l.startswith("VmHWM"))
def worked(pid):
    if not LINUX: t = psutil.Process(pid).cpu_times(); return t.user + t.system
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split(); return sum(map(int, f[11:15])) / os.sysconf("SC_CLK_TCK")
class Worker:
    def __init__(s):
        s.dir = tempfile.mkdtemp(); s.job = os.path.join(s.dir, "job"); os.mkdir(s.job)
        keep = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP") if k in os.environ}
        s.p = subprocess.Popen([a.worker, "--serve"], env={**keep, "TMPDIR": s.dir, "LANG": "C.UTF-8", **env, "CONTEXTUAL_JOB_DIR": s.job}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    def watch(s, gap, done):
        seen, since, cpu = None, time.perf_counter(), worked(s.p.pid)
        while not done.wait(1):
            try: now = open(os.path.join(s.job, "progress")).read()
            except OSError: now = seen
            try: used = worked(s.p.pid)
            except Exception: return
            wall = time.perf_counter() - since; work = used - cpu; counted = wall if work < wall / 10 else min(work, wall)
            if now != seen: seen, since, cpu = now, time.perf_counter(), used
            gap[0] = max(gap[0], counted); gap[1] = max(gap[1], wall)
    def parse(s, path):
        name = os.path.basename(path); job = json.dumps({"path": path, "file": str(uuid.uuid5(uuid.NAMESPACE_URL, name)), "version": 1, "name": name, "config": config}).encode()
        gap, done = [0, 0], threading.Event(); memory(s.p.pid, True); w = threading.Thread(target=s.watch, args=(gap, done)); w.start(); t = time.perf_counter(); c = worked(s.p.pid)
        s.p.stdin.write(len(job).to_bytes(8, "little") + job); s.p.stdin.flush()
        size = int.from_bytes(s.p.stdout.read(8), "little"); reply = s.p.stdout.read(size); took = time.perf_counter() - t; done.set(); w.join()
        row = {"label": a.label, "kind": os.path.basename(os.path.dirname(path)), "file": name, "s": round(took, 2), "cpu": round(worked(s.p.pid) - c, 1), "peak_mb": memory(s.p.pid), "sha": hashlib.sha256(reply).hexdigest(), "gap": round(gap[0], 1), "gap_clock": round(gap[1], 1)}
        if a.keep: os.makedirs(a.keep, exist_ok=True); open(os.path.join(a.keep, f"{a.label}-{name}.json"), "wb").write(reply)
        doc = json.loads(reply)["output"]; row["status"] = doc["status"]; r = doc["result"]
        if isinstance(r, dict):
            row["warnings"] = [hashlib.sha256(x.encode()).hexdigest()[:8] for x in r["warnings"]]; row["told"] = sum("budget" in x or "time limit" in x for x in r["warnings"]); row["partial"] = r["partial"]
            row["bytes"] = size
        elif "invalid job" in str(r): os._exit(print("the worker refused the job") or 3)
        for f in os.listdir(s.job):
            try: os.remove(os.path.join(s.job, f))
            except OSError: pass
        return row
files = [p for p in sorted(glob.glob(f"{os.path.abspath(a.corpus)}/*/*")) if (not a.kinds or os.path.basename(os.path.dirname(p)) in a.kinds.split(",")) and os.path.getsize(p) < a.skip_larger * 1e6]
key = lambda r: (r["kind"], r["file"]); rows = [json.loads(l) for l in open(a.out)] if os.path.exists(a.out) else []
base = {key(r): r for r in rows if r["label"] == a.first} if a.first else {}
files.sort(key=lambda p: -base.get((os.path.basename(os.path.dirname(p)), os.path.basename(p)), {"s": 0})["s"] if a.at_once > 1 else 0)
busy = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(a.load)]
queue, lock, mine = list(files), threading.Lock(), []; warm = next((p for p in files if "2305" in p), files[0]); out = open(a.out, "a"); start = threading.Barrier(a.at_once)
def run():
    w = None if a.fresh else Worker(); w and w.parse(warm); start.wait()
    while True:
        with lock:
            if not queue: break
            p = queue.pop(0)
        if a.fresh: w = Worker()
        r = w.parse(p)
        if a.fresh: w.p.stdin.close(); w.p.wait()
        with lock: mine.append(r); out.write(json.dumps(r) + "\n"); out.flush()
    if not a.fresh: w.p.stdin.close(); w.p.wait()
t0 = time.perf_counter(); threads = [threading.Thread(target=run) for _ in range(a.at_once)]; [t.start() for t in threads]; [t.join() for t in threads]; total = time.perf_counter() - t0; [b.kill() for b in busy]
base = base or {key(r): r for r in mine}; number = {k: n for n, k in enumerate(sorted(base), 1)}; other = [r for r in mine if base[key(r)]["sha"] != r["sha"]]
print(f"LABEL {a.label} files={len(mine)} at_once={a.at_once} load={a.load} same={len(mine) - len(other)} other={len(other)} total_s={total:.0f} sum_s={sum(r['s'] for r in mine):.0f} of_first={sum(r['s'] for r in mine) / max(sum(base[key(r)]['s'] for r in mine), 1e-9):.3f} longest_s={max(r['s'] for r in mine):.0f} over_600s={sum(r['s'] > 600 for r in mine)} peak_mb_max={max(r['peak_mb'] for r in mine)} peak_mb_median={st.median(r['peak_mb'] for r in mine):.0f} not_parsed={sum(r['status'] != 'parsed' for r in mine)} partial={sum(bool(r.get('partial')) for r in mine)} told={sum(bool(r.get('told')) for r in mine)} gap_max={max(r['gap'] for r in mine)} gap_clock_max={max(r['gap_clock'] for r in mine)}")
for r in other: b = base[key(r)]; print(f"  OTHER file {number[key(r)]} {r['kind']} s={r['s']} first_s={b['s']} bytes={r.get('bytes')} first_bytes={b.get('bytes')} told={r.get('told')} new_warnings={len(set(r.get('warnings', [])) - set(b.get('warnings', [])))} status={r['status']} partial={r.get('partial')}")
kinds = collections.defaultdict(list); [kinds[r["kind"]].append(r) for r in mine]
print("  KINDS", " ".join(f"{k}:{sum(r['s'] for r in v):.0f}/{sum(base[key(r)]['s'] for r in v):.0f}" for k, v in sorted(kinds.items())))
top = sorted(mine, key=lambda r: -r["peak_mb"])[:4]; print("  FILES", " ".join(f"{number[key(r)]}:{r['s']:.0f}s:{r['cpu']:.0f}c" for r in sorted(mine, key=lambda r: -r["s"])[:6])); print("  PEAKS", " ".join(f"{number[key(r)]}:{r['peak_mb']}/{base[key(r)]['peak_mb']}" for r in top))
