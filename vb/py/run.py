"""run.py PLAN: fetches nothing; joins the parts of the wanted sets, starts Postgres, runs a list of steps one after another.
A step that fails is noted and the rest goes on. Logs show counts and times only."""
import json, os, shutil, subprocess, sys, time, random
here = os.path.dirname(os.path.abspath(__file__)); os.makedirs("out", exist_ok=True); py = sys.executable
def note(**v): line = json.dumps(v); print(line, flush=True); open("out/results.jsonl", "a").write(line + "\n")
def machine():
    cpu = next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")); flags = next(l for l in open("/proc/cpuinfo") if l.startswith("flags")).split()
    note(machine=cpu, cpus=os.cpu_count(), avx512=[f for f in ("avx512f", "avx512bw", "avx512_vpopcntdq", "avx512_vnni", "avx512_bf16", "avx512_fp16") if f in flags], memory_gb=int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1]) // 10**6, free_disk_gb=shutil.disk_usage(".").free // 10**9)
def step(cmd, env=None, limit=int(os.environ.get("VB_LIMIT", 5400)), must=False):
    t = time.time(); err = open("out/errors.txt", "a"); err.write(f"\n== {cmd}\n"); err.flush()
    try: code = subprocess.run(cmd, shell=isinstance(cmd, str), stderr=err, env={**os.environ, **(env or {})}, timeout=limit).returncode
    except subprocess.TimeoutExpired: code = "too long"
    name = cmd if isinstance(cmd, str) else " ".join(cmd)
    note(ran=name.replace(py, "py")[:110], seconds=round(time.time() - t), exit=code)
    if code:
        err.close(); tail = [l for l in open("out/errors.txt", errors="replace").read().rsplit("\n== ", 1)[-1].splitlines()[1:] if "RUST_BACKTRACE" not in l and l.strip()][-3:]; print("error kind:", " / ".join(x[:140] for x in tail), flush=True)
    if code and must: sys.exit(1)
    return code
def ours(*a, **k): return step(["bin/ours", *map(str, a)], **k)
def us(*a, **k): return step(["bin/us", *map(str, a)], **k)
def dk(*a, **k): return step(["bin/dk", *map(str, a)], **k)
def lance(*a, **k): return step(["bin/lance", *map(str, a)], **k)
def fa(*a, **k): return step([py, f"{here}/fa.py", *[json.dumps(x) if isinstance(x, dict) else str(x) for x in a]], **k)
def drop(): subprocess.run("sync; echo 3 | sudo tee /proc/sys/vm/drop_caches", shell=True, check=True, capture_output=True)
def pg_wait():
    for _ in range(120):
        if subprocess.run(["docker", "exec", "pg", "psql", "-U", "postgres", "-h", "localhost", "-c", "select 1"], capture_output=True).returncode == 0: return
        time.sleep(1)
    raise SystemExit("no database")
def pg_start():
    subprocess.run(["docker", "run", "-d", "--name", "pg", "--shm-size=6g", "-e", "POSTGRES_PASSWORD=x", "-p", "5432:5432", "-v", os.path.abspath("pgdata") + ":/var/lib/postgresql/data", "pgvector/pgvector:0.8.0-pg17", "-c", "shared_buffers=4GB", "-c", "max_connections=200", "-c", "max_wal_size=8GB", "-c", "effective_cache_size=10GB"], check=True, capture_output=True); pg_wait()
def pg_stop(): subprocess.run(["docker", "stop", "-t", "60", "pg"], check=True, capture_output=True)
def pg_again(): subprocess.run(["docker", "start", "pg"], check=True, capture_output=True); pg_wait()
def cold(run):
    """The database and the program start again with nothing in the system's file cache."""
    pg_stop(); drop(); pg_again(); run(env={"VB_DO": "cold"})
def join(k, rows=None):
    """v.f32 of set k in passage order, from its nine parts."""
    import numpy as np, glob
    os.makedirs(f"set{k}", exist_ok=True); ids = []; src = []
    for p in sorted(glob.glob(f"parts/v{k}-*/v/ids{k}.u32")): i = np.fromfile(p, np.uint32); ids.append(i); src.append((len(i), p.replace("ids", "v").replace(".u32", ".f32")))
    ids = np.concatenate(ids); order = np.argsort(ids, kind="stable"); assert len(ids) == 600000 and len(np.unique(ids)) == 600000, "passages missing or doubled"
    v = np.empty((len(ids), 1536), np.float32); at = 0
    for n, p in src: v[at:at + n] = np.fromfile(p, np.float32).reshape(-1, 1536); at += n; os.remove(p)
    with open(f"set{k}/v.f32", "wb") as f:
        for i in range(0, rows or len(order), 20000): v[order[i:min(i + 20000, rows or len(order))]].tofile(f)
def fetch(sets):
    for k in sets:
        for i in range(9):
            d = f"parts/v{k}-{i}"
            subprocess.run(f"openssl enc -d -aes-256-cbc -pbkdf2 -pass env:ARTIFACT_KEY -in {d}/v.enc | tar xf - -C {d}", shell=True, check=True); os.remove(f"{d}/v.enc")
        join(k, int(os.environ["VB_ROWS"]) if "VB_ROWS" in os.environ else None)
        note(step="joined", set=k, free_disk_gb=shutil.disk_usage(".").free // 10**9)
def killed(prog, times, *args):
    """Starts a writer, kills it at a random moment, looks what is left. The first copy is put back when it no longer opens."""
    keep = "ix/keep"; r = random.Random(5); prog_cmd = {"us": ["bin/us"], "lance": ["bin/lance"], "fa": [py, f"{here}/fa.py"]}[prog]; cfg = args[0]
    live = {"us": f"ix/us-{cfg}-9.usearch", "lance": f"ix/lance-{cfg}-9", "fa": f"ix/fa-{cfg}-9.faiss"}[prog]
    subprocess.run(f"rm -rf {keep}; cp -r {live} {keep}", shell=True, check=True); broken = 0; saving = 0; count = lambda: sum(1 for _ in open("out/results.jsonl"))
    before = count(); subprocess.run([*prog_cmd, "after", *args], stderr=subprocess.DEVNULL); base = [json.loads(l) for l in open("out/results.jsonl")][before:][-1]["state"]["of_200_rows_found"]
    for i in range(times):
        p = subprocess.Popen([*prog_cmd, "writer", *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        want = r.randrange(1, 4); last = ""
        while want:
            last = p.stdout.readline().strip(); assert last or p.poll() is None, "the writer ended"
            want -= last == "saving"
        time.sleep(r.random() * float(os.environ.get("KILL_WITHIN", "0.5"))); p.kill(); p.wait()
        saving += 1; before = sum(1 for _ in open("out/results.jsonl")); subprocess.run([*prog_cmd, "after", *args], stderr=subprocess.DEVNULL)
        new = [json.loads(l) for l in open("out/results.jsonl")][before:]; ok = bool(new) and new[-1]["state"].get("opens") and new[-1]["state"].get("of_200_rows_found", 0) >= 0.95 * base
        if not ok: broken += 1; subprocess.run(f"rm -rf {live}; cp -r {keep} {live}", shell=True, check=True)
    note(step="kills", program=prog, args=list(args), kills=times, no_longer_usable=broken); subprocess.run(f"rm -rf {keep} {live}", shell=True)
exec(open(os.path.join(here, "plans", sys.argv[1] + ".py")).read())
