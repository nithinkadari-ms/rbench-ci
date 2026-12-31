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
def cold(run, env=None):
    """The database stops, the system forgets its file cache, the database and the program start again; 50 questions not asked before."""
    pg_stop(); drop(); pg_again(); RUN[0] += 1; run({"VB_DO": "cold", "VB_RUN": str(RUN[0]), **(env or {})})
def join(k, rows=None, pre="v", dims=1536):
    """v.f32 of set k in passage order, from its nine parts."""
    import numpy as np, glob
    os.makedirs(f"set{k}", exist_ok=True); ids = []; src = []
    for p in sorted(glob.glob(f"parts/{pre}{k}-*/v/ids{k}.u32")): i = np.fromfile(p, np.uint32); ids.append(i); src.append((len(i), p.replace(f"/ids{k}.u32", f"/v{k}.f32")))
    ids = np.concatenate(ids); order = np.argsort(ids, kind="stable"); assert len(ids) == 600000 and len(np.unique(ids)) == 600000, "passages missing or doubled"
    v = np.empty((len(ids), dims), np.float32); at = 0
    for n, p in src: v[at:at + n] = np.fromfile(p, np.float32).reshape(-1, dims); at += n; os.remove(p)
    if k < 5 and os.path.exists(f"give/set{k}/passages.jsonl"): want = np.array([json.loads(l)["pid"] for l in open(f"give/set{k}/passages.jsonl", encoding="utf-8")], np.uint32); assert np.array_equal(want, ids[order]), "rows and texts differ"
    with open(f"set{k}/v.f32", "wb") as f:
        for i in range(0, rows or len(order), 20000): v[order[i:min(i + 20000, rows or len(order))]].tofile(f)
def fetch(sets, pre="v", dims=1536):
    for k in sets:
        for i in range(9):
            d = f"parts/{pre}{k}-{i}"
            subprocess.run(f"openssl enc -d -aes-256-cbc -pbkdf2 -pass env:ARTIFACT_KEY -in {d}/v.enc | tar xf - -C {d}", shell=True, check=True); os.remove(f"{d}/v.enc")
        join(k, int(os.environ["VB_ROWS"]) if "VB_ROWS" in os.environ else None, pre, dims); note(step="joined", set=k, free_disk_gb=shutil.disk_usage(".").free // 10**9)
def questions(model):
    """facts.jsonl (id, home, judged, group) and q.f32: the questions used before in the order of truth.jsonl, then questions never used.
    ada2: the judged questions of TREC 2019 and 2020 (relevance 2 and 3). Cohere: 7,000 questions of the training part."""
    import numpy as np, gzip, io, urllib.request
    facts = [json.loads(l) for l in open("give/truth.jsonl")]; facts = [{"id": x["id"], "home": x["home"], "judged": x["judged"], "group": i % 2} for i, x in enumerate(facts)]
    where = {}
    for k in range(5):
        for r, l in enumerate(open(f"give/set{k}/passages.jsonl", encoding="utf-8")): where[json.loads(l)["pid"]] = (k, r)
    if model == "ada2":
        q = np.concatenate([np.fromfile(f"give/set{k}/q.f32", np.float32).reshape(-1, 1536) for k in range(5)]); B = "https://raw.githubusercontent.com/castorini/anserini-tools/master/"; new = []
        for t, r in (("topics/topics.dl19-passage.openai-ada2.jsonl.gz", "qrels/qrels.dl19-passage.txt"), ("topics/topics.dl20.openai-ada2.jsonl.gz", "qrels/qrels.dl20-passage.txt")):
            gold = {}
            for l in urllib.request.urlopen(B + r).read().decode().splitlines(): a, _, p, g = l.split(); gold.setdefault(a, []).append(int(p)) if int(g) >= 2 else None
            for l in gzip.open(io.BytesIO(urllib.request.urlopen(B + t).read()), "rt", encoding="utf-8"):
                x = json.loads(l); g = [p for p in gold.get(str(x["qid"]), []) if p in where]
                if g: v = np.array(x["vector"], np.float32); new.append((str(x["qid"]), "", g, v / np.linalg.norm(v)))
    else:
        subprocess.run("openssl enc -d -aes-256-cbc -pbkdf2 -pass env:ARTIFACT_KEY -in parts/other/other.enc | tar xf -", shell=True, check=True)
        ids = open("o/q.ids").read().split(); v = np.fromfile("o/q.f32", np.float32).reshape(len(ids), -1); at = {x: i for i, x in enumerate(ids)}; q = v[[at[x["id"]] for x in facts]]
        T = [json.loads(l) for l in open("o/train.jsonl", encoding="utf-8")]; V = np.fromfile("o/train.f32", np.float32).reshape(len(T), -1); new = [(x["id"], x["text"], x["gold"], V[i]) for i, x in enumerate(T)]
    used = {x["id"] for x in facts}; assert not used & {x[0] for x in new}, "a question was used before"
    put = []
    for i, t, g, v in new:
        n = [sum(where[p][0] == k for p in g) for k in range(5)]; home = n.index(max(n)); put.append((home, i, t, sorted(g, key=lambda p: where[p][0] != home), v))
    put.sort(key=lambda x: x[0]); facts += [{"id": i, "home": h, "judged": [list(where[p]) for p in g], "group": 2} for h, i, t, g, v in put]
    np.concatenate([q, np.array([x[4] for x in put], np.float32)]).astype(np.float32).tofile("q.f32"); open("facts.jsonl", "w").writelines(json.dumps(x) + "\n" for x in facts)
    if model != "ada2":
        for k in range(5):
            mine = [x for x in put if x[0] == k]; os.makedirs(f"new{k}", exist_ok=True); os.path.exists(f"new{k}/passages.jsonl") or os.symlink(os.path.abspath(f"give/set{k}/passages.jsonl"), f"new{k}/passages.jsonl")
            np.zeros((len(mine), 1536), np.float32).tofile(f"new{k}/q.f32"); open(f"new{k}/questions.jsonl", "w", encoding="utf-8").writelines(json.dumps({"id": i, "text": t, "gold": g}, ensure_ascii=False) + "\n" for h, i, t, g, v in mine)
    note(step="questions", model=model, used_before=len(q), never_used=len(put), judged_of_these=sum(len(x[3]) for x in put), of_them_home_in_the_first_set=sum(x[0] == 0 for x in put))
def lab(*a, **k): return step(["bin/lab", *map(str, a)], **k)
def flow(*a, **k): return step(["bin/flow", *map(str, a)], **k)
def pg_new(image, data, shared="4GB", more=(), opts=()):
    subprocess.run(["docker", "rm", "-f", "pg"], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", "pg", "--shm-size=6g", "-e", "POSTGRES_PASSWORD=x", "-e", "PGDATA=/data/db", "-p", "5432:5432", "-v", os.path.abspath(data) + ":/data", *opts, image, "-c", f"shared_buffers={shared}", "-c", "max_connections=200", "-c", "max_wal_size=8GB", "-c", "effective_cache_size=10GB", *more], check=True, capture_output=True); pg_wait()
def evidence(sets, ways, dirs=None, env=None, new=False):
    """The lists of bin/lab joined to the engine's keyword lists: is the judged passage among the 150, and among the best 10?
    new: the questions never used, which stand behind the 7,080 others in every list."""
    names = [f"{sets} exact", f"{sets} signs 3000"] + [w if w.startswith("fault") else f"{sets} {w}" for w in ways]; at = "lists"
    if new:
        at = "lists-new"; os.makedirs(at, exist_ok=True)
        for n in names:
            with open(f"lists/{n}", "rb") as f: f.seek(7080 * 400); open(f"{at}/{n}", "wb").write(f.read())
    step(["bin/kbm", "lists", str(sets), *(dirs or [f"{'new' if new else 'give/set'}{k}" for k in range(sets)]), *[f"{at}/{n}" for n in names]], env=env)
WAYS = ["signs 1500", "average 1500", "codes 500", "codes 700", "codes 1000", "codes 1000 half", "then 4 bits 150", "then 4 bits 150 half", "then 2 bits 300"]
FAULTS = ["fault none", "fault five removed", "fault copies of 1% of the rows exchanged", "fault copies of another set", "fault names of the results shifted by one"]
def st(*a, **k): return step(["bin/step", *map(str, a)], **k)
import zlib
SEED = zlib.crc32((os.environ.get("GITHUB_RUN_ID", "1") + sys.argv[1]).encode())  # another order on every machine
def hog(leave_gb):
    """Holds memory so that only this much is left for the database, the program and the system's file cache."""
    open("hog.c", "w").write("#include <stdlib.h>\n#include <string.h>\n#include <stdio.h>\n#include <sys/mman.h>\n#include <unistd.h>\nint main(int c,char**v){size_t n=atoll(v[1]);char*p=mmap(0,n,3,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);if(p==MAP_FAILED||mlock(p,n)){puts(\"no\");return 1;}memset(p,1,n);puts(\"held\");fflush(stdout);pause();}\n")
    subprocess.run(["gcc", "-O1", "hog.c", "-o", "hog"], check=True); drop(); free = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) * 1024; n = free - int(leave_gb * 2**30)
    p = subprocess.Popen(["sudo", "./hog", str(n)], stdout=subprocess.PIPE, text=True); assert p.stdout.readline().strip() == "held", "memory not held"; note(step="memory held", gb=round(n / 2**30, 1), left_gb=round(int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 2**20, 1)); return p
def let_go(): subprocess.run(["sudo", "pkill", "-x", "hog"])
RUN = [1000]
def fresh(env=None): RUN[0] += 1; return {"VB_RUN": str(RUN[0]), "VB_DO": "speed", **(env or {})}
def rounds(ways, times=3, env=None, seed=1):
    """Every way once a round, in a new random order each round (fixed seed), every run with questions of its own."""
    r = random.Random(seed)
    for t in range(times):
        order = list(range(len(ways))); r.shuffle(order); note(step="round", number=t + 1, order=order)
        for i in order: ways[i](fresh(env))
def colds(ways, times=3, env=None, seed=2):
    r = random.Random(seed)
    for t in range(times):
        order = list(range(len(ways))); r.shuffle(order)
        for i in order: cold(ways[i], env)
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
