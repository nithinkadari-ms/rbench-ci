"""usage: crash.py BIN DATA IDX NAME ROUNDS. Kills the writer with -9 at a random time, then opens a copy and checks what was committed."""
import json, random, shutil, subprocess, sys, time
b, data, idx, name = sys.argv[1:5]; rounds = int(sys.argv[5]); random.seed(int(sys.argv[6]) if len(sys.argv) > 6 else 7); out = []
for k in range(rounds):
    shutil.rmtree("crash_idx", ignore_errors=True); shutil.copytree(idx, "crash_idx")
    p = subprocess.Popen([b, "crashwrite", data, "crash_idx"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True); last = -1; line = p.stdout.readline(); stop = time.time() + random.uniform(0.05, 2.5)
    import threading; threading.Timer(max(0, stop - time.time()), p.kill).start()
    while line:
        if line.startswith("RESULT committed"): last = int(line.split()[-1])
        line = p.stdout.readline()
    p.wait()
    try: c = subprocess.run([b, "crashcheck", data, "crash_idx", str(last)], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired: out.append({"last": last, "opened": "hung"}); continue
    r = [l for l in c.stdout.splitlines() if l.startswith("RESULT crashcheck")]
    out.append(json.loads(r[0].split(" ", 2)[2]) if r else {"last": last, "opened": False, "exit": c.returncode, "error": c.stderr[-300:]})
print("RESULT", f"crash_{name}", json.dumps({"rounds": rounds, "bad": sum(1 for o in out if o.get("lost_files", 1) or o.get("marker123") != 4), "runs": out}))
