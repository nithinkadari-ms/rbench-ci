import signal
machine(); fetch([0]); ours("truth", "-", 7080, "truth0.u32", must=True); PG = "pgvector/pgvector:0.8.0-pg17"; pg_new(PG, "pg17"); st("load", 0, "table file", must=True); r = random.Random(11); G = [1]
def acc(home, tag, env=None): return st("run", home, 1, env={"VB_DO": "accuracy", "VB_ASK": "1420", "VB_TAG": tag, **(env or {})})
for h in ("none", "mapped", "read", "table"): acc(h, "sound")
st("check", 0); path = lambda: f"ix/four0.{G[0]}"; shutil.copy(path(), "keep"); size = os.path.getsize("keep"); REC = 784
def cut(): os.truncate(path(), size * 6 // 10 + 100)
def wrong():
    with open(path(), "r+b") as f:
        for i in range(0, size // REC, 50): f.seek(i * REC + r.randrange(REC)); b = f.read(1); f.seek(-1, 1); f.write(bytes([b[0] ^ (1 << r.randrange(8))]))
def gap():
    with open(path(), "r+b") as f: f.seek(size // 2); f.write(b"\0" * (size // 10))
def noise():
    with open(path(), "wb") as f: f.write(os.urandom(size // 4))
for name, how in (("cut short", cut), ("a wrong bit in 2% of the records", wrong), ("a gap of 10%", gap), ("missing", lambda: os.remove(path())), ("full of noise", noise)):
    shutil.copy("keep", path()); how(); [acc(h, name) for h in ("read", "mapped")]; st("check", 0, "repair"); acc("read", name + ", repaired"); st("check", 0)
# The disk full: a place of 200 MB for a file of 470.
subprocess.run("sudo mkdir -p /mnt/small && sudo mount -t tmpfs -o size=200m tmpfs /mnt/small && sudo chmod 777 /mnt/small", shell=True, check=True); E = {"SHELF": "/mnt/small"}
st("check", 0, "repair", env=E); acc("read", "disk full", E); acc("mapped", "disk full", E)
# Cut short while the program is running: a mapped file is a danger here.
for h in ("mapped", "read"):
    shutil.copy("keep", path()); p = subprocess.Popen(["bin/step", "run", h, "1"], env={**os.environ, "VB_DO": "speed", "VB_SECS": "12"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(14); os.truncate(path(), size // 10); code = p.wait(); note(step="cut short while running", home=h, exit=code, died_of=signal.Signals(-code).name if code < 0 else None)
shutil.copy("keep", path())
# Killed while a file is added: ten times for each home; then the program while the file is made again; then the database itself.
def kill_growing(home, database=False):
    p = subprocess.Popen(["bin/step", "grow", home], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for _ in range(r.randrange(2, 9)): assert p.stdout.readline().strip() == "saving", "the writer ended"
    time.sleep(r.random() * 0.12)
    if database: subprocess.run(["docker", "kill", "-s", "KILL", "pg"], check=True, capture_output=True); p.wait(); pg_again()
    else: p.kill(); p.wait()
    st("settle", home)
for h in ("read", "table"):
    for i in range(10):
        kill_growing(h)
        if h == "read": st("check", 0)
        acc(h, f"killed while adding, {i + 1}")
    if h == "read": st("check", 0, "repair"); acc(h, "killed while adding, repaired")
for i in range(5): kill_growing("table", True); acc("table", f"database killed, {i + 1}")
for i in range(5):
    st("older"); G[0] += 1; acc("read", f"file older than the database, {i + 1}") if i == 0 else None
    p = subprocess.Popen(["bin/step", "check", "0", "repair"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(8 + r.random() * 25); p.kill(); p.wait(); st("check", 0); acc("read", f"killed while made again, {i + 1}")
st("check", 0, "repair"); acc("read", "made again")
# Adding and deleting while four callers search.
for h, d in (("read", "pga"), ("table", "pgb"), ("none", "pgc")): pg_new(PG, d); shutil.rmtree("ix", ignore_errors=True); st("load", 0, "table file" if h != "none" else "", must=True); st("life", h, 1000, env={"VB_TAG": h}); pg_stop(); subprocess.run(f"sudo rm -rf {d}", shell=True)
# A planted fault in the table: the test must show it.
pg_again(); st("spoil", "four"); acc("table", "spoiled on purpose")
