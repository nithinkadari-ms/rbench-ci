"""Run the index comparison on the CI runner."""
import concurrent.futures as cf
import contextlib
import http.client
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

NOW = time.perf_counter
ROOT = Path(__file__).resolve().parent
MIB = 1024 * 1024
MEASUREMENTS = (
    "engine_version", "build_s", "build_peak_mb", "disk_bytes", "document_count",
    "build_proof", "empty_start_s", "empty_idle_mb", "open_s", "idle_mb", "search_peak_mb",
    "all_1", "all_8", "all_25", "based_1", "based_8", "based_25", "quality", "layout",
    "cold", "small_memory", "delete_1", "delete_100", "fresh", "crash", "vectors",
)


def rows(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def require(condition, evidence):
    if not condition:
        raise RuntimeError(str(evidence))


def quantiles(ms):
    ordered = sorted(ms)
    return {key: round(ordered[math.ceil(p * len(ordered)) - 1], 3)
            for key, p in (("p50", .5), ("p95", .95), ("p99", .99))}


def status(pid):
    try:
        values = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines())
        return {key: int(values[key].split()[0]) / 1024 for key in ("VmRSS", "VmHWM")}
    except (OSError, KeyError):
        return {}


def disk_bytes(root):
    result = 0
    for path in root.rglob("*"):
        try:
            if path.is_file():
                result += path.stat().st_size
        except FileNotFoundError:
            pass
    return result


def scan(root, needles):
    patterns = {key: value.encode() for key, value in needles.items()}
    overlap = max(map(len, patterns.values())) - 1
    found = {key: [] for key in patterns}
    disappeared = []
    for file in sorted(root.rglob("*")):
        if not file.is_file():
            continue
        pending = patterns.copy()
        try:
            with file.open("rb") as source:
                tail = b""
                while pending and (block := source.read(MIB)):
                    probe = tail + block
                    for key, value in list(pending.items()):
                        if value in probe:
                            found[key].append(str(file.relative_to(root)))
                            del pending[key]
                    tail = probe[-overlap:]
        except FileNotFoundError:
            disappeared.append(str(file.relative_to(root)))
    return {"matches": found, "disappeared_during_scan": disappeared}


class Server:
    port = 8765
    poll_timeout = 180

    def __init__(self, data, out):
        self.data = data
        self.out = out
        self.index = out / "index"
        self.index.mkdir(exist_ok=True)
        self.process = None
        self.log = None
        self.connections = threading.local()
        self.generation = 0

    def start(self, mode, cap=None):
        self.generation += 1
        cmd, env = self.command(mode, cap is not None)
        if cap is not None:
            cmd = ["bash", "-ec", 'echo $$ | sudo tee "$1/cgroup.procs" >/dev/null; shift; exec "$@"',
                   "index-comparison", str(cap), *cmd]
        self.log = (self.out / "engine.log").open("ab", buffering=0)
        t = NOW()
        self.process = subprocess.Popen(cmd, env=os.environ | env, stdout=self.log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
        wait_for(self.ready, timeout=self.poll_timeout, process=self.process)
        return t

    def stop(self, sig=signal.SIGTERM):
        if self.process is None:
            return
        if self.process.poll() is None:
            os.killpg(self.process.pid, sig)
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        self.process = None
        if self.log:
            self.log.close()
            self.log = None

    def ready(self):
        return self.request(self.health, timeout=2)

    def request(self, path, payload=None, timeout=180, sent=None):
        cache = self.connections
        if getattr(cache, "generation", -1) != self.generation or timeout != getattr(cache, "timeout", None):
            if hasattr(cache, "http"):
                cache.http.close()
            cache.http = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
            cache.generation = self.generation
            cache.timeout = timeout
        body = None if payload is None else json.dumps(payload, separators=(",", ":"))
        try:
            cache.http.request("GET" if payload is None else "POST", path, body,
                               {"Content-Type": "application/json", "Accept-Encoding": "identity"})
            if sent is not None:
                sent.set()
            response = cache.http.getresponse()
            result = json.loads(response.read())
            require(response.status == 200, (response.status, result))
            return result
        except Exception:
            cache.http.close()
            raise

    def memory(self):
        return status(self.process.pid) if self.process else {}


def wait_for(check, *, timeout, process=None):
    deadline = NOW() + timeout
    last = None
    while NOW() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"engine exited with status {process.returncode}; see engine.log")
        try:
            if value := check():
                return value
        except (OSError, http.client.HTTPException, json.JSONDecodeError, RuntimeError) as error:
            last = error
        time.sleep(.05)
    raise TimeoutError(f"condition timed out: {last}")


@contextlib.contextmanager
def memory_sample(engine):
    finished = threading.Event()
    result = {"peak_mb": None}

    def poll():
        while not finished.is_set():
            memory = engine.memory().get("VmRSS")
            if memory is not None:
                result["peak_mb"] = max(memory, result["peak_mb"] or 0)
            finished.wait(.02)

    thread = threading.Thread(target=poll)
    thread.start()
    try:
        yield result
    finally:
        finished.set()
        thread.join()


@contextlib.contextmanager
def memory_cap():
    group = Path(f"/sys/fs/cgroup/index-comparison-{os.getpid()}")
    subprocess.run(["sudo", "mkdir", str(group)], check=True)
    try:
        for name, value in (("memory.max", 512 * MIB), ("memory.swap.max", 0)):
            subprocess.run(["sudo", "tee", str(group / name)], input=str(value),
                           text=True, stdout=subprocess.DEVNULL, check=True)
            require((group / name).read_text().strip() == str(value), name)
        yield group
    finally:
        subprocess.run(["sudo", "rmdir", str(group)], check=True)


def timed_queries(engine, queries, based, callers):
    def run(q):
        t = NOW()
        ids = engine.search(q, based)
        return (NOW() - t) * 1000, ids

    with cf.ThreadPoolExecutor(max_workers=callers) as pool:
        t = NOW()
        with memory_sample(engine) as mem:
            got = list(pool.map(run, queries))
        return (quantiles([ms for ms, _ in got]) |
                {"qps": round(len(queries) / (NOW() - t), 3)} | mem,
                {str(q["id"]): ids for q, (_, ids) in zip(queries, got)})


def vector_data(out, size):
    import numpy as np

    rng = np.random.default_rng(7)
    centres = rng.standard_normal((1000, 1024), dtype=np.float32)

    def clustered(n):
        a = centres[rng.integers(0, len(centres), size=n)] + .15 * rng.standard_normal((n, 1024), dtype=np.float32)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        return a

    vectors = np.memmap(out / "vectors.f32", dtype="<f4", mode="w+", shape=(size, 1024))
    for offset in range(0, size, 1000):
        chunk = clustered(min(1000, size - offset))
        vectors[offset:offset+len(chunk)] = chunk
    vectors.flush()
    queries = clustered(50)
    truth = []
    for q in queries:
        scores = vectors @ q
        top = np.argpartition(scores, -150)[-150:]
        truth.append(set(map(int, top)))
    return vectors, queries, truth


class Run:
    def __init__(self, engine):
        self.engine = engine
        self.out = engine.out
        self.data = engine.data
        self.meta = json.loads((self.data / "meta.json").read_text())
        self.queries = rows(self.data / "queries.jsonl")
        self.new = rows(self.data / "new_file.jsonl")
        self.expected = self.meta["passages"]
        self.result = dict.fromkeys(MEASUREMENTS)
        self.result.update(run_id=os.getenv("GITHUB_RUN_ID"), settings=engine.settings,
                           corpus=self.meta, reasons={}, failures={},
                           runner={"logical_cpus": len(os.sched_getaffinity(0)),
                                   "mem_total_kib": int(Path("/proc/meminfo").read_text().splitlines()[0].split()[1])})

    def write(self):
        path = self.out / "result.json"
        temp = path.with_suffix(".tmp")
        saved = self.result.copy()
        saved["reasons"] = {key: self.result["failures"].get(key, "phase pending or unavailable")
                            for key, value in saved.items() if value is None} | self.result["reasons"]
        temp.write_text(json.dumps(saved, indent=2, allow_nan=False) + "\n")
        temp.replace(path)

    def stage(self, name, fn, required=True):
        print(name, flush=True)
        try:
            fn()
            return True
        except Exception as error:
            self.result["failures" if required else "reasons"][name] = f"{type(error).__name__}: {error}"
            print(self.result["failures" if required else "reasons"][name], flush=True)
            return False
        finally:
            self.write()

    def build(self):
        e = self.engine
        start = e.start("empty")
        self.result.update(empty_start_s=NOW() - start, empty_idle_mb=e.memory().get("VmRSS"))
        self.result["engine_version"] = e.version()
        t = NOW()
        e.build()
        self.result.update(build_s=NOW() - t, build_peak_mb=e.memory().get("VmHWM"))
        expected_ids = [4920, 4930, 4940, 4950]
        doc_count, marker = e.count(), sorted(e.marker(123))
        self.result.update(document_count=doc_count, build_proof={"marker_ids": marker})
        require(doc_count == self.expected and marker == expected_ids, self.result["build_proof"])
        self.result["disk_bytes"] = e.settle()

    def open(self):
        e = self.engine
        e.stop()
        t = e.start("open")
        require(len(e.marker(123)) == 4, "known marker missing on reopen")
        self.result.update(open_s=NOW() - t, idle_mb=e.memory().get("VmRSS"))

    def search(self):
        e = self.engine
        answers = {}
        for name, based in (("all", False), ("based", True)):
            for callers in (1, 8, 25):
                samples = []
                output = []
                for _ in range(3):
                    timed_queries(e, self.queries[:50], based, callers)
                    stats, ids = timed_queries(e, self.queries, based, callers)
                    samples.append(stats)
                    output.append(ids)
                middle = sorted(range(3), key=lambda i: samples[i]["p50"])[1]
                self.result[f"{name}_{callers}"] = samples[middle] | {
                    "runs": samples, "spread": {
                        key: [min(r[key] for r in samples), max(r[key] for r in samples)]
                        for key in samples[0] if all(r[key] is not None for r in samples)}}
                answers[name] = output[middle]
                self.write()
        self.result["search_peak_mb"] = e.memory().get("VmHWM")
        path = self.out / "answers.json"
        path.write_text(json.dumps(answers))
        self.result["quality"] = json.loads(subprocess.check_output(
            [sys.executable, str(ROOT / "score.py"), str(self.data), str(path)]))

    def cold(self):
        e = self.engine
        e.stop()
        subprocess.run(["sync"], check=True)
        subprocess.run(["sudo", "sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"], check=True)
        t = e.start("open")
        ready_s = NOW() - t
        measured, _ = timed_queries(e, self.queries[:50], False, 1)
        self.result["cold"] = measured | {"start_to_ready_s": ready_s}

    def small(self):
        e = self.engine
        e.stop()
        subprocess.run(["sync"], check=True)
        subprocess.run(["sudo", "sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"], check=True)
        with memory_cap() as group:
            outcome = {}
            try:
                e.start("open", cap=group)
                require(e.process.pid in list(map(int, (group / "cgroup.procs").read_text().split())),
                        "engine must be in the 512 MiB cgroup")
                require(len(e.marker(123)) == 4, "marker missing under memory cap")
                outcome, _ = timed_queries(e, self.queries, False, 1)
                normal = self.result["all_1"]
                outcome.update(works=True, p95_ratio=outcome["p95"] / normal["p95"] if normal and normal["p95"] else None)
            except Exception as error:
                outcome.update(works=False, error=f"{type(error).__name__}: {error}")
            finally:
                outcome["memory_events"] = dict(line.split() for line in (group / "memory.events").read_text().splitlines())
                self.result["small_memory"] = outcome
                e.stop()
        e.start("open")

    def delete(self, start, n):
        e = self.engine
        before, witnesses = e.delete_witness(start, n)
        evidence = {"before": before}
        self.result[f"delete_{n}"] = evidence
        require(before["file_rows"] == n * 40 and before["marker_hits"] == 4, before)
        t = NOW()
        evidence.update(e.delete(start, n, witnesses, t))
        require(evidence["file_rows_after"] == 0 and evidence["marker_hits_after"] == 0
                and evidence["document_count_after"] == self.expected - (40 if n == 1 else 4040), evidence)

    def fresh(self):
        e = self.engine
        baseline, _ = timed_queries(e, self.queries[:50], False, 1)
        samples, started, stop = [], threading.Event(), threading.Event()

        def background():
            for q in self.queries * 10:
                if stop.is_set():
                    return
                t = NOW()
                started.set()
                e.search(q, False)
                samples.append((NOW() - t) * 1000)
            stop.wait()

        with cf.ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(background)
            require(started.wait(10), "search load did not start")
            try:
                answer = e.fresh(self.new, self.meta["files"])
                self.result["fresh"] = answer
            finally:
                stop.set()
                pending.result()
        require(samples and sorted(answer["ids"]) == [row["id"] for row in self.new[::10]]
                and e.count() == self.expected - 4000, answer)
        answer.update(load_p95_ms=quantiles(samples)["p95"], load_samples=len(samples),
                      baseline_p95_ms=baseline["p95"])

    def crash(self):
        committed = self.meta["files"]
        result = self.engine.crash(self.new, committed)
        self.result["crash"] = result
        require(result["usable"] and result["committed_marker_hits"] == 4
                and result["deleted_marker_hits"] == 0 and result["interrupted_write"],
                result)

    def vectors(self):
        size = 5000 if self.meta["files"] == 500 else 100_000
        vectors, queries, truth = vector_data(self.out, size)
        try:
            self.engine.vectors(vectors, queries, truth, self.result)
        finally:
            del vectors
            (self.out / "vectors.f32").unlink(missing_ok=True)

    def run(self):
        self.write()
        e = self.engine
        try:
            if self.stage("build", self.build) and self.stage("open", self.open):
                self.stage("search", self.search)
                self.stage("layout", lambda: self.result.update(layout=e.layout(self.queries)))
                self.stage("cold", self.cold)
                self.stage("small_memory", self.small)
                if self.stage("delete_1", lambda: self.delete(123, 1)):
                    if self.stage("delete_100", lambda: self.delete(124, 100)):
                        if self.stage("fresh", self.fresh):
                            self.stage("crash", self.crash)
        finally:
            e.stop()
        try:
            if self.result["engine_version"] is not None:
                self.stage("vectors", self.vectors)
            else:
                self.result["reasons"]["vectors"] = "engine version could not be verified"
        finally:
            e.stop()
            for key, value in self.result.items():
                if value is None:
                    self.result["reasons"].setdefault(key, self.result["failures"].get(key, "phase did not complete"))
            self.write()
        return not self.result["failures"]


if __name__ == "__main__":
    from engine import Engine

    def on_timeout(signum, frame):
        raise KeyboardInterrupt("comparison terminated by the CI time limit")

    signal.signal(signal.SIGTERM, on_timeout)
    data, out = (Path(p).resolve() for p in sys.argv[1:])
    out.mkdir(parents=True, exist_ok=True)
    sys.exit(0 if Run(Engine(data, out)).run() else 1)
