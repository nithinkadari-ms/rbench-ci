"""Parse one shard of a set with the harness and with plain docling.rs, file by file, alternating
the two systems on the same runner so their timings are comparable.

usage: python -I run_parse.py SET SHARD NSHARDS E2E_BIN MODELS OUTDIR [BUDGET_MINUTES]
Writes OUTDIR/harness/<id>.json, OUTDIR/docling/<id>.json and OUTDIR/runs.jsonl. A file that hangs
past the watchdog is recorded as a timeout and the process is restarted; a process that dies is
recorded as a crash and restarted. Prints counts only."""
import collections
import json
import os
import queue
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

SYSTEMS = tuple(s for s in os.environ.get("E2E_SYSTEMS", "harness,docling").split(",") if s in ("harness", "docling")) or ("harness", "docling")
# Both systems get the same resident-memory cap (the harness's own worker cap is 4096 MiB, with one
# retry on a fresh worker); a file over it is recorded as memory_cap instead of taking the runner down.
MEM_CAP_MB = int(os.environ.get("E2E_MEM_CAP_MB", "6144"))


def rss_mb(pid):
    try:
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0


def shard_items(rows, k, n):
    bins = [[0, []] for _ in range(n)]
    for r in sorted(rows, key=lambda r: (-int(r.get("pages") or 1), r["id"])):
        b = min(bins, key=lambda x: (x[0], len(x[1])))
        b[0] += max(1, int(r.get("pages") or 1))
        b[1].append(r)
    return sorted(bins[k][1], key=lambda r: C.h(r["id"]))


class Proc:
    def __init__(self, system, binary, models, outdir, env, errlog):
        self.system, self.binary, self.models, self.outdir, self.env, self.errlog = system, binary, models, outdir, env, errlog
        self.p = None
        self.q = None
        self.starts = 0

    def start(self):
        self.stop()
        self.q = queue.Queue()
        err = open(self.errlog, "ab")
        self.p = subprocess.Popen([self.binary, "parse", self.system, self.models, os.path.join(self.outdir, self.system)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=self.env, bufsize=0)
        self.starts += 1
        q, out = self.q, self.p.stdout

        def reader():
            for line in iter(out.readline, b""):
                q.put(line)
            q.put(None)
        threading.Thread(target=reader, daemon=True).start()
        msg = self.get(600)
        return msg is not None and "ready" in msg

    def get(self, timeout):
        try:
            line = self.q.get(timeout=timeout)
        except queue.Empty:
            return "TIMEOUT"
        if line is None:
            return None
        try:
            return json.loads(line.decode("utf-8", "replace"))
        except ValueError:
            return {}

    def stop(self):
        if self.p is not None:
            try:
                self.p.kill()
                self.p.wait(30)
            except Exception:
                pass
        self.p = None

    def run(self, item, watchdog):
        if self.p is None or self.p.poll() is not None:
            if not self.start():
                return dict(status="start_failed")
        try:
            self.p.stdin.write(("%s\t%s\n" % (item["id"], item["path"])).encode("utf-8"))
            self.p.stdin.flush()
        except Exception:
            self.stop()
            return dict(status="crash", detail="stdin closed")
        t0 = time.time()
        peak = 0
        while True:
            left = watchdog - (time.time() - t0)
            if left <= 0:
                self.stop()
                return dict(status="timeout", seconds=round(time.time() - t0, 1), peak_rss_mb=peak)
            msg = self.get(min(0.1, max(0.01, left)))
            if msg == "TIMEOUT":
                rss = rss_mb(self.p.pid) if self.p else 0
                peak = max(peak, rss)
                if rss > MEM_CAP_MB:
                    self.stop()
                    return dict(status="memory_cap", seconds=round(time.time() - t0, 1), peak_rss_mb=rss)
                continue
            if msg is None:
                code = self.p.poll() if self.p else None
                self.stop()
                return dict(status="crash", exit=code, seconds=round(time.time() - t0, 1))
            if isinstance(msg, dict) and msg.get("id") == item["id"]:
                return msg


def main():
    set_name, k, n, binary, models, outdir = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
    budget = float(sys.argv[7]) * 60 if len(sys.argv) > 7 else 300 * 60
    rows = C.jsonl(os.path.join(C.set_dir(set_name), "manifest.jsonl"))
    items = shard_items(rows, k, n)
    os.makedirs(outdir, exist_ok=True)
    envpairs = json.loads(subprocess.check_output([binary, "env", models]).decode("utf-8"))
    env = dict(os.environ)
    env.update(envpairs)
    procs = {s: Proc(s, binary, models, outdir, env, os.path.join(outdir, "stderr-%s.log" % s)) for s in SYSTEMS}
    C.log("set", set_name, "shard", k, "of", n, "files", len(items), "pages", sum(int(r.get("pages") or 1) for r in items))
    t0 = time.time()
    status = collections.Counter()
    with open(os.path.join(outdir, "runs.jsonl"), "a", encoding="utf-8") as out:
        for i, item in enumerate(items):
            over = time.time() - t0 > budget
            C.log("file", i + 1, "pages", item.get("pages"), "format", item.get("format"))
            for system in SYSTEMS:
                if over:
                    rec = dict(status="not_run")
                else:
                    watchdog = 900 + 6 * int(item.get("pages") or 1)
                    rec = procs[system].run(item, watchdog)
                rec = dict(rec)
                rec.update(system=system, set=set_name, id=item["id"], format=item["format"], pages_in=item.get("pages"), bytes_in=item.get("bytes"))
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                status[(system, rec.get("status"))] += 1
            if (i + 1) % 20 == 0 or i + 1 == len(items):
                C.log("progress", i + 1, "/", len(items), "minutes", round((time.time() - t0) / 60, 1), dict(status))
    for p in procs.values():
        p.stop()
    C.log("done", dict(status), "process starts", {s: p.starts for s, p in procs.items()})


if __name__ == "__main__":
    main()
