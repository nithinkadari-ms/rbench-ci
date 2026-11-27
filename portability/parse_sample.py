"""Parses the fixed sample with the harness (the `e2e parse harness` example) and saves trees.

The example runs the worker's own `convert` in one process (models stay loaded), started with
the environment a parse worker gets: only the variables the harness passes through
(contextual-parse/src/isolate.rs PASS_THROUGH) plus `e2e env <models>` (the docling.rs
settings the worker pool sets). One file is sent at a time, so a hang or crash is pinned to
its file: the process is killed or found dead, the file is recorded, and a fresh process
takes the rest.

Writes <out>/trees/<id>.json, <out>/results.jsonl, <out>/inputs.json, <out>/summary.json and
<out>/e2e-stderr.log. Prints counts only (no file names, no document text).
"""

import argparse
import json
import os
import queue
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sample  # noqa: E402
import treesum  # noqa: E402

PASS_THROUGH = ["PATH", "SYSTEMROOT", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL"]

try:
    import psutil  # optional: resident memory on Windows and macOS, where /proc is absent
except ImportError:
    psutil = None


class Runner:
    def __init__(self, command, env, stderr_path):
        self.command = command
        self.env = env
        self.stderr_path = stderr_path
        self.proc = None
        self.lines = None
        self.peak = 0
        self.sampling = False

    def start(self, ready_timeout):
        stderr = open(self.stderr_path, "ab")
        self.proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            env=self.env,
        )
        stderr.close()
        self.lines = queue.Queue()
        threading.Thread(target=self._read, args=(self.proc, self.lines), daemon=True).start()
        if psutil is not None:
            threading.Thread(target=self._sample, args=(self.proc,), daemon=True).start()
        deadline = time.monotonic() + ready_timeout
        while time.monotonic() < deadline:
            message = self._next(deadline - time.monotonic())
            if message is None:
                return False
            if isinstance(message, dict) and "ready" in message:
                return True
        return False

    @staticmethod
    def _read(proc, lines):
        for raw in proc.stdout:
            try:
                lines.put(json.loads(raw.decode("utf-8", "replace")))
            except ValueError:
                continue
        lines.put(None)

    def _sample(self, proc):
        try:
            handle = psutil.Process(proc.pid)
        except Exception:  # noqa: BLE001 - the process may be gone already
            return
        while proc.poll() is None:
            try:
                rss = handle.memory_info().rss
                if self.sampling and rss > self.peak:
                    self.peak = rss
            except Exception:  # noqa: BLE001
                return
            time.sleep(0.2)

    def _next(self, timeout):
        try:
            return self.lines.get(timeout=max(0.0, timeout))
        except queue.Empty:
            return "timeout"

    def parse(self, file_id, path, timeout):
        self.peak = 0
        self.sampling = True
        try:
            self.proc.stdin.write((file_id + "\t" + path + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except OSError:
            self.sampling = False
            return {"id": file_id, "status": "crash", "error": "worker gone before the file"}
        deadline = time.monotonic() + timeout
        started = time.monotonic()
        while True:
            message = self._next(deadline - time.monotonic())
            if message == "timeout":
                self.sampling = False
                self.kill()
                return {"id": file_id, "status": "timeout", "seconds": round(time.monotonic() - started, 3)}
            if message is None:
                self.sampling = False
                code = self.proc.wait()
                return {"id": file_id, "status": "crash", "exit_code": code,
                        "seconds": round(time.monotonic() - started, 3)}
            if isinstance(message, dict) and message.get("id") == file_id and "status" in message:
                self.sampling = False
                if self.peak:
                    message["sampled_peak_rss_mb"] = round(self.peak / 1048576, 1)
                return message

    def kill(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()

    def close(self):
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.kill()


def cgroup_memory():
    facts = {}
    for name in ("memory.peak", "memory.max"):
        try:
            with open("/sys/fs/cgroup/" + name, "r", encoding="utf-8") as handle:
                value = handle.read().strip()
            facts[name] = int(value) // 1048576 if value.isdigit() else value
        except OSError:
            pass
    try:
        with open("/sys/fs/cgroup/memory.events", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("oom_kill "):
                    facts["oom_kill"] = int(line.split()[1])
    except OSError:
        pass
    return facts or None


def worker_env(e2e, models, extra):
    out = subprocess.run([e2e, "env", models], capture_output=True, check=True, timeout=120)
    docling = json.loads(out.stdout.decode("utf-8"))
    env = {key: os.environ[key] for key in PASS_THROUGH if key in os.environ}
    env.update(docling)
    env.update(extra)
    return env, sorted(docling)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--e2e", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--repo")
    parser.add_argument("--docling", help="docling.rs tests/data")
    parser.add_argument("--files", help="JSON list of [id, path] pairs instead of the sample rules")
    parser.add_argument("--out", required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--only-ext", nargs="*")
    parser.add_argument("--extra-env", nargs="*", default=[], help="KEY=VALUE for the parse process")
    parser.add_argument("--file-timeout", type=float, default=900)
    parser.add_argument("--budget-minutes", type=float, default=150)
    parser.add_argument("--cgroup", action="store_true", help="also report this cgroup's memory peak and OOM kills")
    args = parser.parse_args()
    args.e2e = os.path.abspath(args.e2e)

    out = os.path.abspath(args.out)
    trees = os.path.join(out, "trees")
    os.makedirs(trees, exist_ok=True)
    if args.files:
        with open(args.files, "r", encoding="utf-8") as handle:
            files = [tuple(pair) for pair in json.load(handle)]
    else:
        files = sample.select(args.repo, args.docling, args.only_ext)
    inputs = {}
    for file_id, path in files:
        inputs[file_id] = {"sha256": sample.sha256_of(path), "bytes": os.path.getsize(path)}
    with open(os.path.join(out, "inputs.json"), "w", encoding="utf-8") as handle:
        json.dump(inputs, handle, indent=1, sort_keys=True)

    extra = dict(item.split("=", 1) for item in args.extra_env)
    env, docling_keys = worker_env(args.e2e, args.models, extra)
    command = [args.e2e, "parse", "harness", args.models, trees]
    runner = Runner(command, env, os.path.join(out, "e2e-stderr.log"))
    results = {}
    budget_end = time.monotonic() + args.budget_minutes * 60
    started_all = time.monotonic()
    running = False
    for file_id, path in files:
        if time.monotonic() > budget_end:
            results[file_id] = {"id": file_id, "status": "skipped_budget"}
            continue
        if not running:
            running = runner.start(ready_timeout=300)
            if not running:
                runner.kill()
                results[file_id] = {"id": file_id, "status": "start_failed"}
                continue
        record = runner.parse(file_id, os.path.abspath(path), args.file_timeout)
        results[file_id] = record
        if record["status"] in ("timeout", "crash"):
            running = False
            runner.kill()
    if running:
        runner.close()
    wall = round(time.monotonic() - started_all, 1)

    with open(os.path.join(out, "results.jsonl"), "w", encoding="utf-8") as handle:
        for file_id, _ in files:
            handle.write(json.dumps(results[file_id], sort_keys=True) + "\n")

    summaries = {}
    unreadable = 0
    for file_id, _ in files:
        if results[file_id].get("status") != "ok":
            continue
        tree = os.path.join(trees, file_id + ".json")
        try:
            summaries[file_id] = treesum.summarize_file(tree)
        except (OSError, ValueError):
            unreadable += 1
    cgroup = cgroup_memory() if args.cgroup else None
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "platform": args.platform,
            "env_keys": docling_keys,
            "extra_env": sorted(extra),
            "wall_seconds": wall,
            "cgroup": cgroup,
            "files": summaries,
            "results": results,
        }, handle)

    counts = {}
    for record in results.values():
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    seconds = [r["seconds"] for r in results.values() if r.get("status") == "ok" and "seconds" in r]
    peaks = [r.get("peak_rss_mb") or r.get("sampled_peak_rss_mb") for r in results.values()]
    peaks = [p for p in peaks if p]
    line = f"{args.platform}: {len(files)} files, " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    line += f"; wall {wall} s"
    if seconds:
        line += f"; per file median {statistics.median(seconds):.2f} s, max {max(seconds):.1f} s"
    if peaks:
        line += f"; peak resident memory max {max(peaks):.0f} MiB, median {statistics.median(peaks):.0f} MiB"
    if unreadable:
        line += f"; {unreadable} trees unreadable"
    if cgroup:
        line += f"; cgroup {cgroup}"
    print(line)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n\n")
    bad = sum(v for k, v in counts.items() if k in ("crash", "timeout", "start_failed"))
    return 1 if bad or unreadable else 0


if __name__ == "__main__":
    sys.exit(main())
