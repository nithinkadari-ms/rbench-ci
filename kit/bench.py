"""Index comparison driver. Run through the branch workflow on GitHub Actions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import itertools
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback


TOP = 150
MODES = ("all", "based")
CALLERS = (1, 8, 25)
IMAGE = "index-comparison"
NOT_RUN = "not run yet"
HERE = Path(__file__).resolve().parent


def run(*args, **kwargs):
    return subprocess.run(args, check=True, text=True, **kwargs)


def read_jsonl(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def batches(rows, count):
    while batch := list(itertools.islice(rows, count)):
        yield batch


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def empty_metrics():
    metrics = dict.fromkeys((
        "build_s", "build_peak_mb", "disk_bytes", "open_s", "idle_mb", "idle_rss_breakdown_mb",
        "search_peak_mb", "quality", "cold_all", "cold_based", "small_memory_all", "small_memory_based",
        "delete_1_hidden_s", "delete_1_physical_s", "delete_1_evidence",
        "delete_100_hidden_s", "delete_100_physical_s", "delete_100_evidence",
        "fresh_s", "fresh_search_p95_ms", "crash", "vectors", "ranking_probe", "embedded_smoke",
        "based_index_build", "based_index_open",
    ))
    metrics.update({f"{mode}_{n}": None for mode in MODES for n in CALLERS})
    return metrics


def result_template(engine):
    return {
        "engine": engine.NAME,
        "source_commit": engine.COMMIT,
        "settings": engine.SETTINGS,
        "run_id": None,
        "run_id_reason": NOT_RUN,
        "baseline_run_id": 51978851184,
        "baseline_artifact": "result",
        "runner": None,
        "binary_bytes": None,
        "metadata_reasons": {"runner": NOT_RUN, "binary_bytes": NOT_RUN},
        **empty_metrics(),
        "reasons": dict.fromkeys(empty_metrics(), NOT_RUN),
        "smoke": None,
        "smoke_reason": NOT_RUN,
    }


def wait_until(check, timeout=180, retry=()):
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            if result := check():
                return result
        except retry as exc:
            last_error = exc
        time.sleep(0.05)
    raise TimeoutError(f"condition did not become true in {timeout}s ({last_error!r})")


def disk_sizes(root):
    sizes = {}
    for path in root.rglob("*"):
        if path.is_file() and path.name != "index-comparison.cfg":
            try:
                sizes[str(path.relative_to(root))] = path.stat().st_size
            except FileNotFoundError:
                pass  # Compaction can retire a file while it is being listed.
    return sizes


def unique_disk_bytes(root, names):
    """Count a hard-linked SST once even when a checkpoint references it."""
    inodes = {}
    for name in names:
        try:
            entry = (root / name).stat()
        except FileNotFoundError:
            continue
        inodes[(entry.st_dev, entry.st_ino)] = entry.st_size
    return sum(inodes.values())


class Container:
    def __init__(self, engine, root, logs, capped=False):
        self.engine = engine
        self.root = root.absolute()
        self.logs = logs
        self.name = f"index-comparison-{engine.NAME}"
        self.capped = capped
        self.pid = None
        engine.prepare(self.root)

    def start(self):
        caps = ("--memory=512m", "--memory-swap=512m") if self.capped else ()
        run("docker", "run", "--detach", "--name", self.name, "--network", "host",
            "--mount", f"type=bind,source={self.root},target=/data",
            *caps, IMAGE, *self.engine.argv(), stdout=subprocess.DEVNULL)
        self.pid = int(self.inspect(".State.Pid"))
        if not self.pid:
            raise RuntimeError(f"engine exited at launch: {self.inspect('.State')}")

    def inspect(self, field):
        return run("docker", "inspect", "--format", "{{json " + field + "}}", self.name,
                   capture_output=True).stdout.strip()

    def memory(self):
        if not self.pid:
            return {}
        fields = dict.fromkeys(("VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem"))
        try:
            with open(f"/proc/{self.pid}/status") as stream:
                for line in stream:
                    key, _, value = line.partition(":")
                    if key in fields:
                        fields[key] = int(value.split()[0]) / 1024
        except (FileNotFoundError, ProcessLookupError):
            return {}
        return {key: value for key, value in fields.items() if value is not None}

    def alive(self):
        return bool(self.pid and Path(f"/proc/{self.pid}/status").exists())

    def finish(self, label, kill=False):
        self.engine.mark_restart()
        state = subprocess.run(
            ("docker", "inspect", "--format", "{{json .State}}", self.name),
            text=True, capture_output=True,
        )
        if state.returncode:
            return {}
        if kill and json.loads(state.stdout)["Running"]:
            run("docker", "kill", "--signal", "KILL", self.name, stdout=subprocess.DEVNULL)
        elif json.loads(state.stdout)["Running"]:
            run("docker", "stop", "--signal", "SIGINT", "--time", "120", self.name,
                stdout=subprocess.DEVNULL)
        final = json.loads(self.inspect(".State"))
        with (self.logs / f"{label}.log").open("wb") as output:
            run("docker", "logs", self.name, stdout=output, stderr=subprocess.STDOUT)
        run("docker", "rm", self.name, stdout=subprocess.DEVNULL)
        self.pid = None
        return final

    @contextmanager
    def sample(self):
        peak = {}
        done = threading.Event()

        def record():
            while True:
                for name, mb in self.memory().items():
                    peak[name] = max(mb, peak.get(name, 0))
                if done.wait(0.025):
                    return

        worker = threading.Thread(target=record)
        worker.start()
        try:
            yield peak
        finally:
            done.set()
            worker.join()


def require_rss(stats, field="VmRSS"):
    if field not in stats:
        raise RuntimeError(f"could not read {field} from engine process")
    return round(stats[field], 3)


def quantile(data, percent):
    values = sorted(data)
    # Same zero-based positions as the kit baseline at N=500.
    return round(values[min(len(values) - 1, int(len(values) * percent))], 3)


def summarize(latencies):
    return {f"p{int(p * 100)}": quantile(latencies, p) for p in (0.5, 0.95, 0.99)}


def workload(engine, queries, mode, callers, bases, warmup=()):
    def task(query):
        start = time.perf_counter()
        hits = engine.search(query, mode)
        elapsed = (time.perf_counter() - start) * 1000
        if len(hits) > TOP or len(hits) != len(set(hits)):
            raise RuntimeError(f"invalid result for query {query['id']}")
        if any(not 0 <= item < len(bases) for item in hits):
            raise RuntimeError(f"unknown passage for query {query['id']}")
        if mode == "based" and any(bases[item] not in query["bases"] for item in hits):
            raise RuntimeError(f"base filter leak for query {query['id']}")
        return elapsed, hits

    with ThreadPoolExecutor(max_workers=callers) as pool:
        list(pool.map(task, warmup))
        start = time.perf_counter()
        outcomes = list(pool.map(task, queries))
        qps = len(queries) / (time.perf_counter() - start)
    return {**summarize([item[0] for item in outcomes]), "qps": round(qps, 3)}, {
        str(query["id"]): result[1] for query, result in zip(queries, outcomes)
    }


def raw_witness(root, rows):
    """Positive literal witnesses only. Compression can hide either pattern."""
    patterns = {}
    for row in rows:
        marker = f"marker{row['file']:06d}".encode()
        passages = patterns.setdefault(marker, [])
        text = row["text"].encode()
        if marker in text:
            passages.append((row["id"], text, text.index(marker)))
    matcher = re.compile(b"marker(?:" + b"|".join(key[6:] for key in patterns) + b")")
    overlap = 2 * max(len(row["text"]) for row in rows)
    found = {}
    skipped = []
    for key in disk_sizes(root):
        try:
            with (root / key).open("rb") as stream:
                tail = b""
                while chunk := stream.read(2 * 1024 * 1024):
                    buf = tail + chunk
                    for hit in matcher.finditer(buf):
                        marker = hit.group()
                        entry = found.setdefault(key, {"markers": set(), "passage_texts": set()})
                        entry["markers"].add(int(marker[6:]))
                        for ident, text, offset in patterns[marker]:
                            start = hit.start() - offset
                            if start >= 0 and buf.startswith(text, start):
                                entry["passage_texts"].add(ident)
                    tail = buf[-overlap:]
        except FileNotFoundError:
            skipped.append(key)
    return {
        "files": {path: {key: sorted(ids) for key, ids in hits.items()} for path, hits in found.items()},
        "retired_during_scan": skipped,
    }


class Suite:
    def __init__(self, engine, data, output, destination, document, smoke):
        self.engine = engine
        self.data = data
        self.output = output
        self.destination = destination
        self.document = document
        self.smoke = smoke
        self.results = document["smoke"] if smoke else document
        self.logs = output / ("smoke-logs" if smoke else "full-logs")
        self.logs.mkdir(parents=True, exist_ok=True)
        self.stage_root = output / ("smoke-db" if smoke else "full-db")
        self.stage_root.mkdir()
        self.meta = json.loads((data / "meta.json").read_text())
        self.queries = list(read_jsonl(data / "queries.jsonl"))
        self.fresh = list(read_jsonl(data / "new_file.jsonl"))
        self.bases = []
        self.marked = {}
        for row in read_jsonl(data / "corpus.jsonl"):
            if row["id"] != len(self.bases):
                raise ValueError("corpus ids must be contiguous")
            self.bases.append(row["base"])
            if 123 <= row["file"] <= 224:
                self.marked.setdefault(row["file"], []).append(row)
        self.answers = {}
        self.errors = []

    def save(self):
        atomic_json(self.destination, self.document)

    def set(self, key, value, reason=None):
        self.results[key] = value
        if reason:
            self.results["reasons"][key] = reason
        else:
            self.results["reasons"].pop(key, None)
        self.save()

    @contextmanager
    def stage(self, key, required=True):
        try:
            yield
        except Exception as exc:
            traceback.print_exc()
            self.results.setdefault("errors", {})[key] = str(exc)
            if key in self.results["reasons"]:
                self.set(key, None, str(exc))
            if required:
                self.errors.append(key)
            self.save()

    def start(self, server, mode, probe=None):
        start = time.perf_counter()
        server.start()
        wait_until(lambda: self.engine.ready(server), timeout=300, retry=(OSError,))
        hits = self.engine.search(probe or self.queries[0], mode)
        return time.perf_counter() - start, hits

    def build(self, server, scope, key):
        with server.sample() as memory:
            start = time.perf_counter()
            self.engine.create()
            self.engine.ingest(read_jsonl(self.data / "corpus.jsonl"), scope)
            self.engine.settle()
            self.engine.verify_count(scope, self.meta["passages"])
            elapsed = time.perf_counter() - start
            last = server.memory()
        sizes = disk_sizes(server.root)
        value = {"build_s": round(elapsed, 3), "build_peak_mb": require_rss(last, "VmHWM"),
                 "disk_bytes": unique_disk_bytes(server.root, sizes), "memory_sample_peak_mb": memory,
                 "storage_bytes_by_path_including_links": group_sizes(sizes)}
        if key:
            self.set(key, value)
        else:
            for name in ("build_s", "build_peak_mb", "disk_bytes"):
                self.set(name, value[name])
            self.results["all_index_build_detail"] = value
            self.save()

    def queries_for(self, server, mode):
        peaks = []
        for n in CALLERS:
            key = f"{mode}_{n}"
            with self.stage(key):
                trials = []
                for _ in range(3):
                    with server.sample() as peak:
                        metrics, answers = workload(self.engine, self.queries, mode, n, self.bases,
                                                    warmup=self.queries[:50])
                    trials.append(({**metrics, "peak_mb": require_rss(peak)}, answers))
                ordered = sorted(trials, key=lambda trial: trial[0]["p50"])
                median, answers = ordered[1]
                spread = {name: [min(t[0][name] for t in trials), max(t[0][name] for t in trials)]
                          for name in median}
                self.set(key, {**median, "spread_min_max": spread,
                               "trials": [t[0] for t in trials]})
                peaks.extend(t[0]["peak_mb"] for t in trials)
                if n == 1:
                    self.answers[mode] = answers
        return peaks

    def cold(self, server, mode):
        key = f"cold_{mode}"
        with self.stage(key):
            server.finish(f"before-{key}")
            run("sudo", "-n", "sh", "-c", "echo 3 > /proc/sys/vm/drop_caches")
            start = time.perf_counter()
            server.start()
            wait_until(lambda: self.engine.ready(server), timeout=300, retry=(OSError,))
            # The readiness request does not query the index. Time the first serial 50 directly.
            metrics, _ = workload(self.engine, self.queries[:50], mode, 1, self.bases)
            self.set(key, {**metrics, "start_through_first_50_s": round(time.perf_counter() - start, 3)})

    def constrained(self, server, mode):
        key = f"small_memory_{mode}"
        with self.stage(key):
            server.finish(f"before-{key}")
            limited = Container(self.engine, server.root, self.logs, capped=True)
            error = None
            metrics = None
            try:
                opening, _ = self.start(limited, mode)
                with limited.sample() as memory:
                    metrics, _ = workload(self.engine, self.queries, mode, 1, self.bases,
                                          warmup=self.queries[:50])
                metrics.update(open_s=round(opening, 3), peak_mb=require_rss(memory))
                normal = self.results[f"{mode}_1"]
                if normal:
                    metrics["p95_ratio"] = round(metrics["p95"] / normal["p95"], 3)
            except Exception as exc:
                error = str(exc)
            finally:
                state = limited.finish(key)
            if error:
                self.set(key, {"works": False, "oom_killed": state.get("OOMKilled"),
                               "exit_code": state.get("ExitCode"), "metrics": None, "reason": error})
            else:
                self.set(key, {"works": True, "oom_killed": state.get("OOMKilled"), "metrics": metrics})
        if not server.alive():
            self.start(server, mode)

    def verify_marker(self, rows, mode):
        example = rows[0]
        marker = f"marker{example['file']:06d}"
        expected = {row["id"] for row in rows if marker in row["text"].split()}
        query = {"id": -1, "text": marker, "bases": [example["base"]]}
        return query, expected, self.engine.search(query, mode)

    def delete(self, server, mode, count, files):
        target = list(itertools.chain.from_iterable(self.marked[f] for f in files))
        hidden = f"delete_{count}_hidden_s"
        physical = f"delete_{count}_physical_s"
        evidence = f"delete_{count}_evidence"
        with self.stage(hidden):
            for file in files:
                _, expected, hits = self.verify_marker(self.marked[file], mode)
                if not expected or set(hits) != expected:
                    raise RuntimeError(f"pre-delete marker mismatch for file {file}: {hits}")
            before = raw_witness(server.root, target)
            fst_before = self.engine.dictionary(self.marked[files[0]][0], mode)
            before_sizes = disk_sizes(server.root)
            before_bytes = unique_disk_bytes(server.root, before_sizes)
            start = time.perf_counter()
            self.engine.delete(target, mode)
            acknowledged_s = time.perf_counter() - start

            def gone():
                return all(not self.verify_marker(self.marked[file], mode)[2] for file in files)

            wait_until(gone)
            hidden_s = time.perf_counter() - start
            remaining = self.engine.objects_present(target, mode)
            if remaining:
                raise RuntimeError(f"{len(remaining)} deleted passage ids still live")
            self.set(hidden, round(hidden_s, 3))
            self.set(evidence, {"before": before, "dictionary_before": fst_before,
                                "bytes_before": before_bytes, "acknowledged_s": round(acknowledged_s, 3)})
            with self.stage(evidence):
                immediate = raw_witness(server.root, target)
                fst_after = self.engine.dictionary(self.marked[files[0]][0], mode)
                compact_start = time.perf_counter()
                maintenance = self.engine.purge_probe()
                compact_s = round(time.perf_counter() - compact_start, 3)
                after = raw_witness(server.root, target)
                literal_clear_s = (round(time.perf_counter() - start, 3)
                                   if before["files"] and not after["files"] and not after["retired_during_scan"]
                                   else None)
                after_sizes = disk_sizes(server.root)
                self.set(evidence, {**self.results[evidence], "after_delete": immediate,
                                    "dictionary_after_delete": fst_after,
                                    "maintenance": maintenance, "maintenance_s": compact_s,
                                    "after_maintenance": after,
                                    "literal_witness_clear_observed_s": literal_clear_s,
                                    "dictionary_after_maintenance": self.engine.dictionary(
                                        self.marked[files[0]][0], mode),
                                    "bytes_after": unique_disk_bytes(server.root, after_sizes),
                                    "preexisting_files_gone": sorted(before_sizes.keys() - after_sizes.keys())})
                self.set(physical, None, "Literal scans cannot prove purge across encoded data or obsolete logs. "
                         "The evidence records positive witnesses and maintenance cost.")

    def traffic(self, mode, operation):
        start = threading.Event()
        done = threading.Event()
        latency = []
        background_errors = []

        def caller():
            for query in itertools.cycle(self.queries):
                if done.is_set():
                    return
                before = time.perf_counter()
                start.set()
                try:
                    self.engine.search(query, mode)
                except Exception as exc:
                    background_errors.append(str(exc))
                    return
                latency.append((before, time.perf_counter()))

        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in range(8):
                pool.submit(caller)
            try:
                if not start.wait(30):
                    raise RuntimeError("background search did not start")
                operation()
            finally:
                done.set()
        return latency, background_errors

    def freshness(self, mode):
        with self.stage("fresh_s"):
            write_span = []

            def operation():
                query, expected, hits = self.verify_marker(self.fresh, mode)
                if hits:
                    raise RuntimeError("fresh marker already visible")
                start = time.perf_counter()

                def visible():
                    while time.perf_counter() - start < 180:
                        probe_start = time.perf_counter()
                        if expected.issubset(self.engine.search(query, mode)):
                            seen = time.perf_counter()
                            return seen, probe_start
                        time.sleep(0.025)
                    raise TimeoutError("new marker is not searchable")

                with ThreadPoolExecutor(max_workers=1) as observer:
                    result = observer.submit(visible)
                    self.engine.ingest(iter(self.fresh), mode)
                    ack = time.perf_counter()
                    seen, probe_start = result.result()
                write_span.extend((start, seen))
                self.set("fresh_s", round(seen - start, 3))
                self.results["fresh_detail"] = {
                    "all_passages_ack_s": round(ack - start, 3),
                    "successful_probe_start_s": round(probe_start - start, 3),
                    "marker_passages": sorted(expected),
                }

            latency, failures = self.traffic(mode, operation)
            start, seen = write_span
            overlap_ms = [(end - begin) * 1000 for begin, end in latency if begin <= seen and end >= start]
            self.results["fresh_detail"].update(overlapping_searches=len(overlap_ms), search_errors=failures)
            if failures:
                self.errors.append("fresh_search")
            self.set("fresh_search_p95_ms", quantile(overlap_ms, 0.95) if overlap_ms else None,
                     None if overlap_ms else "no successful overlapping queries")
            normal = self.results[f"{mode}_8"]
            if overlap_ms and normal:
                self.results["fresh_detail"]["p95_ratio_vs_normal_8"] = round(
                    self.results["fresh_search_p95_ms"] / normal["p95"], 3)
                self.save()

    def crash(self, server, mode):
        with self.stage("crash"):
            extra_file = self.fresh[0]["file"] + 20
            # Pad only the interrupted group to exercise the streaming import boundary.
            rows = [{**row, "id": extra_file * 40 + i, "file": extra_file,
                     "text": row["text"].replace(f"marker{row['file']:06d}", f"marker{extra_file:06d}")
                     + (" crashpadding" * 500 if i else "")}
                    for i, row in enumerate(self.fresh)]
            self.engine.ingest(iter(rows[:1]), mode)
            state = {}
            interrupted = {}

            def kill():
                with self.engine.interrupted_insert(rows[1:], mode) as detail:
                    interrupted.update(detail)
                    state.update(server.finish(f"crash-{mode}", kill=True))

            _, errors_during_kill = self.traffic(mode, kill)
            if state.get("ExitCode") != 137 or state.get("OOMKilled"):
                raise RuntimeError(f"did not observe a SIGKILL exit: {state}")
            recovered_s, _ = self.start(server, mode)
            committed = self.engine.objects_present(self.fresh + rows[:1], mode)
            earlier = self.engine.objects_present(self.marked[224][:1], mode)
            unacked = self.engine.objects_present(rows[1:], mode)
            _, expected, hits = self.verify_marker(self.fresh, mode)
            usable = bool(earlier and expected.issubset(hits))
            preserved = committed == {row["id"] for row in self.fresh + rows[:1]}
            expected_count = None
            count_error = None
            if all(self.results[f"delete_{n}_hidden_s"] is not None for n in (1, 100)):
                expected_count = self.meta["passages"] - 101 * 40 + len(committed) + len(unacked)
                try:
                    self.engine.verify_count(mode, expected_count)
                except Exception as exc:
                    count_error = str(exc)
            self.set("crash", {"usable": usable, "acknowledged_passages_present": preserved,
                               "acknowledged_recovered": sorted(committed),
                               "unacknowledged_recovered": sorted(unacked),
                               "interrupted_request": interrupted,
                               "exit_code": state["ExitCode"], "recovery_first_answer_s": round(recovered_s, 3),
                               "background_errors": errors_during_kill, "expected_count": expected_count,
                               "count_error": count_error})
            if not usable or not preserved or count_error:
                self.errors.append("crash")

    def mutations(self, server, mode):
        self.delete(server, mode, 1, [123])
        self.delete(server, mode, 100, list(range(124, 224)))
        self.freshness(mode)
        self.crash(server, mode)

    def fixture(self, scope, modes):
        server = Container(self.engine, self.stage_root / scope, self.logs)
        peaks = []
        try:
            server.start()
            wait_until(lambda: self.engine.ready(server), timeout=300, retry=(OSError,))
            self.build(server, scope, "based_index_build" if scope == "based" else None)
            server.finish(f"{scope}-build")
            elapsed, _ = self.start(server, scope)
            idle = server.memory()
            if scope == "based":
                self.set("based_index_open", {"open_s": round(elapsed, 3), "idle_mb": require_rss(idle),
                                              "rss_breakdown_mb": idle})
            else:
                self.set("open_s", round(elapsed, 3))
                self.set("idle_mb", require_rss(idle))
                self.set("idle_rss_breakdown_mb", idle)
            for mode in modes:
                peaks.extend(self.queries_for(server, mode))
            for mode in modes:
                self.cold(server, mode)
            for mode in modes:
                self.constrained(server, mode)
            if scope == "all":
                self.mutations(server, scope)
        finally:
            server.finish(f"{scope}-final")
        return peaks

    def execute(self):
        peak = []
        scopes = {"all": ("all",), "based": ("based",)} if self.engine.SEPARATE_BASED else {"all": MODES}
        if not self.engine.SEPARATE_BASED:
            for key in ("based_index_build", "based_index_open"):
                self.set(key, None, "Based searches use the same physical index as all searches.")
        for scope, modes in scopes.items():
            with self.stage(f"{scope}_fixture"):
                peak.extend(self.fixture(scope, modes))
        if peak:
            self.set("search_peak_mb", max(peak))
        with self.stage("quality"):
            answers_path = self.output / ("smoke-answers.json" if self.smoke else "answers.json")
            atomic_json(answers_path, self.answers)
            score = json.loads(run(sys.executable, str(HERE / "score.py"), str(self.data),
                                   str(answers_path), capture_output=True).stdout)
            if set(score) != {"all@10", "all@150", "based@10", "based@150"}:
                raise RuntimeError(f"incomplete score: {score}")
            self.set("quality", score)
        with self.stage("ranking_probe"):
            self.set("ranking_probe", self.engine.probe(self.stage_root / "probe", self.logs))
        with self.stage("vectors"):
            self.engine.vectors(self)
        if self.errors:
            raise SystemExit(f"index comparison failures: {', '.join(self.errors)}")


def group_sizes(sizes):
    groups = {}
    for name, size in sizes.items():
        directory = name.split("/", 1)[0] if "/" in name else "(root)"
        groups[directory] = groups.get(directory, 0) + size
    return groups


def main():
    import engine

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("init", "smoke", "full", "embedded"))
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exit-code", type=int)
    args = parser.parse_args()
    path = args.output / "result.json"
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "init":
        document = result_template(engine)
        document["run_id"] = int(os.environ["GITHUB_RUN_ID"])
        document["run_attempt"] = int(os.environ["GITHUB_RUN_ATTEMPT"])
        document.pop("run_id_reason")
        document["runner"] = {"os": os.environ.get("ImageOS"), "image_version": os.environ.get("ImageVersion"),
                              "cpus": len(os.sched_getaffinity(0)), "arch": os.uname().machine,
                              "meminfo": Path("/proc/meminfo").read_text().splitlines()[0]}
        document["metadata_reasons"].pop("runner")
        atomic_json(path, document)
        return
    document = json.loads(path.read_text())
    if args.stage == "embedded":
        if args.exit_code is None:
            parser.error("embedded requires --exit-code")
        document["embedded_smoke"] = {"passed": args.exit_code == 0, "exit_code": args.exit_code}
        document["reasons"].pop("embedded_smoke", None)
        atomic_json(path, document)
        return
    document["binary_bytes"] = (HERE.parent / "dist" / "server").stat().st_size
    document["metadata_reasons"].pop("binary_bytes", None)
    smoke = args.stage == "smoke"
    if smoke:
        document["smoke"] = {**empty_metrics(), "reasons": dict.fromkeys(empty_metrics(), NOT_RUN)}
        document.pop("smoke_reason")
    if engine.NAME == "typesense":
        destination = document["smoke"] if smoke else document
        destination["reasons"]["embedded_smoke"] = "The reviewed Typesense build is a C++ server."
    suite = Suite(engine, args.data, args.output, path, document, smoke)
    suite.results["corpus"] = suite.meta
    suite.save()
    suite.execute()


if __name__ == "__main__":
    main()
