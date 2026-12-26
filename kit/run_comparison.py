"""Run the index comparison on a Linux Actions runner."""
import argparse
import concurrent.futures as futures
import contextlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time


TIMEOUT = 45
MEMORY_LIMIT = 512 * 1024**2
SCOPES = ('all', 'based')
CALLERS = (1, 8, 25)
PHASES = ('build', 'open', 'search', 'cold', 'small_memory', 'deletion', 'fresh', 'crash', 'shards', 'vectors')


def placeholder(reason):
    fields = ('build_s build_peak_mb disk_bytes segments document_count open_s idle_mb search_peak_mb '
              'quality cold small_memory fresh_s fresh_p95_ms fresh_baseline_p95_ms fresh_samples fresh_found '
              'crash_usable crash_committed_present crash_uncommitted_absent crash_reader_stable crash_stage crash_writer_lock '
              'shard_scores filter_scores vector_exact_p50_ms vector_exact_p95_ms vector_exact_peak_mb vector_exact_disk_bytes '
              'vector_approx_p50_ms vector_approx_p95_ms vector_recall_at_150 vector_approx_peak_mb '
              'vector_disk_bytes vector_build_s vector_build_peak_mb vector_layout vector_probes')
    result = dict.fromkeys(fields.split())
    result['quality'] = dict.fromkeys(f'{scope}@{k}' for scope in SCOPES for k in (10, 150))
    for scope in SCOPES:
        for callers in CALLERS:
            result[f'{scope}_{callers}'] = dict.fromkeys(('p50', 'p95', 'p99', 'qps', 'peak_mb', 'runs', 'spread'))
    for label in ('delete_1', 'delete_100', 'delete_50k_1'):
        for name in ('hidden_s', 'purged_s', 'maintenance_s', 'maintenance_peak_mb', 'disk_before_bytes',
                     'disk_deleted_bytes', 'disk_final_bytes', 'raw_hits', 'method', 'verified',
                     'markers_before', 'markers_after', 'docs_after'):
            result[f'{label}_{name}'] = None
    result['reasons'] = {phase: reason for phase in (*PHASES, 'delete_1', 'delete_100', 'delete_50k_1')}
    result['default_null_reason'] = reason
    return result


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def measure_process(args, *, env=None, timeout=1800):
    start = time.perf_counter()
    # GNU time collects the peak even if the command exits before /proc can be sampled.
    command = ['/usr/bin/time', '-f', 'INDEX_PEAK_KIB=%M', *map(str, args)]
    with subprocess.Popen(command, stderr=subprocess.PIPE, text=True, env=env, start_new_session=True) as process:
        try:
            _, error_log = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise
    peak = None
    for line in error_log.splitlines():
        if line.startswith('INDEX_PEAK_KIB='):
            peak = int(line.split('=', 1)[1]) / 1024
        else:
            print(line, file=sys.stderr)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return time.perf_counter() - start, peak


def tree_bytes(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


def memory(pid, key):
    try:
        with open(f'/proc/{pid}/status', encoding='ascii') as stream:
            for line in stream:
                if line.startswith(key + ':'):
                    return int(line.split()[1]) / 1024
    except FileNotFoundError:
        pass
    return None


def peak_for_window(pid, operation):
    done = threading.Event()
    samples = []

    def sample():
        while not done.is_set():
            samples.append(memory(pid, 'VmRSS') or 0)
            done.wait(0.01)

    worker = threading.Thread(target=sample)
    worker.start()
    try:
        return operation(), samples
    finally:
        done.set()
        worker.join()


class Engine:
    def __init__(self, binary, *paths, cgroup=None):
        args = [str(binary), 'serve', *map(str, paths)]
        if cgroup:
            args = ['bash', '-ec', 'printf "%s\\n" "$$" | sudo -n tee "$1/cgroup.procs" >/dev/null; '
                    'shift; exec "$@"', 'index-comparison', str(cgroup), *args]
        self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, encoding='utf-8', bufsize=1)
        self.pending = {}
        self.lock = threading.Lock()
        self.seq = 0
        self.ready = queue.Queue()
        self.receiver = threading.Thread(target=self._receive)
        self.receiver.start()

    def _receive(self):
        try:
            for line in self.process.stdout:
                message = json.loads(line)
                if message.get('ready'):
                    self.ready.put(message)
                    continue
                with self.lock:
                    pending = self.pending.pop(message.pop('seq'))
                if 'error' in message:
                    pending.set_exception(RuntimeError(message['error']))
                else:
                    pending.set_result(message)
            problem = RuntimeError(f'engine exited, status {self.process.poll()}')
        except (ValueError, KeyError, OSError) as exc:
            problem = RuntimeError(f'engine protocol failed: {exc}')
        with self.lock:
            for pending in self.pending.values():
                pending.set_exception(problem)
            self.pending.clear()
        self.ready.put(problem)

    def submit(self, op, **kwargs):
        with self.lock:
            self.seq += 1
            pending = futures.Future()
            self.pending[self.seq] = pending
            wire = json.dumps(dict(op=op, seq=self.seq, **kwargs))
            self.process.stdin.write(wire + '\n')
            self.process.stdin.flush()
            return pending

    def call(self, op, **kwargs):
        return self.submit(op, **kwargs).result(timeout=TIMEOUT)

    def query(self, q, scope):
        return self.call('query', text=q['text'], bases=q['bases'] if scope == 'based' else [])

    def __enter__(self):
        try:
            msg = self.ready.get(timeout=TIMEOUT)
            if isinstance(msg, Exception):
                raise msg
        except BaseException:
            self.stop(force=True)
            raise
        return self

    def stop(self, force=False):
        if force and self.process.poll() is None:
            self.process.kill()
        with contextlib.suppress(BrokenPipeError):
            self.process.stdin.close()
        try:
            code = self.process.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            raise
        finally:
            self.receiver.join(timeout=TIMEOUT)
            self.process.stdout.close()
        return code

    def __exit__(self, exc_type, exc, trace):
        code = self.stop(force=exc is not None)
        if exc is None and code != 0:
            raise RuntimeError(f'engine exit code {code}')


@contextlib.contextmanager
def memory_cgroup():
    root = Path('/sys/fs/cgroup')
    group = root / f'index-comparison-{os.getpid()}'
    subprocess.run(['sudo', '-n', 'mkdir', str(group)], check=True)
    try:
        for setting, value in [('memory.max', MEMORY_LIMIT), ('memory.swap.max', 0)]:
            subprocess.run(['sudo', '-n', 'tee', str(group / setting)], input=f'{value}\n',
                           text=True, stdout=subprocess.DEVNULL, check=True)
            if (group / setting).read_text().strip() != str(value):
                raise RuntimeError(f'cgroup failed to apply {setting}')
        yield group
    finally:
        subprocess.run(['sudo', '-n', 'rmdir', str(group)], check=True)


def percentiles(ms):
    ordered = sorted(ms)
    return {f'p{p}': round(ordered[min(len(ordered) - 1, p * len(ordered) // 100)], 4)
            for p in (50, 95, 99)}


def timed_queries(engine, qs, scope, callers):
    def run():
        start = time.perf_counter()
        with futures.ThreadPoolExecutor(max_workers=callers) as pool:
            answers = list(pool.map(lambda q: engine.query(q, scope), qs))
        return answers, len(answers) / (time.perf_counter() - start)

    (answers, qps), samples = peak_for_window(engine.process.pid, run)
    return {**percentiles([a['ms'] for a in answers]), 'qps': round(qps, 3),
            'peak_mb': round(max(samples), 3)}, answers


def ranking(engine, qs, result, data, scratch):
    answers = {}
    for scope in SCOPES:
        for callers in CALLERS:
            for q in qs[:50]:
                engine.query(q, scope)
            repeats = [timed_queries(engine, qs, scope, callers) for _ in range(3)]
            median_run, replies = sorted(repeats, key=lambda trial: trial[0]['p50'])[1]
            runs = [metrics for metrics, _ in repeats]
            result[f'{scope}_{callers}'] = {**median_run, 'runs': runs, 'spread': {
                k: [min(trial[k] for trial in runs), max(trial[k] for trial in runs)] for k in median_run}}
            answers[scope] = {str(q['id']): reply['ids'] for q, reply in zip(qs, replies, strict=True)}
        print(f'{scope}: warm searches complete', flush=True)
    result['search_peak_mb'] = memory(engine.process.pid, 'VmHWM')
    path = scratch / 'answers.json'
    write_json(path, answers)
    result['quality'] = json.loads(subprocess.check_output(
        [sys.executable, str(Path(__file__).with_name('score.py')), str(data), str(path)], text=True))


def cold(binary, idx, qs):
    subprocess.run(['sudo', '-n', 'sh', '-c', 'sync; echo 3 > /proc/sys/vm/drop_caches'], check=True)
    with Engine(binary, idx) as engine:
        return percentiles([engine.query(q, 'all')['ms'] for q in qs[:50]])


def limit_memory(binary, idx, qs, result):
    with memory_cgroup() as group:
        limited = {'limit_bytes': MEMORY_LIMIT, 'swap_bytes': 0, 'works': False}
        try:
            with Engine(binary, idx, cgroup=group) as engine:
                for scope in SCOPES:
                    for q in qs[:50]:
                        engine.query(q, scope)
                    for callers in CALLERS:
                        measured, _ = timed_queries(engine, qs, scope, callers)
                        base = result[f'{scope}_{callers}']['p95']
                        measured['p95_ratio'] = measured['p95'] / base if base else None
                        limited[f'{scope}_{callers}'] = measured
            limited['works'] = True
        except (RuntimeError, OSError, TimeoutError, queue.Empty) as exc:
            limited['failure'] = f'{type(exc).__name__}: {exc}'
        limited['events'] = (group / 'memory.events').read_text().strip()
        peak_file = group / 'memory.peak'
        limited['cgroup_peak_bytes'] = int(peak_file.read_text()) if peak_file.exists() else None
    return limited


def raw_hits(path, needles):
    # Literal matches are positive evidence only. Dictionaries can encode terms.
    hits = {}
    wanted = set(needles)
    marker = re.compile(rb'marker[0-9]{6}')
    tail_size = max(map(len, needles)) - 1
    for file in sorted(path.rglob('*')):
        if not file.is_file():
            continue
        found = set()
        tail = b''
        with file.open('rb') as stream:
            while block := stream.read(1024 * 1024):
                window = tail + block
                found.update(match.group() for match in marker.finditer(window) if match.group() in wanted)
                tail = window[-tail_size:]
        if found:
            hits[str(file.relative_to(path))] = [needle.decode() for needle in sorted(found)]
    return hits


def probe(engine, files):
    return engine.call('query', files=files)['ids']


def deletions(engine_name, binary, source, corpus, scratch, n, result, expected, label):
    idx = scratch / f'{label}-working'
    target = scratch / f'{label}-compact'
    old = scratch / f'{label}-old'
    deleted = list(range(123, 123 + n))

    def record(k, v):
        result[f'{label}_{k}'] = v

    shutil.copytree(source, idx)
    record('disk_before_bytes', tree_bytes(idx))
    markers = [f'marker{f:06d}'.encode() for f in deleted]
    raw = {'before': raw_hits(idx, markers)}
    original_zaps = {p.relative_to(idx) for p in idx.rglob('*.zap')}
    marker_probe = ' '.join(marker.decode() for marker in (markers[0], markers[-1])[:1 if n == 1 else 2])
    with Engine(binary, idx) as engine:
        before = len(engine.call('query', text=marker_probe)['ids'])
        record('markers_before', before)
        if len(probe(engine, [123])) != 40 or before != (4 if n == 1 else 8):
            raise RuntimeError('deletion control passages or marker missing before delete')
        start = time.perf_counter()
        engine.call('delete', files=deleted)
        after = len(engine.call('query', text=marker_probe)['ids'])
        record('markers_after', after)
        if after or probe(engine, deleted):
            raise RuntimeError('deleted passages still returned')
        record('hidden_s', time.perf_counter() - start)
        docs = engine.call('count')['count']
        record('docs_after', docs)
        if docs != expected - 40 * n:
            raise RuntimeError('delete changed the document count by an unexpected amount')
    closed = time.perf_counter()
    record('disk_deleted_bytes', tree_bytes(idx))
    raw['after_delete'] = raw_hits(idx, markers)
    start_maintenance = time.perf_counter()
    if engine_name == 'xapian':
        _, peak = measure_process([binary, 'compact', idx, target])
        method = 'Database::compact into a new directory, swap after close, unlink the original directory'
    else:
        _, peak = measure_process([binary, 'compact', idx])
        remove_all_inputs = bool(original_zaps) and not any((idx / p).exists() for p in original_zaps)
        method = 'Scorch ForceMerge, close, verify that every original zap file was retired'
        if not remove_all_inputs:
            filtered = scratch / f'{label}-filtered.jsonl'
            deleted_set = set(deleted)
            with corpus.open() as inp, filtered.open('w') as out:
                for line in inp:
                    if json.loads(line)['file'] not in deleted_set:
                        out.write(line)
            _, rebuild_peak = measure_process([binary, 'build', target, filtered])
            peak = max(peak, rebuild_peak)
            method = 'Scorch ForceMerge left original zap files. Rebuild live corpus, swap and unlink the original directory'
    if target.exists():
        with Engine(binary, target) as rebuilt:
            if rebuilt.call('count')['count'] != expected - n * 40 or probe(rebuilt, deleted):
                raise RuntimeError('compacted index failed validation')
        idx.rename(old)
        target.rename(idx)
        shutil.rmtree(old)
    purge_complete = time.perf_counter()
    raw['after_purge'] = raw_hits(idx, markers)
    record('raw_hits', raw)
    record('maintenance_s', purge_complete - start_maintenance)
    record('maintenance_peak_mb', peak)
    record('disk_final_bytes', tree_bytes(idx))
    record('method', method)
    with Engine(binary, idx) as verified:
        ok = (not raw['after_purge'] and verified.call('count')['count'] == expected - n * 40
              and not probe(verified, deleted) and not verified.call('query', text=marker_probe)['ids'])
    record('verified', ok)
    if not ok:
        raise RuntimeError('post-purge verification failed')
    record('purged_s', (closed - start) + (purge_complete - start_maintenance))
    shutil.rmtree(idx)


def fresh(binary, idx, data, qs, result, marker, expected):
    with Engine(binary, idx) as engine:
        if engine.call('query', text=marker)['ids']:
            raise RuntimeError('new marker already present')
        steady = threading.Event()
        stop = threading.Event()
        samples = []

        def traffic(caller):
            sequence = caller
            while not stop.is_set():
                q = qs[sequence % len(qs)]
                start = time.perf_counter()
                response = engine.query(q, 'all')
                samples.append((start, time.perf_counter(), response['ms']))
                if len(samples) >= 500:
                    steady.set()
                sequence += 8

        with futures.ThreadPoolExecutor(8) as pool:
            background = [pool.submit(traffic, i) for i in range(8)]
            try:
                if not steady.wait(timeout=TIMEOUT):
                    raise TimeoutError('freshness background searches never reached steady sample count')
                start = time.perf_counter()
                write = engine.submit('add', path=str(data / 'new_file.jsonl'))
                while time.perf_counter() - start < TIMEOUT:
                    if len(engine.call('query', text=marker)['ids']) == 4:
                        end = time.perf_counter()
                        break
                    if write.done():
                        write.result()
                    time.sleep(0.002)
                else:
                    raise TimeoutError('fresh marker never returned')
                write.result(timeout=TIMEOUT)
            finally:
                stop.set()
            for worker in background:
                worker.result()
        if engine.call('count')['count'] != expected + 40:
            raise RuntimeError('published file had the wrong document count')
        before = [ms for _, completed, ms in samples if completed <= start][-500:]
        during = [ms for began, completed, ms in samples if began < end and completed > start]
        result.update(fresh_s=end - start, fresh_baseline_p95_ms=percentiles(before)['p95'],
                      fresh_found=4, fresh_samples=len(during),
                      fresh_p95_ms=percentiles(during)['p95'] if during else None)
        if not during:
            result['reasons']['fresh_p95_ms'] = 'no search overlapped the write window'


def crash(engine_name, binary, idx, data, scratch, qs, result, marker, expected):
    deferred = scratch / 'uncommitted.jsonl'
    uncommitted = 'markercrashprobe'
    with deferred.open('w') as stream:
        for row in read_jsonl(data / 'new_file.jsonl'):
            row['id'] += 40
            row['file'] += 1
            row['text'] = row['text'].replace(marker, uncommitted)
            stream.write(json.dumps(row) + '\n')
    engine = Engine(binary, idx)
    engine.__enter__()
    try:
        stage = engine.call('add', path=str(deferred), gated=True)['stage']
        result['crash_stage'] = stage
        if engine_name == 'xapian':
            lock_probe = subprocess.run([binary, 'try-writer', idx], timeout=15)
            result['crash_writer_lock'] = lock_probe.returncode == 73
        result['crash_reader_stable'] = (len(engine.call('query', text=marker)['ids']) == 4
                                         and not engine.call('query', text=uncommitted)['ids'])
    finally:
        if engine.stop(force=True) != -signal.SIGKILL:
            raise RuntimeError('expected SIGKILL for running writer')
    with Engine(binary, idx) as reopened:
        result['crash_usable'] = bool(reopened.query(qs[0], 'all')['ids'])
        result['crash_committed_present'] = (len(reopened.call('query', text=marker)['ids']) == 4
                                             and reopened.call('count')['count'] == expected + 40)
        result['crash_uncommitted_absent'] = not reopened.call('query', text=uncommitted)['ids']
    if not all(result[key] for key in ('crash_usable', 'crash_committed_present',
                                      'crash_uncommitted_absent', 'crash_reader_stable')):
        raise RuntimeError('crash recovery validation failed')


def shards(engine_name, binary, scratch, result):
    paths = [scratch / name for name in ('shard-one', 'shard-two', 'monolith')]
    groups = []
    offset = 0
    for shard, count in enumerate((80, 40)):
        rows = []
        for i in range(count):
            token = 'alpha' if i < (72 if shard == 0 else 4) else 'beta'
            text = ' '.join([token, *(['filler'] * (1 + 4 * shard + i % 3))])
            rows.append(dict(id=offset + i, file=offset + i, base=i % 2, text=text))
        groups.append(rows)
        offset += count
    for path, rows in zip(paths, [*groups, groups[0] + groups[1]], strict=True):
        corpus = path.with_suffix('.jsonl')
        corpus.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='ascii')
        measure_process([binary, 'build', path, corpus])

    def scores(engine, bases, global_scoring=False):
        response = engine.call('query', text='alpha beta', bases=bases, scores=True, **{'global': global_scoring})
        return dict(zip(response['ids'], response['scores'], strict=True))

    def compare():
        with Engine(binary, paths[2]) as single, Engine(binary, *paths[:2]) as joined:
            use_global = engine_name == 'bleve'
            a, b = scores(single, []), scores(joined, [], use_global)
            filtered_a, filtered_b = scores(single, [0]), scores(joined, [0], use_global)
            if len(a) != 120 or set(a) != set(b) or len(filtered_a) != 60 or set(filtered_a) != set(filtered_b):
                raise RuntimeError('shard probe unexpectedly lost or added passages')
            score_check = {'single_equals_shards': all(math.isclose(a[i], b[i], abs_tol=1e-7) for i in a),
                           'max_abs_delta': max(abs(a[i] - b[i]) for i in a)}
            if use_global:
                local = scores(joined, [])
                score_check['default_alias_max_abs_delta'] = max(abs(a[i] - local[i]) for i in a)
            filter_check = {'single_unchanged': all(math.isclose(a[i], s, abs_tol=1e-7) for i, s in filtered_a.items()),
                            'shards_unchanged': all(math.isclose(b[i], s, abs_tol=1e-7) for i, s in filtered_b.items())}
            return score_check, filter_check

    score_check, filter_check = compare()
    result['shard_scores'], result['filter_scores'] = score_check, filter_check
    if score_check['single_equals_shards'] != (engine_name == 'xapian') or not all(filter_check.values()):
        score_check['repeat'], filter_check['repeat'] = compare()


def run(args, result, save):
    scratch = args.scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    binary, data, idx = args.binary.resolve(), args.data.resolve(), scratch / 'idx'
    qs = read_jsonl(data / 'queries.jsonl')
    corpus = data / 'corpus.jsonl'
    meta = json.loads((data / 'meta.json').read_text())
    expected = meta['passages']
    marker = f"marker{meta['files']:06d}"
    result.update(corpus=meta, nproc=len(os.sched_getaffinity(0)), kernel=platform.release())
    with open('/proc/meminfo', encoding='ascii') as meminfo:
        result['runner_mem_kib'] = int(next(line for line in meminfo if line.startswith('MemTotal:')).split()[1])
    result['settings'] = {'batch_size': 2000, 'tokenization': 'whitespace with intact hyphens',
                          'passage_text_stored': False, 'top_k': 150,
                          'k1': 1.2, 'b': 0.75, 'run_selection': 'median by p50 over 3 repeats',
                          'lexical_backend': 'Scorch/zap v17' if args.engine == 'bleve' else 'Glass'}
    failed = []

    def phase(name, action):
        print(f'{name}: start', flush=True)
        try:
            action()
            result['reasons'].pop(name, None)
        except (OSError, RuntimeError, TimeoutError, subprocess.SubprocessError, queue.Empty, ValueError) as exc:
            reason = f'{type(exc).__name__}: {exc}'
            print(f'{name}: {reason}', file=sys.stderr, flush=True)
            result['reasons'][name] = reason
            failed.append(name)
        finally:
            save()

    def build():
        result['build_s'], result['build_peak_mb'] = measure_process([binary, 'build', idx, corpus])
        result['disk_bytes'] = tree_bytes(idx)
        if args.engine == 'xapian':
            result['reasons']['segments'] = 'Glass uses B-tree tables within one database'

    phase('build', build)
    if failed:
        result['failed_phases'] = failed
        return False

    def open_and_search():
        start = time.perf_counter()
        with Engine(binary, idx) as engine:
            engine.query(qs[0], 'all')
            result.update(open_s=time.perf_counter() - start, idle_mb=memory(engine.process.pid, 'VmRSS'))
            count = engine.call('count')
            result['document_count'] = count['count']
            if args.engine == 'bleve':
                result['segments'] = count['segments']
            if result['document_count'] != expected:
                raise RuntimeError(f'expected {expected} passages, found {result["document_count"]}')
            result['reasons'].pop('open', None)
            save()
            ranking(engine, qs, result, data, scratch)

    phase('search', open_and_search)
    if 'open' in result['reasons']:
        result['reasons']['open'] = result['reasons']['search']
        result['failed_phases'] = failed
        return False
    phase('cold', lambda: result.update(cold=cold(binary, idx, qs)))
    phase('small_memory', lambda: result.update(small_memory=limit_memory(binary, idx, qs, result)))
    for n in (1, 100):
        label = f'delete_{n}'
        phase(label, lambda: deletions(args.engine, binary, idx, corpus, scratch, n, result, expected, label))
    if expected >= 50000:
        def delete_part():
            from itertools import islice

            part, part_corpus = scratch / 'part', scratch / 'part.jsonl'
            with corpus.open() as inp, part_corpus.open('w') as out:
                out.writelines(islice(inp, 50000))
            measure_process([binary, 'build', part, part_corpus])
            deletions(args.engine, binary, part, part_corpus, scratch, 1, result, 50000, 'delete_50k_1')

        phase('delete_50k_1', delete_part)
    else:
        result['reasons']['delete_50k_1'] = 'the smoke corpus has fewer than 50,000 passages'
    result['reasons'].pop('deletion', None)
    phase('fresh', lambda: fresh(binary, idx, data, qs, result, marker, expected))
    phase('crash', lambda: crash(args.engine, binary, idx, data, scratch, qs, result, marker, expected))
    if args.engine == 'bleve':
        result['reasons']['crash_writer_lock'] = 'separate-process contention probe is implemented for Glass'
    phase('shards', lambda: shards(args.engine, binary, scratch, result))
    if args.engine == 'xapian':
        result['reasons']['vectors'] = 'the pinned source exposes no dense-vector KNN API'
    result['failed_phases'] = failed
    return not failed if args.stage == 'full' else 'search' not in failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('engine', choices=('bleve', 'xapian'))
    parser.add_argument('stage', choices=('init', 'smoke', 'full'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--scratch', type=Path)
    args = parser.parse_args()
    if args.stage == 'init':
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result = placeholder('not run yet')
        result.update(engine=args.engine, revision=args.revision, smoke=placeholder('not run yet'),
                      run_id=os.environ.get('GITHUB_RUN_ID'), run_attempt=os.environ.get('GITHUB_RUN_ATTEMPT'))
        write_json(args.output, result)
        return
    result = json.loads(args.output.read_text())
    measured = result['smoke'] if args.stage == 'smoke' else result
    ok = run(args, measured, lambda: write_json(args.output, result))
    write_json(args.output, result)
    if not ok:
        sys.exit(1)


if __name__ == '__main__':
    main()
