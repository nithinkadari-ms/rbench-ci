"""Measure Bleve/Faiss IVF and the exact NumPy L2 reference on the same vectors."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from run_comparison import measure_process, percentiles, tree_bytes, write_json


DIMS = 1024
CENTRES = 1000
QUERIES = 100
K = 150


def generate(scratch, count):
    rng = np.random.default_rng(7)
    centres = rng.standard_normal((CENTRES, DIMS), dtype=np.float32)
    with (scratch / 'vectors.f32').open('wb') as stream:
        for start in range(0, count, 1000):
            n = min(1000, count - start)
            noise = rng.standard_normal((n, DIMS), dtype=np.float32) * np.float32(0.12)
            (centres[rng.integers(CENTRES, size=n)] + noise).astype('<f4', copy=False).tofile(stream)
    q_rng = np.random.default_rng(8)
    queries = centres[q_rng.integers(CENTRES, size=QUERIES + 10)]
    queries += q_rng.standard_normal(queries.shape, dtype=np.float32) * np.float32(0.12)
    queries.astype('<f4', copy=False).tofile(scratch / 'queries.f32')


def exact(scratch):
    corpus = np.memmap(scratch / 'vectors.f32', dtype='<f4', mode='r').reshape(-1, DIMS)
    queries = np.fromfile(scratch / 'queries.f32', dtype='<f4').reshape(-1, DIMS)
    norms = np.einsum('ij,ij->i', corpus, corpus)
    answers = []
    for q in queries:
        start = time.perf_counter()
        l2 = norms - 2 * (corpus @ q)
        # q·q is constant for this query and has no effect on ordering.
        best = np.argpartition(l2, K - 1)[:K]
        best = best[np.lexsort((best, l2[best]))]
        answers.append({'ids': best.tolist(), 'ms': (time.perf_counter() - start) * 1000})
    write_json(scratch / 'exact.json', answers)


def main():
    if sys.argv[1] == 'exact':
        exact(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('smoke', 'full'))
    parser.add_argument('binary', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('scratch', type=Path)
    args = parser.parse_args()
    binary, scratch = args.binary.resolve(), args.scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    result = json.loads(args.output.read_text())
    out = result['smoke'] if args.stage == 'smoke' else result
    count = 20000 if args.stage == 'smoke' else 100000
    vecidx = scratch / 'idx'
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    try:
        generate(scratch, count)
        _, peak = measure_process([sys.executable, __file__, 'exact', scratch], env=env)
        reference = json.loads((scratch / 'exact.json').read_text())[10:]
        exact_ms = percentiles([a['ms'] for a in reference])
        out.update(vector_exact_p50_ms=exact_ms['p50'], vector_exact_p95_ms=exact_ms['p95'],
                   vector_exact_peak_mb=peak, vector_exact_disk_bytes=(scratch / 'vectors.f32').stat().st_size)
        out['vector_build_s'], out['vector_build_peak_mb'] = measure_process(
            [binary, 'build', vecidx, scratch / 'vectors.f32'], env=env)
        out['vector_disk_bytes'] = tree_bytes(vecidx)
        out['vector_probes'] = {}
        for nprobe in (0, 5, 20):
            path = scratch / f'approx-{nprobe}.json'
            _, peak = measure_process([binary, 'query', vecidx, scratch / 'queries.f32', path, nprobe], env=env)
            run = json.loads(path.read_text())
            answers = run['answers'][10:]
            if run['count'] != count or any(len(a['ids']) != K or len(set(a['ids'])) != K for a in answers):
                raise RuntimeError('native vector result had the wrong corpus size or fewer than 150 unique IDs')
            ms = percentiles([a['ms'] for a in answers])
            recall = sum(len(set(a['ids']) & set(e['ids'])) / K
                         for a, e in zip(answers, reference, strict=True)) / len(reference)
            key = 'default' if nprobe == 0 else f'ivf_nprobe_pct_{nprobe}'
            out['vector_probes'][key] = {**ms, 'recall_at_150': recall, 'peak_mb': peak}
            if nprobe == 0:
                out.update(vector_approx_p50_ms=ms['p50'], vector_approx_p95_ms=ms['p95'],
                           vector_recall_at_150=recall, vector_approx_peak_mb=peak,
                           vector_layout={'vectors': count, 'dimensions': DIMS, 'centres': CENTRES,
                                          'ivf_centroids_returned': run['ivf_centroids_returned'],
                                          'zap_files': len(list(vecidx.rglob('*.zap'))),
                                          'exact_backend': 'NumPy exhaustive L2', 'ann_backend': 'Bleve/Faiss recall'})
            write_json(args.output, result)
        out['reasons'].pop('vectors', None)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        out['reasons']['vectors'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        write_json(args.output, result)


if __name__ == '__main__':
    main()
