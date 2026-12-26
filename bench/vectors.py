"""usage: vectors.py OUT [N]. Clustered unit vectors: 1,000 centres, 1,024 dimensions, seed 7; 100 queries; exact top 150 by dot product."""
import sys, numpy as np
out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100000
r = np.random.default_rng(7); D = 1024
unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
c = unit(r.standard_normal((1000, D), dtype=np.float32))
draw = lambda k: unit(c[r.integers(0, 1000, k)] + unit(r.standard_normal((k, D), dtype=np.float32)) * r.uniform(0.6, 1.4, (k, 1)).astype(np.float32)).astype("<f4")
v, q = draw(n), draw(100); v.tofile(f"{out}/vec.f32"); q.tofile(f"{out}/q.f32")
np.argsort(-(q @ v.T), axis=1, kind="stable")[:, :150].astype("<u4").tofile(f"{out}/truth.u32")
