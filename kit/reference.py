"""Exact BM25 (k1 1.2, b 0.75, idf ln(1+(N-n+.5)/(n+.5)), OR of the words) over the whole corpus, as the
answer to compare with. usage: reference.py DATA -> DATA/reference.json {all: {qid: [[id, score]..150]}, based: ...}
"based" keeps only the query's bases; the statistics stay those of the whole corpus. Ties: lower id first."""
import json, sys
import numpy as np
d = sys.argv[1]
qs = [json.loads(l) for l in open(f"{d}/queries.jsonl")]
need = {w for q in qs for w in q["text"].split()}
post = {w: [] for w in need}; lens = []; base = []
for l in open(f"{d}/corpus.jsonl"):
    x = json.loads(l); ws = x["text"].split(); lens.append(len(ws)); base.append(x["base"]); tf = {}
    for w in ws:
        if w in need: tf[w] = tf.get(w, 0) + 1
    for w, n in tf.items(): post[w].append((x["id"], n))
N = len(lens); lens = np.array(lens, float); base = np.array(base); norm = 1.2 * (0.25 + 0.75 * lens / lens.mean())
arr = {w: (np.array([i for i, _ in v], int), np.array([n for _, n in v], float)) for w, v in post.items()}
out = {"all": {}, "based": {}}
for q in qs:
    s = np.zeros(N)
    for w in q["text"].split():
        i, tf = arr[w]
        if len(i): s[i] += np.log(1 + (N - len(i) + .5) / (len(i) + .5)) * tf * 2.2 / (tf + norm[i])
    for name, keep in (("all", slice(None)), ("based", np.isin(base, q["bases"]))):
        t = np.zeros(N); t[keep] = s[keep]; k = np.flatnonzero(t > 0); k = k[np.lexsort((k, -t[k]))][:150]
        out[name][q["id"]] = [[int(j), round(float(t[j]), 5)] for j in k]
json.dump(out, open(f"{d}/reference.json", "w"))
