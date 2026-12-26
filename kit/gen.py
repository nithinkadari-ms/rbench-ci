"""Deterministic corpus for the index comparison: files of passages in bases, with topic words, rare
codes and one marker word per file. usage: gen.py OUT [--files 10000] [--passages 40] [--seed 7]
Writes corpus.jsonl {id, file, base, text}, new_file.jsonl (one more file, for freshness),
queries.jsonl {id, text, kind, bases} and meta.json. Text is lower-case words split by one space;
codes look like po-123456 (index them as one term or as two, and say which)."""
import argparse, json, os
import numpy as np

p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--files", type=int, default=10000)
p.add_argument("--passages", type=int, default=40); p.add_argument("--seed", type=int, default=7)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
r = np.random.default_rng(a.seed)
V, BASES, LEN = 120000, 20, 110
CONS, VOW = "bcdfghklmnprstvz", "aeiou"
def word(i):
    s = ""; i += 1
    while i or len(s) < 4:
        i, c = divmod(i, 16); s += CONS[c]; i, v = divmod(i, 5); s += VOW[v]
    return s
words = np.array([word(i) for i in range(V)])
assert len(set(words)) == V
weights = 1 / np.arange(1, V + 1) ** 1.05
cum = np.cumsum(weights / weights.sum()); cum[-1] = 1.0
draw = lambda n: np.searchsorted(cum, r.random(n))
def passages(f):
    topic = r.integers(200, V, 40)  # words this file is about
    out = []
    for k in range(a.passages):
        n = int(r.integers(LEN // 2, LEN * 3 // 2)); ids = draw(n)
        own = r.random(n) < 0.15
        ids[own] = topic[(r.integers(0, 12, own.sum()) + 3 * k) % 40]
        t = list(words[ids])
        if k % 10 == 0: t.insert(int(r.integers(0, n)), f"marker{f:06d}")
        if r.random() < 0.2: t.insert(int(r.integers(0, n)), f"po-{int(r.integers(0, 10**6)):06d}")
        out.append(" ".join(t))
    return topic, out
topics = []; codes = []
with open(f"{a.out}/corpus.jsonl", "w", encoding="ascii", newline="\n") as c:
    for f in range(a.files):
        topic, ps = passages(f); topics.append(topic)
        for k, t in enumerate(ps):
            c.write(json.dumps({"id": f * a.passages + k, "file": f, "base": f % BASES, "text": t}) + "\n")
            codes += [w for w in t.split() if w.startswith("po-")][:1]
with open(f"{a.out}/new_file.jsonl", "w", encoding="ascii", newline="\n") as c:
    for k, t in enumerate(passages(a.files)[1]):
        c.write(json.dumps({"id": a.files * a.passages + k, "file": a.files, "base": a.files % BASES, "text": t}) + "\n")
with open(f"{a.out}/queries.jsonl", "w", encoding="ascii", newline="\n") as c:
    for q in range(500):
        f = int(r.integers(0, a.files)); own = list(words[r.choice(topics[f], 6, replace=False)]); common = list(words[draw(4)])
        kind = ("topic", "mixed", "long", "code", "common")[q % 5]
        text = {"topic": own[:3], "mixed": own[:2] + common[:2], "long": own + common, "code": [codes[int(r.integers(0, len(codes)))]],
                "common": common[:3]}[kind]
        bases = [f % BASES] if q % 2 else sorted({f % BASES, *map(int, r.integers(0, BASES, 2))})
        c.write(json.dumps({"id": q, "text": " ".join(dict.fromkeys(text)), "kind": kind, "bases": bases}) + "\n")
json.dump({"files": a.files, "passages": a.files * a.passages, "bases": BASES, "seed": a.seed}, open(f"{a.out}/meta.json", "w"))
