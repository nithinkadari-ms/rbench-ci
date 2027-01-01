"""usage: lang.py DIR LANG RERANKED. Keyword lists in five ways, with an open embedding model and reranker; and how often the engine would
say "no file contains ..." when the answer is there and when it is not."""
import hashlib, json, random, sys
import numpy as np, torch
from sentence_transformers import CrossEncoder, SentenceTransformer
d, lang, some = sys.argv[1], sys.argv[2], int(sys.argv[3]); torch.set_num_threads(4)
docs = [json.loads(l) for l in open(f"{d}/corpus.jsonl", encoding="utf-8")]; qs = [json.loads(l) for l in open(f"{d}/queries.jsonl", encoding="utf-8")]
place = {x["id"]: i for i, x in enumerate(docs)}; rel = json.load(open(f"{d}/qrels.json")); gold = [{place[k] for k, v in rel[q["id"]].items() if v > 0 and k in place} for q in qs]
runs = json.load(open(f"{d}/runs.json")); ways = list(runs); n = sum(map(len, gold)); half = np.array([int(hashlib.md5(q["id"].encode()).hexdigest(), 16) % 2 for q in qs])
def rr(lists, k=60):
    s = {}
    for l in lists:
        for r, i in enumerate(l): s[i] = s.get(i, 0) + 1 / (k + r + 1)
    return sorted(s, key=lambda i: (-s[i], i))
m = SentenceTransformer("intfloat/multilingual-e5-small"); m.max_seq_length = 192
enc = lambda t, p: m.encode([p + x for x in t], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
text = [((x["title"] + ". ") if x["title"] else "") + x["text"] for x in docs]; order = np.argsort([len(t) for t in text]); v = np.empty((len(docs), 384), np.float32); v[order] = enc([text[i] for i in order], "passage: ")
top = np.argsort(-(enc([q["text"] for q in qs], "query: ") @ v.T), axis=1, kind="stable")[:, :100].tolist()
print(f"{lang}: {len(docs)} passages, {len(qs)} questions, {n} judged")
def line(title, lists, cut, on=None):
    on = range(len(qs)) if on is None else on; base = [gold[i] & set(lists["today"][i][:cut]) for i in on]
    for w in ways:
        now = [gold[i] & set(lists[w][i][:cut]) for i in on]; won, lost = [0, 0], [0, 0]
        for i, a, b in zip(on, base, now): won[half[i]] += len(b - a); lost[half[i]] += len(a - b)
        print(f"{title} | {w} | {100 * np.mean([len(x) / len(gold[i]) for i, x in zip(on, now)]):.1f}% | won {won[0]} / {won[1]} lost {lost[0]} / {lost[1]}")
line("keywords alone, best 100", runs, 100)
pool = {w: [rr([runs[w][i], top[i]])[:150] for i in range(len(qs))] for w in ways}; line("candidates, 150", pool, 150)
on = sorted(random.Random(3).sample(range(len(qs)), min(some, len(qs)))); ce = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", max_length=256)
pairs = [(i, x) for i in on for x in {x for w in ways for x in pool[w][i] + runs[w][i]}]; pairs.sort(key=lambda p: len(text[p[1]]))
sc = {p: float(s) for p, s in zip(pairs, ce.predict([(qs[i]["text"], text[x]) for i, x in pairs], batch_size=64, show_progress_bar=False))}
best = lambda src: {w: {i: sorted(src[w][i], key=lambda x: (-sc[i, x], x)) for i in on} for w in ways}
line("best 10 after the reranker", best(pool), 10, on); line("the same without vectors", best(runs), 10, on)
# The "no file contains" line.
t = json.load(open(f"{d}/terms.json", encoding="utf-8")); marks = {}
for i in range(len(qs)):
    other = [(i * 7919 + k * 104729 + 17) % len(docs) for k in range(60)]; other = [x for x in other if x not in gold[i]]
    for there, chat in ((1, other + sorted(gold[i])), (0, other)):
        have = [set().union(*(t["docs"][x][k] for x in chat)) for k in range(2)]
        gone = lambda words, h: [sum(y not in h for y in y_) / max(1, len(y_)) for _, y_ in words]
        a, f, w = gone(t["asked"][i]["today"], have[0]), gone(t["asked"][i]["folded"], have[1]), gone([x for x in t["asked"][i]["words"] if len(x[0]) > 1], have[0])
        r = {"today: any part absent": any(x > 0 for x in a), "folded: any part absent": any(x > 0 for x in f), "charabia words: any absent": any(x > 0 for x in w), "charabia words: over half absent": sum(x > 0 for x in w) * 2 > len(w)}
        for s in (0.3, 0.5, 0.7): r[f"today's pairs: over {s} absent"] = any(x > s for x in a); r[f"folded pairs: over {s} absent"] = any(x > s for x in f)
        for k, x in r.items(): marks.setdefault(k, [[0, 0], [0, 0]])[there][half[i]] += x
c = [int((half == h).sum()) for h in (0, 1)]
print("says \"no file contains\": % when the answer IS there (halves) | % when it is NOT there")
for k, x in marks.items(): print(f"mark | {k} | {100 * x[1][0] / c[0]:.0f} / {100 * x[1][1] / c[1]:.0f} | {100 * x[0][0] / c[0]:.0f} / {100 * x[0][1] / c[1]:.0f}")
