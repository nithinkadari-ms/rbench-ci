"""usage: judge.py DIR SET POOLS RERANKED-AT-MOST. What each way finds: judged passages among the candidates, and in the best 10 after an
open reranker. Every question is compared with today's list; halves by question."""
import hashlib, json, random, sys, time
import numpy as np
d, name, path, most = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
qs = [json.loads(l) for l in open(f"{d}/q-{name}.jsonl", encoding="utf-8")]; pools = json.load(open(path)); assert len(qs) == len(pools)
half = np.array([int(hashlib.md5(q["id"].encode()).hexdigest(), 16) % 2 for q in qs]); gold = [set(q["judged"]) for q in qs]
ways = sorted({w for p in pools for w in p} - {"today"}); print(name, len(qs), "questions, judged", sum(map(len, gold)))
base = [len(g & set(p["today"])) for g, p in zip(gold, pools)]
print("today: judged among the candidates", sum(base), f"{np.mean([b / len(g) for b, g in zip(base, gold)]):.4f}", "pool size", round(np.mean([len(p['today']) for p in pools]), 1))
print("way | questions changed | judged among candidates: won, lost (first half / second half)")
for w in ways:
    c = [i for i, p in enumerate(pools) if w in p]; won, lost = [0, 0], [0, 0]
    for i in c:
        a, b = gold[i] & set(pools[i]["today"]), gold[i] & set(pools[i][w]); won[half[i]] += len(b - a); lost[half[i]] += len(a - b)
    print(f"{w} | {len(c)} | won {won[0]} / {won[1]} lost {lost[0]} / {lost[1]}")
# Planted fault: a judged passage taken out of a list must be counted as lost.
i = next(i for i, b in enumerate(base) if b); x = next(iter(gold[i] & set(pools[i]["today"]))); assert len((gold[i] & set(pools[i]["today"])) - (set(pools[i]["today"]) - {x})) == 1
if most == 0: sys.exit()
import torch
from sentence_transformers import CrossEncoder
torch.set_num_threads(4); docs = [json.loads(l) for l in open(f"{d}/corpus.jsonl", encoding="utf-8")]
ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L12-v2", max_length=320, backend="onnx", model_kwargs={"file_name": "onnx/model_quint8_avx2.onnx"})
seldom = [w for w in ways if sum(w in p for p in pools) < 0.5 * len(pools)]; often = [w for w in ways if w not in seldom and ("sum" in w or "own voice" in w or "+" in w or "rule, in" in w or w[0] == "0")]
pick = [i for i, p in enumerate(pools) if any(w in p for w in seldom)]; random.Random(1).shuffle(pick); pick = pick[:most]; some = set(random.Random(2).sample(range(len(pools)), min(len(pools), most // 3)))
sc, t0 = {}, time.time(); pairs = []
for i in sorted(set(pick) | some):
    u = set(pools[i]["today"])
    for w in seldom + (often if i in some else []): u |= set(pools[i].get(w, []))
    pairs += [(i, x) for x in u]
text = lambda x: (docs[x]["title"] + "\n" if docs[x]["title"] else "") + docs[x]["text"]
pairs.sort(key=lambda p: len(docs[p[1]]["text"])); got = ce.predict([(qs[i]["text"], text(x)) for i, x in pairs], batch_size=64, show_progress_bar=False)
for (i, x), y in zip(pairs, got): sc.setdefault(i, {})[x] = float(y)
print("reranked", len(pairs), "pairs of", len(sc), "questions in", round(time.time() - t0), "s")
def best(i, w, k): return set(sorted(pools[i].get(w, pools[i]["today"]), key=lambda x: (-sc[i][x], x))[:k])
print("way | questions looked at, changed | best 10: won, lost (halves) | best 30: won, lost | today's judged in the best 10 of the changed")
for w in seldom + often:
    on = [i for i in (sorted(sc) if w in seldom else sorted(some)) if w in pools[i]]
    if not on: continue
    r = {k: [[0, 0], [0, 0]] for k in (10, 30)}; had = 0
    for i in on:
        for k in r:
            a, b = gold[i] & best(i, "today", k), gold[i] & best(i, w, k); r[k][0][half[i]] += len(b - a); r[k][1][half[i]] += len(a - b); had += len(a) if k == 10 else 0
    print(f"{w} | {len(on)} | won {r[10][0][0]} / {r[10][0][1]} lost {r[10][1][0]} / {r[10][1][1]} | won {sum(r[30][0])} lost {sum(r[30][1])} | {had}")
