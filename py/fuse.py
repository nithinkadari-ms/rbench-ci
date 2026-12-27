"""usage: fuse.py DIR LANG [rerank queries]. Keyword lists + an open embedding model, fused as reciprocal ranks (the two
keyword lists count as one voice), best 150 to an open reranker. Prints what the judged passages gain or lose."""
import json, sys
import numpy as np, torch
from sentence_transformers import CrossEncoder, SentenceTransformer
d, lang, some = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(4)
docs = [json.loads(l) for l in open(f"{d}/corpus.jsonl", encoding="utf-8")]; qs = [json.loads(l) for l in open(f"{d}/queries.jsonl", encoding="utf-8")]
rel = {q: {k for k, v in x.items() if v > 0} for q, x in json.load(open(f"{d}/qrels.json")).items()}; runs = json.load(open(f"{d}/runs.json", encoding="utf-8"))
text = {x["id"]: ((x["title"] + ". ") if x["title"] else "") + x["text"] for x in docs}; ids = [x["id"] for x in docs]
def rr(lists, k=60):
    s = {}
    for l in lists:
        for r, i in enumerate(l): s[i] = s.get(i, 0) + 1 / (k + r + 1)
    return sorted(s, key=lambda i: (-s[i], i))
def score(lists):
    out = {"recall@10": [], "recall@100": [], "ndcg@10": []}
    for q in qs:
        l, g = lists[q["id"]], rel[q["id"]]
        for k in (10, 100): out[f"recall@{k}"].append(len(g & set(l[:k])) / len(g))
        out["ndcg@10"].append(sum(1 / np.log2(i + 2) for i, x in enumerate(l[:10]) if x in g) / sum(1 / np.log2(i + 2) for i in range(min(10, len(g)))))
    return {k: round(float(np.mean(v)), 4) for k, v in out.items()}
names = list(runs)
for n in names: print(json.dumps({"test": "keyword only", "lang": lang, "way": n, "passages": len(docs), "questions": len(qs), **score({q: x["main"] for q, x in runs[n].items()})}))
m = SentenceTransformer("intfloat/multilingual-e5-small"); m.max_seq_length = 192
enc = lambda t, p: m.encode([p + x for x in t], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
order = np.argsort([len(text[i]) for i in ids]); v = np.empty((len(ids), 384), np.float32); v[order] = enc([text[ids[i]] for i in order], "passage: ")
s = enc([q["text"] for q in qs], "query: ") @ v.T
top = np.argsort(-s, axis=1, kind="stable")[:, :100]; dense = {q["id"]: [ids[j] for j in top[i]] for i, q in enumerate(qs)}
print(json.dumps({"test": "vectors only", "lang": lang, **score(dense)}))
pools = {n: {q["id"]: rr([rr([runs[n][q["id"]]["main"], runs[n][q["id"]]["body"]]), dense[q["id"]]])[:150] for q in qs} for n in names}
cov = {n: np.array([len(rel[q["id"]] & set(pools[n][q["id"]])) / len(rel[q["id"]]) for q in qs]) for n in names}
for n in names: print(json.dumps({"test": "pool of 150", "lang": lang, "way": n, "share of judged passages in it": round(float(cov[n].mean()), 4), "questions better, worse than english": [int((cov[n] > cov["english"]).sum()), int((cov[n] < cov["english"]).sum())], "fused": score(pools[n])}))
ways = ("english", "own_normal", "uax_normal", "both", "by_file")
word = {n: {q["id"]: rr([runs[n][q["id"]]["main"], runs[n][q["id"]]["body"]])[:150] for q in qs} for n in names}
qs = qs[:some]; ce = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", max_length=256)
pairs = [(q["id"], q["text"], i) for q in qs for i in sorted({x for n in ways for x in pools[n][q["id"]] + word[n][q["id"]]})]
pairs.sort(key=lambda p: len(text[p[2]])); got = ce.predict([(a, text[i]) for _, a, i in pairs], batch_size=64, show_progress_bar=False)
sc = {}
for (q, _, i), x in zip(pairs, got): sc.setdefault(q, {})[i] = float(x)
for title, source in (("after rerank", pools), ("after rerank, no vector list", word)):
    base = None
    for n in ways:
        l = {q["id"]: sorted(source[n][q["id"]], key=lambda i: (-sc[q["id"]][i], i)) for q in qs}
        hit = np.array([len(rel[q["id"]] & set(l[q["id"]][:8])) for q in qs]); base = hit if base is None else base; none = sum(int(h == 0) for h in hit)
        print(json.dumps({"test": title, "lang": lang, "way": n, "questions": len(qs), **score(l), "no judged passage in the best 8": none, "judged passages in the best 8, better/worse questions": [int((hit > base).sum()), int((hit < base).sum())]}))
