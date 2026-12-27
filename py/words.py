"""usage: words.py DIR LANG. The keyword lists alone, and the two of them fused as one voice."""
import json, sys
import numpy as np
d, lang = sys.argv[1:3]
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
for n in names:
    fused = {q["id"]: rr([runs[n][q["id"]]["main"], runs[n][q["id"]]["body"]])[:100] for q in qs}
    first = {q: x[:100] for q, x in fused.items()}
    gone = sum(not (rel[q["id"]] & set(first[q["id"]])) for q in qs)
    print(json.dumps({"test": "keyword voice", "lang": lang, "way": n, **score(first), "questions with no judged passage in 100": gone}))
