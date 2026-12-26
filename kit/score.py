"""usage: score.py DATA RESULTS.json. RESULTS: {"all": {qid: [ids..]}, "based": {...}}, best first.
Prints the share of the reference's top 10 and top 150 found; a passage whose reference score ties with
the last one kept also counts, so tie order costs nothing."""
import json, sys
ref = json.load(open(f"{sys.argv[1]}/reference.json")); res = json.load(open(sys.argv[2])); out = {}
for name in ("all", "based"):
    if name not in res: continue
    for k in (10, 150):
        tot = 0
        for q, want in ref[name].items():
            top = want[:k]
            if not top: tot += 1; continue
            low = top[-1][1] - 1e-4; ok = {i for i, s in want if s >= low}
            tot += min(1, len(ok & set(res[name].get(q, [])[:k])) / len(top))
        out[f"{name}@{k}"] = round(tot / len(ref[name]), 4)
print(json.dumps(out))
