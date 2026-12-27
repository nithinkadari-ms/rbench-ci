"""usage: beir.py NAME OUT. One public judged set, text cut to stems, one JSON line per passage."""
import io, json, os, re, sys, urllib.request, zipfile
import snowballstemmer
name, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
st = snowballstemmer.stemmer("english"); cache = {}
def cut(t):
    ws = re.findall(r"[^\W_]+", t.lower())
    for w in ws:
        if w not in cache: cache[w] = st.stemWord(w)
    return " ".join(cache[w] for w in ws)
z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip").read()))
rows = lambda f: (json.loads(l) for l in io.TextIOWrapper(z.open(f"{name}/{f}"), encoding="utf-8"))
with open(f"{out}/corpus.jsonl", "w", encoding="utf-8") as c:
    for x in rows("corpus.jsonl"): c.write(json.dumps({"id": x["_id"], "text": cut((x.get("title") or "") + " " + x["text"])}) + "\n")
rel = {}
for i, l in enumerate(io.TextIOWrapper(z.open(f"{name}/qrels/test.tsv"), encoding="utf-8")):
    if i: q, d, s = l.rstrip("\n").split("\t"); rel.setdefault(q, {})[d] = int(s)
json.dump(rel, open(f"{out}/qrels.json", "w"))
with open(f"{out}/queries.jsonl", "w", encoding="utf-8") as c:
    for x in rows("queries.jsonl"):
        if x["_id"] in rel: c.write(json.dumps({"id": x["_id"], "text": cut(x["text"])}) + "\n")
