"""usage: data.py NAME OUT [limit of questions]. A public judged set, the same questions with one word misspelled as people
misspell it, and with one compound written the other way the corpus also writes it. Then vectors and Meilisearch's own list."""
import collections, io, json, os, random, re, sys, time, urllib.request, zipfile
name, out, most = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(out, exist_ok=True)
STOP = set("the and for are was were with that this from what which who whom how why when where does did has have had not all any can could should would will into about there their them they you your our its his her list show tell give find".split())
get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (test)"}), timeout=300).read()
zname, sub = (name.split("-")[0], name.replace("-", "/")) if "-" in name else (name, name)
z = zipfile.ZipFile(io.BytesIO(get(f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{zname}.zip")))
rows = lambda f: (json.loads(l) for l in io.TextIOWrapper(z.open(f"{sub}/{f}"), encoding="utf-8"))
docs = [(x["_id"], " ".join((x.get("title") or "").split()), " ".join(x["text"].split())) for x in rows("corpus.jsonl")]
docs = [d for d in docs if d[1] or d[2]]; place = {d[0]: i for i, d in enumerate(docs)}
rel = collections.defaultdict(set)
for split in ("train", "dev", "test"):
    if f"{sub}/qrels/{split}.tsv" not in z.namelist(): continue
    for i, l in enumerate(io.TextIOWrapper(z.open(f"{sub}/qrels/{split}.tsv"), encoding="utf-8")):
        if i:
            q, d, s = l.rstrip("\n").split("\t")
            if int(s) > 0 and d in place and d != q: rel[q].add(place[d])
qs = [(x["_id"], " ".join(x["text"].split())) for x in rows("queries.jsonl") if rel.get(x["_id"])]
random.Random(5).shuffle(qs); qs = qs[:most]
with open(f"{out}/corpus.jsonl", "w", encoding="utf-8") as f:
    for _, a, t in docs: f.write(json.dumps({"title": a, "text": t}, ensure_ascii=False) + "\n")
# How often the corpus writes a word, and two words side by side.
word, pair = collections.Counter(), collections.Counter()
toks = lambda t: re.findall(r"[a-z]+", t.lower())
for _, a, t in docs:
    w = toks(a + " . " + t); word.update(set(w)); pair.update({x for x in zip(w, w[1:]) if len(x[0]) > 1 and len(x[1]) > 1})
# Misspellings people made: Wikipedia's list first, codespell's for words it lacks.
wrong, more = collections.defaultdict(list), collections.defaultdict(list)
page = get("https://en.wikipedia.org/w/index.php?title=Wikipedia:Lists_of_common_misspellings/For_machines&action=raw").decode()
for l in page.splitlines():
    if "->" in l:
        a, b = l.strip().split("->", 1)
        for c in b.split(","): wrong[c.strip().lower()].append(a.strip().lower())
for l in get("https://raw.githubusercontent.com/codespell-project/codespell/main/codespell_lib/data/dictionary.txt").decode().splitlines():
    if "->" in l:
        a, b = l.split("->", 1); b = b.split(",")
        if len(b) == 1: more[b[0].strip().lower()].append(a.strip().lower())
print(name, len(docs), "passages", len(qs), "questions; misspellings", sum(map(len, wrong.values())), sum(map(len, more.values())))
def near(a, b):
    p, c = None, list(range(len(b) + 1))
    for i, x in enumerate(a):
        n = [i + 1]
        for j, y in enumerate(b):
            v = min(n[j] + 1, c[j + 1] + 1, c[j] + (x != y))
            if p and i and j and x == b[j - 1] and a[i - 1] == y: v = min(v, p[j - 1] + 1)
            n.append(v)
        p, c = c, n
    return c[-1]
sets = {"plain": [], "typo": [], "compound": []}; far = collections.Counter(); ways = collections.Counter()
for q, t in qs:
    rel_q = sorted(rel[q]); sets["plain"].append((q, t, rel_q)); rnd = random.Random(q)
    spots = [m for m in re.finditer(r"[A-Za-z]{5,}", t) if m.group().lower() not in STOP]
    can = [m for m in spots if wrong.get(m.group().lower()) or more.get(m.group().lower())]
    if can:
        m = rnd.choice(can); w = m.group().lower(); bad = rnd.choice(wrong.get(w) or more[w])
        if re.fullmatch(r"[a-z]+", bad):
            sets["typo"].append((q, t[:m.start()] + bad + t[m.end():], rel_q)); far[min(3, near(w, bad)), "known to the corpus" if word[bad] else "in no passage"] += 1
    can = []
    for m in re.finditer(r"([A-Za-z]{3,}) ([A-Za-z]{3,})", t):
        a, b = m.group(1).lower(), m.group(2).lower()
        if a not in STOP and b not in STOP and word[a + b] >= 2: can.append((m, a + b, "joined"))
    for m in re.finditer(r"[A-Za-z]{6,}", t):
        w = m.group().lower(); c = [(pair[w[:i], w[i:]], i) for i in range(3, len(w) - 2)]; n, i = max(c, default=(0, 0))
        if n >= 2: can.append((m, w[:i] + " " + w[i:], "cut"))
    if can:
        m, new, how = rnd.choice(can); sets["compound"].append((q, t[:m.start()] + new + t[m.end():], rel_q)); ways[how] += 1
print("letters apart", dict(sorted((f"{a} {b}", n) for (a, b), n in far.items())), "compounds", dict(ways))
for k, l in sets.items():
    with open(f"{out}/q-{k}.jsonl", "w", encoding="utf-8") as f:
        for q, t, r in l: f.write(json.dumps({"id": q, "text": t, "judged": r}, ensure_ascii=False) + "\n")
    print(k, len(l))
# Vectors of an open model, exact search.
import numpy as np, torch
from sentence_transformers import SentenceTransformer
torch.set_num_threads(os.cpu_count()); t0 = time.time()
m = SentenceTransformer("BAAI/bge-base-en-v1.5" if len(docs) < 100000 else "BAAI/bge-small-en-v1.5"); m.max_seq_length = 256
enc = lambda t: m.encode(t, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
text = [(a + "\n" if a else "") + t for _, a, t in docs]; order = np.argsort([len(x) for x in text], kind="stable"); v = np.empty((len(docs), m.get_sentence_embedding_dimension()), np.float32)
for s in range(0, len(order), 6400):
    v[order[s:s + 6400]] = enc([text[i] for i in order[s:s + 6400]])
print("vectors", round(time.time() - t0), "s", flush=True)
for k, l in sets.items():
    d = []
    for s in range(0, len(l), 512):
        sims = enc(["Represent this sentence for searching relevant passages: " + x[1] for x in l[s:s + 512]]) @ v.T
        top = np.argpartition(-sims, 100, axis=1)[:, :100]
        for r, c in zip(sims, top): c = sorted(c.tolist(), key=lambda i: (-float(r[i]), i)); d.append([[i, float(r[i])] for i in c])
    json.dump(d, open(f"{out}/dense-{k}.json", "w"))
    print(k, "judged in the best 100 by vectors", round(float(np.mean([len({i for i, _ in a} & set(x[2])) / len(x[2]) for a, x in zip(d, l)])), 4), flush=True)
# The real Meilisearch with its own settings.
call = lambda p, b: json.loads(urllib.request.urlopen(urllib.request.Request("http://localhost:7700" + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900).read())
def wait(t):
    while True:
        s = json.loads(urllib.request.urlopen(f"http://localhost:7700/tasks/{t}").read())
        if s["status"] in ("succeeded", "failed"): assert s["status"] == "succeeded", s["error"]; return
        time.sleep(1)
t0 = time.time(); last = None
last = call("/indexes", {"uid": "c", "primaryKey": "id"})["taskUid"]; wait(last)
for s in range(0, len(docs), 20000): last = call("/indexes/c/documents", [{"id": i, "title": docs[i][1], "text": docs[i][2]} for i in range(s, min(len(docs), s + 20000))])["taskUid"]
wait(last); print("meilisearch loaded in", round(time.time() - t0), "s", flush=True)
for k, l in sets.items():
    d, ms, cut = [], [], 0
    for s in range(0, len(l), 20):
        for r in call("/multi-search", {"queries": [{"indexUid": "c", "q": x[1].replace('"', " "), "limit": 100, "attributesToRetrieve": ["id"], "matchingStrategy": "frequency"} for x in l[s:s + 20]]})["results"]: d.append([h["id"] for h in r["hits"]]); ms.append(r["processingTimeMs"])
    json.dump(d, open(f"{out}/meili-{k}.json", "w"))
    print(k, "judged in the best 100 by meilisearch", round(float(np.mean([len(set(a) & set(x[2])) / len(x[2]) for a, x in zip(d, l)])), 4), "median ms", float(np.median(ms)), "95%", float(np.percentile(ms, 95)), flush=True)
