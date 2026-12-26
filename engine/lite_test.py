"""Index comparison: milvus lite (file database in the Python process). usage: lite_test.py DATA OUT"""
import json, os, resource, sys, time
here = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], "none"] + sys.argv[1:]; sys.path.insert(0, here)
import milvus_test as T
from meas import *
from importlib.metadata import version
data, out = sys.argv[2:4]; T.step = "lite"; T.res = {}; save = T.save; db = f"{out}/lite.db"; T.data, T.out = data, out
import milvus_lite; procs = lambda: {**status(), "children": [status(p) for p in os.popen(f"pgrep -P {os.getpid()}").read().split() if os.path.exists(f"/proc/{p}")]}
c = T.MilvusClient(db); save(version=version("milvus-lite"), pymilvus=version("pymilvus"), files=T.FILES)
T.ANALYZER = {"tokenizer": "standard"}  # the only one that keeps plain words; codes become two words
T.make(c, "p"); t = time.time(); n = T.insert(c, "p", lines(f"{data}/corpus.jsonl"), 1000); c.flush("p"); save(build_s=round(time.time() - t, 1), inserted=n, mem=procs())
t = time.time(); c.load_collection("p"); ms, ids = T.search(c, "p", T.qs[0], False); save(first_search_s=round(time.time() - t, 2), docs=T.count(c), marker=T.mark(c, "marker000123"), mem_loaded=procs(), disk=disk(out))
cap = min(500, int(120 / max(0.001, T.search(c, "p", T.qs[2], False)[0] / 1000 * 4))); cap = max(cap, 50); qs = T.qs[:cap]; answers = {}
for name, based in (("all", False), ("based", True)): r, a = steps(lambda q, b: T.search(c, "p", q, b), qs, name, based, (1,), 1); save(**r); answers[name] = a
ref = json.load(open(f"{data}/reference.json")); ref = {k: {q: v[q] for q in answers[k]} for k, v in ref.items()}; os.makedirs(f"{out}/cut", exist_ok=True); json.dump(ref, open(f"{out}/cut/reference.json", "w"))
save(queries_used=cap, quality=score(T.kit, f"{out}/cut", answers, f"{out}/answers_lite.json"))
w = ["marker000123", T.text_of(123)]; b = raw(out, w); t = time.time(); c.delete("p", filter="file == 123"); m = T.mark(c, w[0]); save(delete_hidden_s=round(time.time() - t, 3), after={"docs": T.count(c), "m123": m}, raw_before=b, raw_after=raw(out, w), mem_end=procs())
