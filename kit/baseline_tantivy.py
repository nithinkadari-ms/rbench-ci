"""Steps 1 to 8 for tantivy through its Python binding (one index, merged to one segment). usage: baseline_tantivy.py DATA OUT"""
import json, os, resource, shutil, statistics, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import tantivy
data, out = sys.argv[1], sys.argv[2]; idx = f"{out}/idx"
rss = lambda: next(int(l.split()[1]) / 1024 for l in open("/proc/self/status") if l.startswith("VmRSS"))
peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
def schema():
    b = tantivy.SchemaBuilder()
    b.add_unsigned_field("id", stored=True, fast=True); b.add_unsigned_field("file", indexed=True); b.add_unsigned_field("base", indexed=True)
    b.add_text_field("text", tokenizer_name="whitespace", index_option="freq"); return b.build()
SCHEMA = schema()
def add(w, path):
    for l in open(path): x = json.loads(l); w.add_document(tantivy.Document.from_dict(x, SCHEMA))
def queries(index, q, based):
    s = index.schema; O = tantivy.Occur
    words = tantivy.Query.boolean_query([(O.Should, tantivy.Query.term_query(s, "text", w, "freq")) for w in q["text"].split()])
    if not based: return words
    inb = tantivy.Query.boolean_query([(O.Should, tantivy.Query.term_query(s, "base", b)) for b in q["bases"]])
    return tantivy.Query.boolean_query([(O.Must, words), (O.Must, tantivy.Query.const_score_query(inb, 0.0))])
def main():
    if sys.argv[3:] == ["build"]:
        shutil.rmtree(idx, ignore_errors=True); os.makedirs(idx); t = time.time(); i = tantivy.Index(SCHEMA, path=idx); w = i.writer(256_000_000, 2)
        add(w, f"{data}/corpus.jsonl"); w.commit(); w.wait_merging_threads(); i.reload()
        w = i.writer(64_000_000, 1); ids = [s for s in (i.searcher().segment_ids() if hasattr(i.searcher(), "segment_ids") else [])]
        print(json.dumps({"build_s": round(time.time() - t, 1), "build_peak_mb": round(peak()), "segments": i.searcher().num_segments, "docs": i.searcher().num_docs, "corpus_lines": sum(1 for _ in open(f"{data}/corpus.jsonl")), "corpus_bytes": os.path.getsize(f"{data}/corpus.jsonl"),
                          "disk_bytes": sum(os.path.getsize(f"{idx}/{f}") for f in os.listdir(idx))})); return
    qs = [json.loads(l) for l in open(f"{data}/queries.jsonl")]; t = time.time(); i = tantivy.Index.open(idx); s = i.searcher()
    def run(q, based, s=s):
        t = time.perf_counter(); hits = s.search(queries(i, q, based), 150).hits; ids = [s.doc(a)["id"][0] for _, a in hits]
        return (time.perf_counter() - t) * 1000, ids
    run(qs[0], False); res = {"open_s": round(time.time() - t, 3), "idle_mb": round(rss())}; answers = {}
    for name, based in (("all", False), ("based", True)):
        for q in qs[:50]: run(q, based)
        for n in (1, 8, 25):
            runs = []
            for _ in range(3):
                t = time.time()
                with ThreadPoolExecutor(n) as p: got = list(p.map(lambda q: run(q, based), qs))
                ms = sorted(m for m, _ in got); runs.append((ms[250], ms[475], ms[495], 500 / (time.time() - t)))
            m = sorted(runs)[1]; res[f"{name}_{n}"] = dict(zip(("p50", "p95", "p99", "qps"), (round(v, 2) for v in m)))
        answers[name] = {str(q["id"]): ids for q, (_, ids) in zip(qs, got)}
    json.dump(answers, open(f"{out}/answers.json", "w")); res["search_peak_mb"] = round(peak())
    res["quality"] = json.loads(subprocess.check_output([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "score.py"), data, f"{out}/answers.json"]))
    count = lambda w: i.searcher().search(tantivy.Query.term_query(i.schema, "text", w, "freq"), 150).count
    raw = lambda w: any(w.encode() in open(f"{idx}/{f}", "rb").read() for f in os.listdir(idx))
    res["marker_before"] = [count("marker000123"), count("marker000222"), i.searcher().num_docs]
    for n in (1, 100):
        t = time.time(); w = i.writer(64_000_000, 1)
        for f in range(123, 123 + n): w.delete_documents_by_query(tantivy.Query.term_query(i.schema, "file", f))
        w.commit(); i.reload(); res[f"delete_{n}_hidden_s"] = round(time.time() - t, 3); w.wait_merging_threads()
        i.reload(); res[f"after_delete_{n}"] = {"marker000123": count("marker000123"), "marker000222": count("marker000222"), "docs": i.searcher().num_docs,
                                               "segments": i.searcher().num_segments, "marker_bytes_on_disk": raw("000123")}
    t = time.time(); w = i.writer(64_000_000, 1); add(w, f"{data}/new_file.jsonl"); w.commit(); i.reload(); res["fresh_s"] = round(time.time() - t, 3); res["fresh_found"] = count("marker010000")
    # Real removal: write a new index part of 50,000 passages without the file and drop the old one.
    part = [json.loads(l) for l, _ in zip(open(f"{data}/corpus.jsonl"), range(50000))]
    for name, rows in (("old", part), ("new", [x for x in part if x["file"] != 123])):
        os.makedirs(f"{out}/{name}"); t = time.time(); j = tantivy.Index(SCHEMA, path=f"{out}/{name}"); w = j.writer(64_000_000, 1)
        for x in rows: w.add_document(tantivy.Document.from_dict(x, SCHEMA))
        w.commit(); w.wait_merging_threads(); j.reload(); took = time.time() - t
        res[f"part_{name}"] = {"seconds": round(took, 3), "docs": j.searcher().num_docs, "segments": j.searcher().num_segments,
                               "marker": j.searcher().search(tantivy.Query.term_query(SCHEMA, "text", "marker000123", "freq"), 150).count}
    del j, w; t = time.time(); shutil.rmtree(f"{out}/old"); res["part_drop_s"] = round(time.time() - t, 4)
    print(json.dumps(res))
    assert res["after_delete_1"]["marker000123"] == 0 and res["after_delete_100"]["marker000222"] == 0 and res["fresh_found"] == 4 and res["part_new"]["marker"] == 0
main()
