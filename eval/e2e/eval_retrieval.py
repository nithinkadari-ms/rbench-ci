"""Retrieval end to end: the harness's tools (search, read_section, scan) used as an agent would,
with no LLM, against a plain docling.rs + chunk + BM25 baseline, on the same files and budgets.

usage: python -I eval_retrieval.py SET PARSED_DIR E2E_BIN OUT_DIR [WORKERS]
PARSED_DIR holds harness/<id>.json and docling/<id>.json. Providers: BM25 plus the fake hashing
embedder and the fake term-overlap reranker (no Cohere key yet), so the dense and rerank stages are
stand-ins. Writes OUT_DIR/<set>-questions.jsonl (per question, encrypted by the workflow) and
OUT_DIR/<set>-summary.json; prints aggregate numbers only.

E2E_RETR_OPTS (JSON, optional): {"split": "dev"|"held"|"all", "budgets": [6000], "lite": true, "max_chats": N
(single-file chats, sampled by hash), "max_questions": N (per shared-corpus chat)}; lite skips
the agent follow-ups, the keyword-only search and the false-complete check (the main search is measured as
before). max_chats and max_questions may also be {set: N} (sets not named are not capped); "parsed_only":
true keeps only chats whose documents all have a harness parse (before the caps); "baseline": false skips
the docling.rs + BM25 baseline. E2E_RETR_SHARD "k/n" evaluates one of n shards (single-file chats by
document, shared corpora by question); `merge` mode recomputes the summary over several shards' questions
files: python -I eval_retrieval.py merge SET OUT_DIR Q1.jsonl [Q2.jsonl ...]

Variants with "providers": "cohere" call the real Cohere API (the e2e binary reads COHERE_API_KEY); the
binary keeps every embedding and rerank answer for the life of a chat's process, so further variants and
budgets of the same chat cost nothing. Each search row keeps `rerank` (requests, documents sent, best
scores of the main ranking); <set>-usage.json sums the Cohere usage and cache counters of all chats. The
printed gate columns: positives are answerable questions whose evidence was all shown (correct when the
state is not insufficient_evidence), negatives are unanswerable questions and questions none of whose
evidence was shown (correct when insufficient_evidence); balanced accuracy is the mean of the two rates."""
import collections
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import docs as D
import llm as L

OPTS = json.loads(os.environ.get("E2E_RETR_OPTS") or "{}")
BUDGETS = tuple(OPTS.get("budgets") or (6000, 2000))
LITE = bool(OPTS.get("lite"))
BASELINE = OPTS.get("baseline", True) is not False
SPLIT = OPTS.get("split") or "all"
FULL_CONTEXT = 12000
ID = r"F\d+(?:\.[a-z][0-9.]*[0-9])?"
STOP = set("""a an the of and or to in on for with by from at as is are was were be been being this that these those it its
what which who whom whose when where why how do does did done can could should would will shall may might must not no yes
than then there their they them we our you your he she his her i me my mine about into over under between during per via
any all each other some such more most less least also only very just much many few one two three use used using""".split())


# ------------------------------------------------------------------------- tool session

class Tools:
    def __init__(self, binary):
        self.p = subprocess.Popen([binary, "tools"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)

    def req(self, obj):
        self.p.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("tool process ended")
        return json.loads(line.decode("utf-8"))

    def call(self, name, args):
        return self.req(dict(op="call", name=name, args=args))

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(30)
        except Exception:
            self.p.kill()


def parse_output(text):
    items = re.findall(r'<content id="([^"]+)">\n(.*?)\n</content>', text, re.S)
    body = text.split("\ncoverage:\n", 1)
    cov = body[1] if len(body) > 1 else ""
    complete, unread, kinds = {}, [], {}
    for line in cov.splitlines():
        m = re.match(r"^(%s) (\w+) \"" % ID, line)
        if m:
            kinds[m.group(1)] = m.group(2)
            cm = re.search(r"complete: (yes|no)", line)
            if cm:
                complete[m.group(1)] = cm.group(1) == "yes"
            um = re.search(r"unread: (.*?)(?: · |$)", line)
            if um:
                unread += re.findall(ID, um.group(1))
        elif line.startswith("not shown (search budget):"):
            unread += re.findall(ID, line)
        elif line.startswith("complete: ") or line.startswith("complete, lower-ranked: "):
            for iid in re.findall(ID, line.split(": ", 1)[1]):
                complete[iid] = True
    st = re.findall(r"^result: (\w+)(?: · (.*))?$", text, re.M)
    return dict(items=items, complete=complete, unread=unread, kinds=kinds, state=st[-1][0] if st else None,
                reason=(st[-1][1] or "")[:300] if st else "")


def drop_first(body):
    """A content block's first line is its heading path; compare the unit's own text."""
    parts = body.split("\n", 1)
    return parts[1] if len(parts) > 1 else ""


def keywords(q, k=6):
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", q) if w.lower() not in STOP]
    seen, out = set(), []
    for w in sorted(words, key=lambda w: -len(w)):
        if w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return out[:k]


# ------------------------------------------------------------------------- baseline

class BM25:
    def __init__(self, texts):
        import snowballstemmer
        self.st = snowballstemmer.stemmer("english")
        self.docs = [self.terms(t) for t in texts]
        self.N = len(self.docs)
        self.avg = sum(len(d) for d in self.docs) / max(1, self.N)
        df = collections.Counter()
        for d in self.docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.tf = [collections.Counter(d) for d in self.docs]

    def terms(self, t):
        return self.st.stemWords([w for w in C.tokens(t) if w not in STOP])

    def rank(self, q, k1=1.2, b=0.75):
        qt = set(self.terms(q))
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            dl = len(self.docs[i])
            for t in qt:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / max(1e-9, self.avg)))
            scores.append(s)
        return sorted(range(self.N), key=lambda i: -scores[i])


def pack(chunks, order, budget, enc):
    out, used = [], 0
    for i in order[:200]:
        t = chunks[i]["text"]
        n = len(enc.encode(t, disallowed_special=()))
        if used + n > budget:
            continue
        out.append(t)
        used += n
    return "\n\n".join(out), used


# ------------------------------------------------------------------------- evidence

def evidence_of(set_name, g):
    """(texts, pages): text evidence and (doc id, page) evidence for a gold question."""
    texts, pages = [], []
    if set_name == "qasper":
        texts = [e.replace("FLOAT SELECTED:", "").strip() for e in g.get("evidence") or []]
    elif set_name == "tatdqa":
        texts = list(g.get("evidence") or [])
    elif set_name == "dude":
        if "extractive" in (g.get("kind") or "") and not g.get("unanswerable"):
            texts = [a for a in g.get("answers") or [] if isinstance(a, str) and len(C.tokens(a)) >= 1 and len(a) >= 3]
        pages = [(g["doc"], p) for p in g.get("pages") or []]
    elif set_name == "longdoc":
        pages = [(g["doc"], p) for p in g.get("pages") or []]
    elif set_name == "vidore":
        pages = [(d, p) for d, p, s in g.get("pages") or []]
    texts = [t for t in texts if C.tokens(t)]
    return texts, pages


def page_hits(shown, pages, page_texts):
    got = []
    for doc, p in pages:
        hit = False
        for t in page_texts.get(doc, {}).get(p, []):
            if len(C.tokens(t)) >= 8 and shown.contains(t, 0.8):
                hit = True
                break
        got.append(hit)
    return got


def findable_pages(pages, page_texts):
    return [any(len(C.tokens(t)) >= 8 for t in page_texts.get(d, {}).get(p, [])) for d, p in pages]


# ------------------------------------------------------------------------- one chat

QW = re.compile(r"^query words: shown units hold (\d+) of the (\d+) found in the files \(weighted ([0-9.]+), best unit ([0-9.]+)\)", re.M)


def features(text):
    """Signals the harness prints (for tuning its result states offline)."""
    out = {}
    m = QW.search(text)
    if m:
        out.update(qw_held=int(m.group(1)), qw_words=int(m.group(2)), qw_weight=float(m.group(3)), qw_best=float(m.group(4)))
    c = re.findall(r"^confidence: (.*)$", text, re.M)
    if c:
        out["confidence"] = c[-1][:200]
    t = re.search(r"^terms with no match: (.*)$", text, re.M)
    out["absent_terms"] = t.group(1).count('"') // 2 if t else 0
    out["fill_items"] = len(re.findall(r" · lower-ranked match", text))
    lr = re.search(r"^lower-ranked matches not shown \((\d+)\)", text, re.M)
    out["lower_ranked"] = int(lr.group(1)) if lr else 0
    sk = re.search(r"^not shown \(search budget\): (.*)$", text, re.M)
    out["skipped"] = len(re.findall(ID, sk.group(1))) if sk else 0
    return out


def harness_question(tools, set_name, g, texts, pages, budget, doc_filter, numbers, ptexts, debug, debug_fc, collect_debug, query=None):
    args = dict(query=query or g["question"])
    if doc_filter:
        args["files"] = ["F%d" % numbers[doc_filter[0]]]
    tools.req(dict(op="reset"))
    res = tools.call("search", args)
    if not res.get("ok"):
        return dict(ok=False, error=str(res.get("error"))[:200])
    po = parse_output(res["text"])
    shown = C.Shown(res["text"])
    th = [shown.contains(t) for t in texts]
    ph = page_hits(shown, pages, ptexts["harness"])
    item_shown = [(i, C.Shown(body)) for i, body in po["items"]]
    in_complete = []
    for t, hit in zip(texts, th):
        if hit:
            owners = [i for i, s in item_shown if s.contains(t)]
            in_complete.append(any(po["complete"].get(i) for i in owners) if owners else False)
    import tiktoken
    content = res["text"].split(chr(10) + "coverage:" + chr(10), 1)[0]
    content_tokens = len(tiktoken.get_encoding("o200k_base").encode(content, disallowed_special=()))
    h = dict(ok=True, state=po["state"], reason=po["reason"], tokens=res["tokens"], content_tokens=content_tokens, ms=res.get("ms"), text_hits=th, page_hits=ph,
             items=len(po["items"]), complete_items=sum(1 for v in po["complete"].values() if v),
             evidence_in_complete=in_complete, features=features(res["text"]))
    if res.get("rerank"):
        h["rerank"] = res["rerank"]
    # false-complete check on complete items (default budget only)
    if budget == BUDGETS[0] and not LITE:
        fc, checked = 0, 0
        bodies = dict(po["items"])
        for iid, isc in list(po["complete"].items())[:5]:
            if not isc or iid not in bodies or not re.match(r"^F\d+\.", iid):
                continue
            rr = tools.call("read_section", dict(id=iid, again=True))
            if not rr.get("ok"):
                continue
            full = "\n".join(drop_first(b) for _, b in parse_output(rr["text"])["items"]) or rr["text"]
            ft = C.tokens(full)
            if len(ft) > 4000 or not ft:
                continue
            checked += 1
            cover = 1.0 if C.Shown(bodies[iid]).contains(full, 0.9) else 0.0
            if cover < 0.9:
                fc += 1
                if collect_debug and len(debug_fc) < 15:
                    debug_fc.append(dict(id=iid, shown=bodies[iid][:3000], read=rr["text"][:3000], cover=round(cover, 3)))
        h["complete_checked"] = checked
        h["false_complete"] = fc
    # agent follow-ups (no LLM): read named gaps, or scan when nothing was found
    agent_text, agent_tokens, calls = res["text"], res["tokens"], 1
    if LITE:
        pass
    elif po["state"] == "partial_with_missing_items":
        for iid in list(dict.fromkeys(po["unread"]))[:3]:
            rr = tools.call("read_section", dict(id=iid))
            calls += 1
            if rr.get("ok"):
                agent_text += "\n" + rr["text"]
                agent_tokens += rr["tokens"]
    elif po["state"] == "insufficient_evidence":
        kw = keywords(g["question"])
        if kw:
            sargs = dict(any=kw, operation="list")
            if doc_filter:
                sargs["files"] = ["F%d" % numbers[doc_filter[0]]]
            rr = tools.call("scan", sargs)
            calls += 1
            if rr.get("ok"):
                agent_text += "\n" + rr["text"]
                agent_tokens += rr["tokens"]
                h["scan_state"] = parse_output(rr["text"])["state"]
    # the same search with the question reduced to its content words (no LLM)
    kw = keywords(g["question"], 8)
    if budget == BUDGETS[0] and kw and not LITE:
        kargs = dict(args, query=" ".join(kw))
        tools.req(dict(op="reset"))
        kr = tools.call("search", kargs)
        if kr.get("ok"):
            ks = C.Shown(kr["text"])
            h["keywords"] = dict(state=parse_output(kr["text"])["state"], tokens=kr["tokens"],
                                 text_hits=[ks.contains(t) for t in texts], page_hits=page_hits(ks, pages, ptexts["harness"]))
        tools.req(dict(op="reset"))
    if collect_debug and budget == BUDGETS[0] and len(debug) < 8:
        debug.append(dict(qid=g["qid"], search=res["text"][:40000], text_hits=th, page_hits=ph))
    ashown = C.Shown(agent_text) if calls > 1 else shown
    h["agent"] = dict(calls=calls, tokens=agent_tokens, text_hits=[ashown.contains(t) for t in texts],
                      page_hits=page_hits(ashown, pages, ptexts["harness"]))
    return h


def alt_question(state, set_name, chat, parsed_dir, enc, method, g, texts, pages, budget, ptexts, tools):
    """A benchmark-only alternative pipeline (alt.py) answering in place of the harness search; scored the same way."""
    try:
        if "chat" not in state:
            import alt as A
            state["chat"] = A.AltChat(set_name, chat, parsed_dir, enc)
        text, used = state["chat"].run(method, g["question"], budget, tools)
    except Exception as e:  # one method failing must not stop the others
        C.log("alt failed", method, repr(e)[:300])
        return dict(ok=False, error=repr(e)[:200])
    shown = C.Shown(text)
    th = [shown.contains(t) for t in texts]
    ph = page_hits(shown, pages, ptexts["harness"])
    return dict(ok=True, state="answered_with_support", reason="", tokens=used, content_tokens=used, text_hits=th, page_hits=ph,
                items=0, complete_items=0, evidence_in_complete=[], features={},
                agent=dict(calls=1, tokens=used, text_hits=th, page_hits=ph))


def split_of(set_name, chat, g):
    """Fixed hash split: 30% of documents are the dev split (ViDoRe: of questions; its chats are shared corpora)."""
    key = g["qid"] if set_name == "vidore" or len(chat["docs"]) != 1 else chat["docs"][0]
    return "dev" if int(C.h(set_name + ":" + key), 16) % 10 < 3 else "held"


def run_chat(job):
    set_name, chat, parsed_dir, binary, variants = job
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    docs_ok = {s: all(os.path.exists(os.path.join(parsed_dir, s, d + ".json")) for d in chat["docs"]) for s in ("harness", "docling")}
    views = {}
    for s in ("harness", "docling"):
        if docs_ok[s]:
            views[s] = {d: D.open_doc(os.path.join(parsed_dir, s, d + ".json"), s) for d in chat["docs"]}
    ptexts = {s: {d: v.page_texts() for d, v in views[s].items()} for s in views}
    fulltext = {s: {d: C.Shown(v.all_text()) for d, v in views[s].items()} for s in views}
    tokens_total = sum(v.body_tokens() for v in views["harness"].values()) if "harness" in views else None
    numbers = {d: i + 1 for i, d in enumerate(chat["docs"])}
    out = []
    debug, debug_fc = [], []
    base = None
    if "docling" in views and BASELINE:
        chunks = []
        for d in chat["docs"]:
            for c in D.chunks(views["docling"][d], enc):
                c["doc"] = d
                chunks.append(c)
        if chunks:
            base = (chunks, BM25([c["text"] for c in chunks]))
    tools = Tools(binary) if "harness" in views else None
    alt_state = {}
    try:
        for budget in BUDGETS:
            common = []
            for g in chat["questions"]:
                texts, pages = evidence_of(set_name, g)
                rec = dict(set=set_name, qid=g["qid"], budget=budget, kind=g.get("kind"), unanswerable=bool(g.get("unanswerable")),
                           n_text=len(texts), n_pages=len(pages), chat_docs=len(chat["docs"]), chat_tokens=tokens_total,
                           full_context=tokens_total is not None and tokens_total <= FULL_CONTEXT, split=split_of(set_name, chat, g))
                doc_filter = [g["doc"]] if g.get("doc") else None
                order = None
                if base:
                    chunks, bm = base
                    order = bm.rank(g["question"])
                    if doc_filter:
                        order = [i for i in order if chunks[i]["doc"] == doc_filter[0]]
                    text, used = pack(chunks, order, budget, enc)
                    shown = C.Shown(text)
                    rec["docling"] = dict(ok=True, tokens=used, text_hits=[shown.contains(t) for t in texts],
                                          page_hits=page_hits(shown, pages, ptexts["docling"]))
                    d0 = doc_filter[0] if doc_filter else None
                    rec["docling_findable_text"] = [any(fulltext["docling"][d].contains(t) for d in ([d0] if d0 else chat["docs"])) for t in texts]
                    rec["docling_findable_pages"] = findable_pages(pages, ptexts["docling"])
                if "harness" in fulltext:
                    d0 = doc_filter[0] if doc_filter else None
                    rec["harness_findable_text"] = [any(fulltext["harness"][d].contains(t) for d in ([d0] if d0 else chat["docs"])) for t in texts]
                    rec["harness_findable_pages"] = findable_pages(pages, ptexts["harness"])
                common.append((g, texts, pages, doc_filter, order, rec))
            for vi, variant in enumerate(variants):
                opened = False
                lv = variant.get("llm") or {}
                if tools:
                    files = [dict(path=L.enrich(set_name, d, os.path.join(parsed_dir, "harness", d + ".json"), lv, enc),
                                  name=d + ".pdf") for d in chat["docs"]]
                    r = tools.req(dict(variant.get("open", {}), op="open", budget=budget, files=files))
                    opened = r.get("ok")
                    if not opened:
                        C.log("open failed", variant["name"], str(r.get("error"))[:200])
                for g, texts, pages, doc_filter, order, base_rec in common:
                    rec = dict(base_rec, variant=variant["name"])
                    if tools and opened:
                        q = None
                        if lv.get("query") == "hyde":
                            passage = L.hyde(set_name, g["qid"], g["question"])
                            q = (g["question"] + " " + passage) if passage else None
                        if variant.get("alt"):
                            h = alt_question(alt_state, set_name, chat, parsed_dir, enc, variant["alt"], g, texts, pages, budget, ptexts, tools)
                        else:
                            h = harness_question(tools, set_name, g, texts, pages, budget, doc_filter, numbers, ptexts, debug, debug_fc, vi == 0, q)
                        rec["harness"] = h
                        ht = h.get("tokens") if h.get("ok") else None
                        if ht and base:
                            chunks, _ = base
                            mtext, mused = pack(chunks, order, ht, enc)
                            ms = C.Shown(mtext)
                            rec["docling_matched"] = dict(ok=True, tokens=mused, text_hits=[ms.contains(t) for t in texts],
                                                          page_hits=page_hits(ms, pages, ptexts["docling"]))
                            ct = h.get("content_tokens") or 0
                            ctext, cused = pack(chunks, order, ct, enc)
                            cs = C.Shown(ctext)
                            rec["docling_content"] = dict(ok=True, tokens=cused, text_hits=[cs.contains(t) for t in texts],
                                                          page_hits=page_hits(cs, pages, ptexts["docling"]))
                    out.append(rec)
        if tools and out:
            u = tools.req(dict(op="usage"))
            if u.get("ok"):
                out[0]["usage"] = dict(cohere=u.get("cohere") or {}, cache=u.get("cache") or {})
    finally:
        if tools:
            tools.close()
    if out and (debug or debug_fc):
        out[0]["debug"] = dict(search=debug, false_complete=debug_fc)
    return out


def chats_for(set_name, gold, manifest):
    have = {m["id"] for m in manifest}
    if set_name == "vidore":
        by = collections.defaultdict(list)
        for m in manifest:
            by[m["corpus"]].append(m["id"])
        qs = collections.defaultdict(list)
        for g in gold:
            qs[g["corpus"]].append(g)
        return [dict(docs=sorted(by[c]), questions=qs[c]) for c in sorted(qs) if by.get(c)]
    by = collections.defaultdict(list)
    for g in gold:
        if g["doc"] in have:
            by[g["doc"]].append(g)
    return [dict(docs=[d], questions=qs) for d, qs in sorted(by.items())]


# ------------------------------------------------------------------------- summary

def frac(v):
    v = [x for x in v if x is not None]
    return sum(1 for x in v if x) / len(v) if v else None


def summarize(set_name, rows):
    res = {}
    for budget in BUDGETS:
        rs = [r for r in rows if r["budget"] == budget]
        for scope in ("all", "over_full_context_limit"):
            sub = [r for r in rs if scope == "all" or not r.get("full_context")]
            key = "%d|%s" % (budget, scope)
            s = dict(questions=len(sub))
            for sysname in ("harness", "docling", "docling_matched", "docling_content"):
                ev_rec, all_ev, toks, ids_rec, ids_all = [], [], [], {}, {}
                for r in sub:
                    x = r.get(sysname)
                    if not x or not x.get("ok"):
                        continue
                    hits = (x.get("text_hits") or []) + (x.get("page_hits") or [])
                    if not hits:
                        continue
                    rec_ = sum(1 for h in hits if h) / len(hits)
                    ev_rec.append(rec_)
                    all_ev.append(1.0 if all(hits) else 0.0)
                    toks.append(x.get("tokens") or 0)
                    ids_rec[r["qid"]] = rec_
                    ids_all[r["qid"]] = 1.0 if all(hits) else 0.0
                s[sysname] = dict(n=len(ev_rec), evidence_recall=C.boot_mean(ev_rec), all_evidence=C.boot_mean(all_ev), mean_tokens=C.mean(toks))
                s[sysname + "_ids"] = (ids_rec, ids_all)
            a_rec, a_all = s.pop("docling_ids")
            b_rec, b_all = s.pop("harness_ids")
            m_rec, m_all = s.pop("docling_matched_ids")
            c_rec, c_all = s.pop("docling_content_ids")
            s["paired_recall_content_tokens"] = C.paired(c_rec, b_rec)
            s["paired_recall"] = C.paired(a_rec, b_rec)
            s["paired_all_evidence"] = C.paired(a_all, b_all)
            s["paired_recall_matched_tokens"] = C.paired(m_rec, b_rec)
            s["paired_all_evidence_matched_tokens"] = C.paired(m_all, b_all)
            kw_rec, kw_all, kw_states = [], [], collections.Counter()
            for r in sub:
                k = (r.get("harness") or {}).get("keywords")
                if not k:
                    continue
                hits = (k.get("text_hits") or []) + (k.get("page_hits") or [])
                kw_states[k.get("state")] += 1
                if hits:
                    kw_rec.append(sum(1 for x in hits if x) / len(hits))
                    kw_all.append(1.0 if all(hits) else 0.0)
            s["keyword_query"] = dict(n=len(kw_rec), evidence_recall=C.boot_mean(kw_rec), all_evidence=C.boot_mean(kw_all), states=dict(kw_states))
            # agent arm and states (harness only)
            ag_rec, ag_all, ag_tok, states, fc, chk, inc, sc = [], [], [], collections.Counter(), 0, 0, [], collections.Counter()
            for r in sub:
                x = r.get("harness")
                if not x or not x.get("ok"):
                    continue
                states[x.get("state")] += 1
                fc += x.get("false_complete") or 0
                chk += x.get("complete_checked") or 0
                inc += x.get("evidence_in_complete") or []
                if x.get("scan_state"):
                    sc[x["scan_state"]] += 1
                a = x.get("agent") or {}
                hits = (a.get("text_hits") or []) + (a.get("page_hits") or [])
                if hits:
                    ag_rec.append(sum(1 for h in hits if h) / len(hits))
                    ag_all.append(1.0 if all(hits) else 0.0)
                    ag_tok.append(a.get("tokens") or 0)
            s["agent"] = dict(n=len(ag_rec), evidence_recall=C.boot_mean(ag_rec), all_evidence=C.boot_mean(ag_all), mean_tokens=C.mean(ag_tok))
            s["states"] = dict(states)
            s["scan_states_after_insufficient"] = dict(sc)
            s["false_complete"] = dict(items_checked=chk, false=fc, rate=(fc / chk) if chk else None)
            s["delivered_evidence_in_complete_units"] = frac(inc)
            # state versus what was delivered
            cross = collections.Counter()
            for r in sub:
                x = r.get("harness")
                if not x or not x.get("ok"):
                    continue
                hits = (x.get("text_hits") or []) + (x.get("page_hits") or [])
                if r.get("unanswerable"):
                    bucket = "unanswerable"
                elif not hits:
                    bucket = "no_gold"
                elif all(hits):
                    bucket = "all_delivered"
                elif any(hits):
                    bucket = "some_delivered"
                else:
                    bucket = "none_delivered"
                cross[bucket + "|" + str(x.get("state"))] += 1
            s["state_by_delivery"] = dict(cross)
            # parse findability
            for sysname in ("harness", "docling"):
                f = []
                for r in sub:
                    f += (r.get(sysname + "_findable_text") or []) + (r.get(sysname + "_findable_pages") or [])
                s[sysname + "_evidence_findable_in_parse"] = frac(f)
            res[key] = s
    return res


def cap_of(name, set_name):
    cap = OPTS.get(name)
    if isinstance(cap, dict):
        cap = cap.get(set_name)
    return int(cap) if cap else None


def parsed(chat, parsed_dir):
    return all(os.path.exists(os.path.join(parsed_dir, "harness", d + ".json")) for d in chat["docs"])


def select(set_name, chats, parsed_dir=None):
    """Keeps the questions of E2E_RETR_OPTS split and of this job's E2E_RETR_SHARD."""
    if OPTS.get("parsed_only") and parsed_dir:
        chats = [c for c in chats if parsed(c, parsed_dir)]
    shard = os.environ.get("E2E_RETR_SHARD") or "0/1"
    k, n = (int(x) for x in shard.split("/"))
    out = []
    for chat in chats:
        qs = []
        for g in chat["questions"]:
            if SPLIT != "all" and split_of(set_name, chat, g) != SPLIT:
                continue
            key = g["qid"] if len(chat["docs"]) != 1 else chat["docs"][0]
            if n > 1 and int(C.h("shard:" + key), 16) % n != k:
                continue
            qs.append(g)
        cap = cap_of("max_questions", set_name)
        if cap and len(chat["docs"]) != 1:
            qs = sorted(qs, key=lambda g: C.h("sample:" + g["qid"]))[:cap]
        if qs:
            out.append(dict(chat, questions=qs))
    cap = cap_of("max_chats", set_name)
    if cap:
        single = sorted((c for c in out if len(c["docs"]) == 1), key=lambda c: C.h("sample:" + c["docs"][0]))[:cap]
        out = single + [c for c in out if len(c["docs"]) != 1]
    return out


def report(set_name, rows, out_dir):
    names = list(dict.fromkeys(r.get("variant") for r in rows if r.get("variant")))
    summ = {}
    for v in names:
        summ[v] = {}
        for split in ("all", "dev", "held"):
            sub = [r for r in rows if r.get("variant") == v and (split == "all" or r.get("split") == split)]
            summ[v][split] = summarize(set_name, sub)
    C.dump(summ, os.path.join(out_dir, set_name + "-summary.json"))
    return summ


def rate(cross, bucket, state):
    total = sum(v for k, v in cross.items() if k.startswith(bucket + "|"))
    return (cross.get(bucket + "|" + state, 0) / total) if total else None


def gate(cross):
    """(positive rate, negative rate, balanced accuracy, positives, negatives) of the result state as an
    evidence gate: positives (all evidence shown) should not be insufficient_evidence, negatives
    (unanswerable or none shown) should."""
    def count(buckets, insufficient):
        n = k = 0
        for key, v in cross.items():
            b, state = key.split("|", 1)
            if b in buckets:
                n += v
                if (state == "insufficient_evidence") == insufficient:
                    k += v
        return k, n
    pk, pn = count(("all_delivered",), False)
    nk, nn = count(("unanswerable", "none_delivered"), True)
    tpr = pk / pn if pn else None
    tnr = nk / nn if nn else None
    ba = (tpr + tnr) / 2 if tpr is not None and tnr is not None else None
    return tpr, tnr, ba, pn, nn


def usage_total(rows):
    total = collections.Counter()
    for r in rows:
        u = r.get("usage") or {}
        for part in ("cohere", "cache"):
            for k, v in (u.get(part) or {}).items():
                if isinstance(v, (int, float)):
                    total[part + "." + k] += v
    return dict(total)


def main():
    if sys.argv[1] == "merge":
        set_name, out_dir = sys.argv[2:4]
        rows = []
        for p in sys.argv[4:]:
            rows += C.jsonl(p)
        report(set_name, rows, out_dir)
        return
    set_name, parsed_dir, binary, out_dir = sys.argv[1:5]
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    variants = json.loads(os.environ.get("E2E_RETR_VARIANTS") or "[]") or [dict(name="default", open={})]
    os.makedirs(out_dir, exist_ok=True)
    gold = C.jsonl(os.path.join(C.set_dir(set_name), "gold.jsonl"))
    manifest = C.jsonl(os.path.join(C.set_dir(set_name), "manifest.jsonl"))
    chats = select(set_name, chats_for(set_name, gold, manifest), parsed_dir)
    C.log("retrieval", set_name, "chats", len(chats), "questions", sum(len(c["questions"]) for c in chats), "variants", [v["name"] for v in variants])
    rows = []
    jobs = [(set_name, c, parsed_dir, binary, variants) for c in chats]
    with ProcessPoolExecutor(workers) as ex:
        for i, rs in enumerate(ex.map(run_chat, jobs)):
            rows += rs
            if (i + 1) % 25 == 0:
                C.log("chats done", i + 1, "/", len(chats))
    C.write_jsonl(os.path.join(out_dir, set_name + "-questions.jsonl"), rows)
    usage = usage_total(rows)
    C.dump(dict(set=set_name, chats=len(chats), usage=usage), os.path.join(out_dir, set_name + "-usage.json"))
    summ = report(set_name, rows, out_dir)
    lines = ["### Retrieval: %s" % set_name, "",
             "| variant | split | budget | questions | harness recall | docling+BM25 recall | diff [95% CI] | harness all-evidence | docling all-evidence | harness tokens | diff at harness tokens [95% CI] | diff at harness content tokens [95% CI] | answered: all / none delivered | insufficient: all / none delivered / unanswerable | gate: positives ok / negatives ok / balanced (n pos / neg) | states |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in variants:
        for split in ("all", "dev", "held"):
            for key, s in summ.get(v["name"], {}).get(split, {}).items():
                b, scope = key.split("|")
                if scope != "all":
                    continue
                h, d = s["harness"], s["docling"]
                pr, pm = s["paired_recall"], s["paired_recall_matched_tokens"]
                cross = s["state_by_delivery"]
                pc = s.get("paired_recall_content_tokens")
                tpr, tnr, ba, pn, nn = gate(cross)
                lines.append("| %s | %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s | %s / %s / %s | %s / %s / %s (%d / %d) | %s |" % (
                    v["name"], split, b, s["questions"], C.fmt(h["evidence_recall"][0]), C.fmt(d["evidence_recall"][0]),
                    C.ci(pr["diff"], pr["lo"], pr["hi"]) if pr else "–", C.fmt(h["all_evidence"][0]), C.fmt(d["all_evidence"][0]),
                    C.fmt(h["mean_tokens"], 0), C.ci(pm["diff"], pm["lo"], pm["hi"]) if pm else "–", C.ci(pc["diff"], pc["lo"], pc["hi"]) if pc else "–",
                    C.fmt(rate(cross, "all_delivered", "answered_with_support")), C.fmt(rate(cross, "none_delivered", "answered_with_support")),
                    C.fmt(rate(cross, "all_delivered", "insufficient_evidence")), C.fmt(rate(cross, "none_delivered", "insufficient_evidence")),
                    C.fmt(rate(cross, "unanswerable", "insufficient_evidence")), C.fmt(tpr), C.fmt(tnr), C.fmt(ba), pn, nn,
                    json.dumps(s["states"])))
    lines.append("")
    if usage:
        lines.append("Cohere usage (%s, %d chats): %s" % (set_name, len(chats), ", ".join("%s %s" % (k, C.fmt(v, 0)) for k, v in sorted(usage.items()))))
        lines.append("")
    C.summary_out("\n".join(lines))


if __name__ == "__main__":
    main()
