"""Benchmark-only LLM stand-in client (never shipped): an OpenAI-compatible chat endpoint served by llama.cpp
(llama-server, MIT) with Qwen2.5-1.5B-Instruct GGUF (Apache-2.0) on the CPU, at E2E_LLM_URL.

Methods measured with it (all cached on disk under E2E_LLM_CACHE, with call, token and time counts):
- summary: dsRAG AutoContext-style document summary (one call per document), stored as the root's search context
- context: Anthropic contextual retrieval (one call per passage: whole document + passage -> a situating
  sentence), stored as the passage node's search context; the prompt is Anthropic's published one
- sections: dsRAG AutoContext section summaries (one call per section), on every passage of the section
- questions: generated questions per passage (doc2query; one call per passage, passage only)
- hyde: a hypothetical answer passage appended to the question (query side; one call per question)
Search context is indexed by the harness (title / metadata fields) and never shown."""
import hashlib
import json
import os
import time
import urllib.request

URL = os.environ.get("E2E_LLM_URL", "")
CACHE = os.environ.get("E2E_LLM_CACHE", "")
WORK = os.environ.get("E2E_LLM_WORK", "") or CACHE
DOC_TOKENS = 5500
CONTEXT_KINDS = {"paragraph", "list", "table", "code", "formula", "footnote", "caption", "picture"}
MAX_CONTEXT_NODES = 400

CONTEXT_PROMPT = """<document>
{doc}
</document>
Here is the chunk we want to situate within the whole document
<chunk>
{chunk}
</chunk>
Please give a short succinct context to situate this chunk within the overall document for the purposes of improving search retrieval of the chunk. Answer only with the succinct context and nothing else."""

SUMMARY_PROMPT = """Here is the beginning of a document titled "{title}", with its section headings.

Headings:
{headings}

Text:
{text}

In one or two sentences, say what this document is about, naming the organisation, product, subject and period where the text states them. Answer only with the summary."""

HYDE_PROMPT = """Write a short passage (two to four sentences) that could appear in a document and answers the question below. Use the wording such a document would likely use; plausible details are fine.

Question: {question}

Passage:"""


def stats_add(stats, usage, seconds):
    stats["calls"] = stats.get("calls", 0) + 1
    stats["prompt_tokens"] = stats.get("prompt_tokens", 0) + int(usage.get("prompt_tokens") or 0)
    stats["completion_tokens"] = stats.get("completion_tokens", 0) + int(usage.get("completion_tokens") or 0)
    stats["seconds"] = round(stats.get("seconds", 0.0) + seconds, 2)


def chat(prompt, max_tokens, stats, system=None, raw=False):
    messages = ([dict(role="system", content=system)] if system else []) + [dict(role="user", content=prompt)]
    body = json.dumps(dict(messages=messages, temperature=0, max_tokens=max_tokens,
                           cache_prompt=True)).encode("utf-8")
    req = urllib.request.Request(URL.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    started = time.time()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                out = json.loads(r.read().decode("utf-8"))
            stats_add(stats, out.get("usage") or {}, time.time() - started)
            text = (out["choices"][0]["message"].get("content") or "").strip()
            return text if raw else " ".join(text.split())
        except Exception:  # retried, then the method is skipped for this item
            if attempt == 2:
                stats["errors"] = stats.get("errors", 0) + 1
                return ""
            time.sleep(5)


def _path(*parts, root=None):
    p = os.path.join(root or CACHE, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def _load(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _save(p, obj):
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, p)


def body_nodes(doc):
    """Body nodes in reading order (depth-first from the root)."""
    nodes = {n["id"]: n for n in doc["tree"]["nodes"]}
    out, stack = [], [0]
    while stack:
        i = stack.pop()
        n = nodes.get(i)
        if not n:
            continue
        if i != 0 and n.get("layer", "body") == "body":
            out.append(n)
        stack.extend(reversed(n.get("children") or []))
    return out


def node_text(n, nodes):
    t = (n.get("text") or "").strip()
    if t:
        return t
    parts = []
    stack = list(n.get("children") or [])
    while stack and len(parts) < 200:
        c = nodes.get(stack.pop(0))
        if c:
            if (c.get("text") or "").strip():
                parts.append(c["text"].strip())
            stack = list(c.get("children") or []) + stack
    return "\n".join(parts)


def doc_text(doc, enc, limit):
    out, used = [], 0
    for n in body_nodes(doc):
        t = (n.get("text") or "").strip()
        if not t:
            continue
        k = len(enc.encode(t, disallowed_special=()))
        if used + k > limit:
            break
        out.append(t)
        used += k
    return "\n".join(out)


SECTION_PROMPT = """Here is a section titled "{title}" from the document "{doc}".

{text}

In one sentence, say what this section is about, naming the subjects, entities and figures it covers. Answer only with the sentence."""

QUESTIONS_PROMPT = """Here is a passage from the document "{doc}".

{text}

Write three short questions that this passage answers, one per line. Answer only with the questions."""

METHODS = ("summary", "context", "sections", "questions")


def parents_of(doc):
    return {c: n["id"] for n in doc["tree"]["nodes"] for c in (n.get("children") or [])}


def nearest_section(nid, parents, nodes):
    p = parents.get(nid)
    while p is not None:
        if (nodes.get(p) or {}).get("kind") == "section":
            return p
        p = parents.get(p)
    return None


def enrich(set_name, doc_id, path, methods, enc):
    """Writes (once) and returns the path of an enriched copy of the harness document with the requested
    search context (methods: summary, context, sections, questions); LLM outputs are cached per document."""
    want = [m for m in METHODS if methods.get(m)]
    if not want:
        return path
    out_path = _path("enriched", set_name, "%s-%s.json" % (doc_id, "".join(dict(summary="S", context="C", sections="T", questions="Q")[m] for m in want)), root=WORK)
    if os.path.exists(out_path):
        return out_path
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    cache_path = _path("docs", set_name, doc_id + ".json")
    cache = _load(cache_path) or {}
    for key, default in (("summary", None), ("contexts", {}), ("sections", {}), ("questions", {}), ("stats", {}), ("skipped", None)):
        cache.setdefault(key, default)
    nodes = {n["id"]: n for n in doc["tree"]["nodes"]}
    title = (nodes.get(0, {}).get("text") or doc_id).strip()
    targets = [n for n in body_nodes(doc) if n["kind"] in CONTEXT_KINDS and node_text(n, nodes)]

    def clip(text, limit):
        ids = enc.encode(text, disallowed_special=())
        return enc.decode(ids[:limit]) if len(ids) > limit else text

    if "summary" in want and cache.get("summary") is None:
        headings = [n["text"].strip() for n in body_nodes(doc) if n["kind"] == "section" and (n.get("text") or "").strip()][:40]
        prompt = SUMMARY_PROMPT.format(title=title, headings=chr(10).join(headings) or "(none)", text=doc_text(doc, enc, 900))
        cache["summary"] = chat(prompt, 90, cache["stats"].setdefault("summary", {}))
        _save(cache_path, cache)
    if "context" in want:
        if len(targets) > MAX_CONTEXT_NODES:
            cache["skipped"] = "%d passages (over %d)" % (len(targets), MAX_CONTEXT_NODES)
        else:
            whole = doc_text(doc, enc, DOC_TOKENS)
            st = cache["stats"].setdefault("context", {})
            for n in targets:
                key = str(n["id"])
                if key not in cache["contexts"]:
                    cache["contexts"][key] = chat(CONTEXT_PROMPT.format(doc=whole, chunk=clip(node_text(n, nodes), 600)), 70, st)
                    if len(cache["contexts"]) % 20 == 0:
                        _save(cache_path, cache)
            _save(cache_path, cache)
    if "sections" in want:
        st = cache["stats"].setdefault("sections", {})
        for n in body_nodes(doc):
            key = str(n["id"])
            if n["kind"] != "section" or key in cache["sections"]:
                continue
            text = node_text(n, nodes)
            if not text.strip():
                continue
            cache["sections"][key] = chat(SECTION_PROMPT.format(title=(n.get("text") or "").strip(), doc=title, text=clip(text, 1500)), 60, st)
        _save(cache_path, cache)
    if "questions" in want:
        if len(targets) > MAX_CONTEXT_NODES:
            cache["skipped"] = "%d passages (over %d)" % (len(targets), MAX_CONTEXT_NODES)
        else:
            st = cache["stats"].setdefault("questions", {})
            for n in targets:
                key = str(n["id"])
                if key not in cache["questions"]:
                    cache["questions"][key] = chat(QUESTIONS_PROMPT.format(doc=title, text=clip(node_text(n, nodes), 600)), 80, st)
                    if len(cache["questions"]) % 20 == 0:
                        _save(cache_path, cache)
            _save(cache_path, cache)
    parts = {}

    def add(nid, text):
        if text:
            parts.setdefault(nid, []).append(text)

    if "summary" in want:
        add(0, cache.get("summary"))
    parents = parents_of(doc)
    for n in body_nodes(doc):
        if n["kind"] == "section":
            continue
        nid = n["id"]
        if "sections" in want:
            sec = nearest_section(nid, parents, nodes)
            if sec is not None:
                add(nid, cache["sections"].get(str(sec)))
        for method, store in (("context", "contexts"), ("questions", "questions")):
            if method in want:
                text = cache[store].get(str(nid))
                if text is None and parents.get(nid) is not None and (nodes.get(parents[nid]) or {}).get("kind") == "list":
                    text = cache[store].get(str(parents[nid]))  # list items are leaves of their own
                add(nid, text)
    doc["search_context"] = [dict(node=k, text=" ".join(v)) for k, v in sorted(parts.items())]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f)
    return out_path


def hyde(set_name, qid, question):
    p = _path("hyde", set_name, hashlib.sha1(qid.encode("utf-8")).hexdigest() + ".json")
    got = _load(p)
    if got is None:
        st = {}
        got = dict(text=chat(HYDE_PROMPT.format(question=question), 120, st), stats=st)
        _save(p, got)
    return got["text"]
