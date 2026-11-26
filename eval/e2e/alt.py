"""Benchmark-only alternative retrieval pipelines (never shipped), run over the harness parse of each file and scored
like the harness (evidence in the text delivered within the token budget):

- raptor / raptor-expand: RAPTOR (Sarthi et al., MIT code at github.com/parthsarthi03/raptor): 100-token leaves,
  UMAP + Gaussian-mixture clustering with BIC (global then local, soft threshold 0.1, re-clustering above 3,500
  tokens; ported from raptor/cluster_utils.py), recursive summaries with RAPTOR's prompt (up to 5 layers, stop at
  11 nodes), collapsed-tree retrieval over all layers. "raptor" shows the selected nodes (summaries as text);
  "raptor-expand" replaces a selected summary by its source leaves (most similar first) in the same budget.
- lightrag-local / -global / -hybrid / -naive: LightRAG (MIT): 1,200-token chunks with 100 overlap, entity and
  relation extraction with LightRAG's prompts (lightrag_prompts.py; one pass, no gleaning), entities and relations
  embedded, query keywords with LightRAG's keyword prompt; local = low-level keywords -> entities -> their chunks,
  global = high-level keywords -> relations -> their chunks, hybrid = both interleaved, naive = chunk vectors.
  Scored on the source chunks delivered (no entity / relation text).
- graphrag-local: Microsoft GraphRAG local search's text-unit selection over the same extracted graph (query ->
  10 entities by description vector -> their text units, ordered by entity rank then by the entity's relationship
  count in the unit). GraphRAG's own extraction prompt and community reports are not used.
- hipporag2: HippoRAG 2 (MIT, OSU-NLP-Group/HippoRAG) design: per-passage OpenIE (one call for entities and
  triples; prompt written here after HippoRAG's output format), phrase + passage graph with synonymy edges
  (cosine >= 0.8), query-to-fact retrieval (top 5) + LLM recognition-memory filter, personalized PageRank
  (damping 0.5) seeded by fact phrases (score / phrase passage count) and dense passage scores (weight 0.05);
  no fact left -> dense passage ranking. Passages are the baseline's ~320-token heading chunks.
- pageindex: PageIndex-style reasoning over the harness's own outline: get_outline -> the stand-in picks sections
  with PageIndex's tree-search prompt -> read_section until the budget is used. A 1.5B model understates Claude.

Ported pieces and their licences: RAPTOR clustering and summary prompt (MIT, Copyright (c) Parth Sarthi); PageIndex
tree-search prompt (MIT, Copyright (c) 2025 Vectify AI, cookbook/pageindex-vision-rag.ipynb); LightRAG prompts (MIT,
lightrag_prompts.py). Benchmark-only.

LLM: llm.py (llama.cpp + Qwen2.5-1.5B-Instruct); embeddings: the fastembed stand-in at E2E_PROVIDER_URL
(BAAI/bge-small-en-v1.5). LLM outputs are cached under E2E_LLM_CACHE/alt with call, token and time counts."""
import hashlib
import json
import os
import re
import urllib.request

import numpy as np

import llm as L
from lightrag_prompts import PROMPTS as LR

EMBED_URL = os.environ.get("E2E_PROVIDER_URL", "")
KINDS = {"paragraph", "list", "table", "code", "formula", "footnote", "caption", "picture"}
RAPTOR_PROMPT = "Write a summary of the following, including as many key details as possible: {context}:"
PAGEINDEX_PROMPT = """You are given a question and a tree structure of a document.
Each node contains a node id, node title, and a corresponding summary.
Your task is to find all tree nodes that are likely to contain the answer to the question.

Question: {query}

Document tree structure:
{tree}

Please reply in the following JSON format:
{{
    "thinking": "<Your thinking process on which nodes are relevant to the question>",
    "node_list": ["node_id_1", "node_id_2", ..., "node_id_n"]
}}
Directly return the final JSON structure. Do not output anything else."""
OPENIE_PROMPT = """Extract the named entities and the factual triples from the passage below.
Reply with JSON only, in this form:
{{"named_entities": ["entity", "..."], "triples": [["subject", "relation", "object"], ["...", "...", "..."]]}}
Every triple should name at least one of the named entities; use the passage's own wording.

Passage title: {title}
Passage:
{text}"""
FILTER_PROMPT = """Question: {query}

Candidate facts (subject, relation, object):
{facts}

Which of these facts are relevant to answering the question? Reply with JSON only: {{"fact": [["subject", "relation", "object"], ...]}} listing the relevant facts exactly as given (an empty list if none)."""


# ------------------------------------------------------------------------- helpers

def embed(texts, query=False):
    out = []
    for i in range(0, len(texts), 64):
        body = json.dumps(dict(texts=texts[i:i + 64], input_type="search_query" if query else "search_document",
                               model="local", embedding_types=["float"])).encode("utf-8")
        req = urllib.request.Request(EMBED_URL.rstrip("/") + "/v2/embed", data=body,
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
        with urllib.request.urlopen(req, timeout=900) as r:
            out += json.loads(r.read().decode("utf-8"))["embeddings"]["float"]
    a = np.array(out, dtype=np.float32).reshape(len(texts), -1) if texts else np.zeros((0, 384), dtype=np.float32)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.maximum(n, 1e-9)


class Cache:
    """LLM outputs for one file and one method, kept on disk (reused across variants, shards and runs)."""

    def __init__(self, set_name, key, method):
        self.path = os.path.join(L.CACHE, "alt", set_name, hashlib.sha1(key.encode("utf-8")).hexdigest()[:16], method + ".json")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.data = L._load(self.path) or dict(out={}, stats={})
        self.dirty = 0

    def chat(self, kind, prompt, max_tokens, system=None):
        k = hashlib.sha1(((system or "") + "\n" + prompt).encode("utf-8")).hexdigest()
        if k not in self.data["out"]:
            self.data["out"][k] = L.chat(prompt, max_tokens, self.data["stats"].setdefault(kind, {}), system=system, raw=True)
            self.dirty += 1
            if self.dirty % 10 == 0:
                self.save()
        return self.data["out"][k]

    def save(self):
        L._save(self.path, self.data)


def tokens(enc, text):
    return len(enc.encode(text, disallowed_special=()))


def first_json(text):
    for m in re.finditer(r"\{", text or ""):
        depth = 0
        for j in range(m.start(), len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[m.start():j + 1])
                    except ValueError:
                        break
    return None


def passages(doc):
    nodes = {n["id"]: n for n in doc["tree"]["nodes"]}
    parents = L.parents_of(doc)
    out = []
    for n in L.body_nodes(doc):
        if n["kind"] not in KINDS:
            continue
        # a list's items are passages of their own when the list has no text itself
        t = L.node_text(n, nodes)
        if not t.strip() or (parents.get(n["id"]) is not None and (nodes.get(parents[n["id"]]) or {}).get("kind") == "list"):
            continue
        sec = L.nearest_section(n["id"], parents, nodes)
        out.append(dict(text=t, section=sec, heading=((nodes.get(sec) or {}).get("text") or "").strip() if sec is not None else ""))
    return out


def heading_chunks(doc, enc, target=320, maximum=512):
    """The baseline's plain chunks: passages packed under their nearest heading into ~target tokens."""
    out, cur, cur_tok, heading = [], [], 0, None

    def flush():
        nonlocal cur, cur_tok
        if cur:
            out.append(((heading + "\n") if heading else "") + "\n".join(cur))
        cur, cur_tok = [], 0
    for p in passages(doc):
        if p["heading"] != heading:
            flush()
            heading = p["heading"]
        k = tokens(enc, p["text"])
        if k > maximum:
            flush()
            words = p["text"].split()
            step = max(50, int(len(words) * target / k))
            for i in range(0, len(words), step):
                cur = [" ".join(words[i:i + step])]
                flush()
            continue
        if cur and cur_tok + k > target:
            flush()
        cur.append(p["text"])
        cur_tok += k
    flush()
    return out


def token_chunks(doc, enc, size=1200, overlap=100):
    """LightRAG's chunking_by_token_size over the whole text."""
    text = "\n".join(p["text"] for p in passages(doc))
    ids = enc.encode(text, disallowed_special=())
    out = []
    for start in range(0, max(1, len(ids)), size - overlap):
        piece = enc.decode(ids[start:start + size]).strip()
        if piece:
            out.append(piece)
        if start + size >= len(ids):
            break
    return out


def pack(texts, budget, enc, stop=False):
    shown, used, seen = [], 0, set()
    for t in texts:
        if t in seen:
            continue
        k = tokens(enc, t)
        if used + k > budget:
            if stop:
                break
            continue
        seen.add(t)
        shown.append(t)
        used += k
    return "\n\n".join(shown), used


# ------------------------------------------------------------------------- RAPTOR

def _gmm(x, threshold, seed=0):
    from sklearn.mixture import GaussianMixture
    top = min(50, len(x))
    best, n_best = None, 1
    for n in range(1, top):
        b = GaussianMixture(n_components=n, random_state=seed).fit(x).bic(x)
        if best is None or b < best:
            best, n_best = b, n
    gm = GaussianMixture(n_components=n_best, random_state=seed).fit(x)
    return [np.where(p > threshold)[0] for p in gm.predict_proba(x)], n_best


def _umap(x, neighbors, dim):
    import umap
    return umap.UMAP(n_neighbors=neighbors, n_components=dim, metric="cosine", random_state=0).fit_transform(x)


def _raptor_clusters(emb, dim=10, threshold=0.1):
    """raptor/cluster_utils.perform_clustering: global UMAP + GMM, then local UMAP + GMM per global cluster."""
    n = len(emb)
    g, n_g = _gmm(_umap(emb, int((n - 1) ** 0.5), min(dim, n - 2)), threshold)
    labels = [[] for _ in range(n)]
    total = 0
    for i in range(n_g):
        members = [k for k in range(n) if i in g[k]]
        if not members:
            continue
        if len(members) <= dim + 1:
            local, n_l = [np.array([0]) for _ in members], 1
        else:
            local, n_l = _gmm(_umap(emb[members], 10, dim), threshold)
        for j in range(n_l):
            for pos, k in enumerate(members):
                if j in local[pos]:
                    labels[k].append(j + total)
        total += n_l
    return labels


def _raptor_cluster_nodes(ids, emb, toks, max_len=3500):
    labels = _raptor_clusters(emb[ids])
    out = []
    for lab in sorted({x for ls in labels for x in ls}):
        members = [ids[k] for k in range(len(ids)) if lab in labels[k]]
        if len(members) > 1 and sum(toks[m] for m in members) > max_len and len(members) < len(ids):
            out += _raptor_cluster_nodes(members, emb, toks, max_len)
        else:
            out.append(members)
    return out


def raptor_split(text, enc, max_tokens=100):
    """raptor/utils.split_text: sentences accumulated up to max_tokens."""
    out, cur, cur_tok = [], [], 0
    for s in re.split(r"(?<=[.!?])\s+|\n+", text):
        s = s.strip()
        if not s:
            continue
        k = tokens(enc, s)
        if k > max_tokens:
            words, part = s.split(), []
            for w in words:
                part.append(w)
                if tokens(enc, " ".join(part)) >= max_tokens:
                    out.append(" ".join(part))
                    part = []
            if part:
                out.append(" ".join(part))
            continue
        if cur and cur_tok + k > max_tokens:
            out.append(" ".join(cur))
            cur, cur_tok = [], 0
        cur.append(s)
        cur_tok += k
    if cur:
        out.append(" ".join(cur))
    return out


class Raptor:
    def __init__(self, docs, enc, cache):
        text = "\n".join(p["text"] for d in docs for p in passages(d))
        self.text = raptor_split(text, enc)
        self.children = [set() for _ in self.text]
        self.layer = [0] * len(self.text)
        emb = embed(self.text)
        toks = [tokens(enc, t) for t in self.text]
        current = list(range(len(self.text)))
        for layer in range(5):
            if len(current) <= 11:
                break
            clusters = _raptor_cluster_nodes(current, emb, toks)
            new = []
            for members in clusters:
                context = "\n\n".join(self.text[m] for m in members)
                summary = " ".join(cache.chat("summary", RAPTOR_PROMPT.format(context=context), 100).split())
                self.text.append(summary)
                self.children.append(set(members))
                self.layer.append(layer + 1)
                toks.append(tokens(enc, summary))
                new.append(len(self.text) - 1)
            emb = np.vstack([emb, embed([self.text[i] for i in new])])
            current = new
        cache.save()
        self.emb = emb
        self.enc = enc

    def leaves_under(self, i):
        if not self.children[i]:
            return [i]
        out = []
        for c in self.children[i]:
            out += self.leaves_under(c)
        return out

    def retrieve(self, query, budget, expand):
        q = embed([query], query=True)[0]
        sims = self.emb @ q
        order = list(np.argsort(-sims))
        if not expand:
            return pack([self.text[i] for i in order], budget, self.enc, stop=True)
        texts = []
        for i in order:
            if self.children[i]:
                leaves = sorted(set(self.leaves_under(i)), key=lambda k: -sims[k])
                texts += [self.text[k] for k in leaves]
            else:
                texts.append(self.text[i])
        return pack(texts, budget, self.enc)


# ------------------------------------------------------------------------- LightRAG / GraphRAG

def _clean(name):
    return " ".join(name.strip().strip('"').split())


class Graph:
    def __init__(self, docs, enc, cache):
        self.chunks = [c for d in docs for c in token_chunks(d, enc)]
        self.enc = enc
        self.cache = cache
        td, cd = LR["DEFAULT_TUPLE_DELIMITER"], LR["DEFAULT_COMPLETION_DELIMITER"]
        examples = "\n".join(e.format(tuple_delimiter=td, completion_delimiter=cd) for e in LR["entity_extraction_examples"])
        fill = dict(tuple_delimiter=td, completion_delimiter=cd, language="English", max_total_records=40, max_entity_records=20)
        system = LR["entity_extraction_system_prompt"].format(entity_types_guidance=LR["default_entity_types_guidance"], examples=examples, **fill)
        self.entities, self.relations = {}, {}
        for ci, chunk in enumerate(self.chunks):
            user = LR["entity_extraction_user_prompt"].format(heading_context_block="", input_text=chunk, **fill)
            out = cache.chat("extract", user, 700, system=system)
            for line in out.replace(cd, "\n").splitlines():
                parts = [x.strip() for x in line.split(td)]
                if len(parts) == 4 and parts[0].lower().endswith("entity"):
                    name = _clean(parts[1])
                    if name:
                        e = self.entities.setdefault(name.lower(), dict(name=name, desc=[], chunks=set()))
                        e["desc"].append(parts[3])
                        e["chunks"].add(ci)
                elif len(parts) == 5 and parts[0].lower().endswith("relation"):
                    a, b = _clean(parts[1]), _clean(parts[2])
                    if a and b and a.lower() != b.lower():
                        key = tuple(sorted((a.lower(), b.lower())))
                        r = self.relations.setdefault(key, dict(src=a, tgt=b, kw=[], desc=[], chunks=set()))
                        r["kw"].append(parts[3])
                        r["desc"].append(parts[4])
                        r["chunks"].add(ci)
                        for n in (a, b):
                            e = self.entities.setdefault(n.lower(), dict(name=n, desc=[], chunks=set()))
                            e["chunks"].add(ci)
        cache.save()
        self.ent_keys = sorted(self.entities)
        self.rel_keys = sorted(self.relations)
        self.ent_emb = embed([(self.entities[k]["name"] + "\n" + " ".join(self.entities[k]["desc"]))[:2000] for k in self.ent_keys])
        self.rel_emb = embed([(", ".join(self.relations[k]["kw"]) + "\t" + self.relations[k]["src"] + "\n" + self.relations[k]["tgt"] + "\n" + " ".join(self.relations[k]["desc"]))[:2000] for k in self.rel_keys])
        self.chunk_emb = embed(self.chunks)
        self.rel_count = {}
        for key, r in self.relations.items():
            for n in key:
                self.rel_count[n] = self.rel_count.get(n, 0) + 1

    def keywords(self, query):
        prompt = LR["keywords_extraction"].format(language="English", examples="\n".join(LR["keywords_extraction_examples"]), query=query)
        got = first_json(self.cache.chat("keywords", prompt, 200)) or {}
        hl = [str(x) for x in got.get("high_level_keywords") or [] if str(x).strip()]
        ll = [str(x) for x in got.get("low_level_keywords") or [] if str(x).strip()]
        return hl, ll

    def _top(self, emb, text, k):
        if not len(emb):
            return []
        q = embed([text], query=True)[0]
        return list(np.argsort(-(emb @ q))[:k])

    def _chunks_from(self, items, per=5):
        """Chunks of the ranked entities (or relations), each item's chunks ordered by how many of the ranked
        items share them (LightRAG's related-text-unit order), at most `per` per item."""
        share = {}
        for it in items:
            for c in it["chunks"]:
                share[c] = share.get(c, 0) + 1
        out = []
        for it in items:
            for c in sorted(it["chunks"], key=lambda c: (-share[c], c))[:per]:
                if c not in out:
                    out.append(c)
        return out

    def lightrag(self, query, mode, budget):
        if mode == "naive":
            order = self._top(self.chunk_emb, query, len(self.chunks))
            return pack([self.chunks[i] for i in order], budget, self.enc)
        hl, ll = self.keywords(query)
        local = self._chunks_from([self.entities[self.ent_keys[i]] for i in self._top(self.ent_emb, ", ".join(ll) or query, 40)])
        glob = self._chunks_from([self.relations[self.rel_keys[i]] for i in self._top(self.rel_emb, ", ".join(hl) or query, 40)])
        if mode == "local":
            order = local
        elif mode == "global":
            order = glob
        else:
            order = []
            for pair in zip(local + [None] * len(glob), glob + [None] * len(local)):
                for c in pair:
                    if c is not None and c not in order:
                        order.append(c)
        return pack([self.chunks[i] for i in order], budget, self.enc)

    def graphrag_local(self, query, budget):
        picked = [self.ent_keys[i] for i in self._top(self.ent_emb, query, 10)]
        units = {}
        for rank, key in enumerate(picked):
            for c in self.entities[key]["chunks"]:
                rels = sum(1 for rk, r in self.relations.items() if key in rk and c in r["chunks"])
                units.setdefault(c, (rank, -rels))
        order = sorted(units, key=lambda c: units[c])
        return pack([self.chunks[i] for i in order], budget, self.enc)


# ------------------------------------------------------------------------- HippoRAG 2

class Hippo:
    def __init__(self, docs, enc, cache, title):
        self.passages = [c for d in docs for c in heading_chunks(d, enc)]
        self.enc = enc
        self.cache = cache
        self.facts, fact_set = [], set()
        phrases = {}
        in_passage = []
        for pi, text in enumerate(self.passages):
            got = first_json(cache.chat("openie", OPENIE_PROMPT.format(title=title, text=text), 500)) or {}
            names = set()
            for e in got.get("named_entities") or []:
                if isinstance(e, str) and e.strip():
                    names.add(" ".join(e.lower().split()))
            for t in got.get("triples") or []:
                if isinstance(t, list) and len(t) == 3 and all(isinstance(x, str) and x.strip() for x in t):
                    s, r, o = (" ".join(x.lower().split()) for x in t)
                    names.update((s, o))
                    if (s, r, o) not in fact_set:
                        fact_set.add((s, r, o))
                        self.facts.append((s, r, o))
            for n in names:
                phrases.setdefault(n, len(phrases))
            in_passage.append(names)
        cache.save()
        self.phrases = phrases
        n_ph, n_pa = len(phrases), len(self.passages)
        self.n = n_ph + n_pa
        w = np.zeros((self.n, self.n), dtype=np.float32)
        for s, _, o in self.facts:
            if s in phrases and o in phrases and s != o:
                w[phrases[s], phrases[o]] += 1
                w[phrases[o], phrases[s]] += 1
        self.count = np.zeros(n_ph, dtype=np.float32)
        for pi, names in enumerate(in_passage):
            for n in names:
                w[phrases[n], n_ph + pi] += 1
                w[n_ph + pi, phrases[n]] += 1
                self.count[phrases[n]] += 1
        names = sorted(phrases, key=phrases.get)
        if names:
            pe = embed(names)
            sim = pe @ pe.T
            np.fill_diagonal(sim, 0)
            ii, jj = np.where(sim >= 0.8)
            for i, j in zip(ii, jj):
                w[i, j] += sim[i, j]
        self.w = w
        self.n_ph = n_ph
        self.passage_emb = embed(self.passages)
        self.fact_emb = embed([" ".join(f) for f in self.facts]) if self.facts else np.zeros((0, 384), dtype=np.float32)

    def retrieve(self, query, budget):
        q = embed([query], query=True)[0]
        dense = self.passage_emb @ q
        if len(self.facts):
            fs = self.fact_emb @ q
            top = list(np.argsort(-fs)[:5])
            listed = "\n".join(json.dumps(list(self.facts[i])) for i in top)
            got = first_json(self.cache.chat("filter", FILTER_PROMPT.format(query=query, facts=listed), 300)) or {}
            keep = {tuple(" ".join(str(x).lower().split()) for x in f) for f in got.get("fact") or [] if isinstance(f, list) and len(f) == 3}
            kept = [i for i in top if self.facts[i] in keep]
        else:
            kept = []
        if not kept:
            order = list(np.argsort(-dense))
        else:
            reset = np.zeros(self.n, dtype=np.float64)
            hits = np.zeros(self.n, dtype=np.float64)
            for i in kept:
                for ph in (self.facts[i][0], self.facts[i][2]):
                    k = self.phrases.get(ph)
                    if k is not None:
                        reset[k] += float(fs[i]) / max(1.0, float(self.count[k]))
                        hits[k] += 1
            reset[:self.n_ph] = np.where(hits[:self.n_ph] > 0, reset[:self.n_ph] / np.maximum(hits[:self.n_ph], 1), 0)
            span = dense.max() - dense.min()
            reset[self.n_ph:] = 0.05 * ((dense - dense.min()) / span if span > 0 else np.ones_like(dense))
            reset /= max(reset.sum(), 1e-12)
            deg = self.w.sum(axis=1).astype(np.float64)
            p = self.w.astype(np.float64) / np.maximum(deg[:, None], 1e-12)
            r = reset.copy()
            for _ in range(50):
                r = 0.5 * reset + 0.5 * (p.T @ r)
            order = list(np.argsort(-r[self.n_ph:]))
        return pack([self.passages[i] for i in order], budget, self.enc)


# ------------------------------------------------------------------------- PageIndex reasoning

def pageindex(tools, query, budget, cache, number=1):
    tools.req(dict(op="reset"))
    outline = tools.call("get_outline", dict(file="F%d" % number, depth=3))
    text = outline.get("text") or ""
    ids = re.findall(r"F\d+\.[a-z][0-9a-z.]*[0-9]", text)
    picked = []
    if not ids:
        picked = ["F%d" % number]
    else:
        got = first_json(cache.chat("tree_search", PAGEINDEX_PROMPT.format(query=query, tree=text), 400)) or {}
        for x in got.get("node_list") or []:
            x = str(x).strip()
            if x in ids and x not in picked:
                picked.append(x)
    shown, used = [], 0
    for i in picked:
        r = tools.call("read_section", dict(id=i, again=True))
        if not r.get("ok"):
            continue
        k = r.get("tokens") or 0
        if used + k > budget:
            continue
        shown.append(r["text"])
        used += k
    return "\n\n".join(shown), used, len(picked)


# ------------------------------------------------------------------------- per chat

class AltChat:
    def __init__(self, set_name, chat, parsed_dir, enc):
        self.set_name, self.enc = set_name, enc
        self.docs = []
        for d in chat["docs"]:
            with open(os.path.join(parsed_dir, "harness", d + ".json"), encoding="utf-8") as f:
                self.docs.append(json.load(f))
        self.key = "|".join(chat["docs"])
        self.title = ((self.docs[0]["tree"]["nodes"][0].get("text") or chat["docs"][0]) if self.docs else "").strip()
        self.built = {}

    def cache(self, method):
        return Cache(self.set_name, self.key, method)

    def get(self, method):
        if method not in self.built:
            c = self.cache(method)
            if method == "raptor":
                self.built[method] = (Raptor(self.docs, self.enc, c), c)
            elif method == "graph":
                self.built[method] = (Graph(self.docs, self.enc, c), c)
            elif method == "hippo":
                self.built[method] = (Hippo(self.docs, self.enc, c, self.title), c)
            else:
                self.built[method] = (None, c)
        return self.built[method]

    def run(self, method, query, budget, tools=None):
        if method in ("raptor", "raptor-expand"):
            m, c = self.get("raptor")
            out = m.retrieve(query, budget, method == "raptor-expand")
        elif method.startswith("lightrag-"):
            m, c = self.get("graph")
            out = m.lightrag(query, method.split("-", 1)[1], budget)
        elif method == "graphrag-local":
            m, c = self.get("graph")
            out = m.graphrag_local(query, budget)
        elif method == "hipporag2":
            m, c = self.get("hippo")
            out = m.retrieve(query, budget)
        elif method == "pageindex":
            _, c = self.get("pageindex")
            text, used, _ = pageindex(tools, query, budget, c)
            out = (text, used)
        else:
            raise ValueError("unknown method " + method)
        c.save()
        return out
