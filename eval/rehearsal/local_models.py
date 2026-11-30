"""Open embedding and rerank models for the Cohere stand-in (benchmark and rehearsal only, never
shipped), on the CPU through ONNX Runtime:
- embeddings: IBM granite-embedding-311m-multilingual-r2 (Apache-2.0), the ONNX files of its own
  repository (int8 by default; STANDIN_EMBED_ONNX=fp32 for the fp32 file), 768 dimensions, CLS
  pooling and L2 normalisation as its Sentence Transformers modules say (1_Pooling, 2_Normalize).
  The model card sets empty query and document prompts, so every input_type is embedded alike.
- rerank: Qwen/Qwen3-Reranker-0.6B (Apache-2.0) as onnx-community/Qwen3-Reranker-0.6B-ONNX
  (Apache-2.0, dynamic int8): the model card's prompt (its system line, "<Instruct>: ...\\n<Query>:
  ...\\n<Document>: ..." in the user turn, then the assistant turn with an empty think block), the
  user-turn text cut on the right to the pair's token budget as the card does, and the score
  P(yes) = softmax(logit(no), logit(yes))[yes] at the last position. One pair per run: no padding,
  so the graph's fused attention never sees a padded row.
Files are pinned to repository commits and checked by size and SHA-256 when fetched. Embeddings
are cached on disk by (model revision, file, token limit, text hash) for the job, rerank scores in
memory by (query, document) hash. Model runs take one lock, so the two models never compete for
the cores. Only counts are kept, never texts.

usage: python -I local_models.py fetch DIR      (download the pinned files and check them)"""
import hashlib
import os
import sqlite3
import sys
import threading
import time
import urllib.request

EMBED_REPO = "ibm-granite/granite-embedding-311m-multilingual-r2"
EMBED_REVISION = "44399559930365213510b1ee2eb15ded83374f0e"
EMBED_ONNX = {
    "int8": ("onnx/model_quint8_avx2.onnx", 313421909, "f1fdd44e7e1ac51f12ab7957c7bd092e064d596c288513bf9d326842f669edee"),
    "fp32": ("onnx/model.onnx", 1247170481, "75f9f258bf5013f5fe8a4dad61dd0fd16ac0cbaa7a106e3d3f41c2d04a42d541"),
}
EMBED_TOKENIZER = ("tokenizer.json", 33384821, "0087c868b33bad550a78a08d19798cfd7f713cde4f020803b8f51f405503e15f")
EMBED_MODEL_NAME = "granite-embedding-311m-multilingual-r2"
DIMENSIONS = 768

RERANK_REPO = "onnx-community/Qwen3-Reranker-0.6B-ONNX"
RERANK_REVISION = "9995c50e2310679108a55f5ccd16ba8be9f17c20"
RERANK_ONNX = ("onnx/model_quantized.onnx", 1219344796, "c9428382bb48bb31e01a6034647c86d6270761781735cafbf6d5cb4a396d0450")
RERANK_TOKENIZER = ("tokenizer.json", 11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4")
RERANK_MODEL_NAME = "qwen3-reranker-0.6b"
# Qwen/Qwen3-Reranker-0.6B 1_LogitScore/config.json: true_token_id ("yes"), false_token_id ("no").
YES_ID, NO_ID = 9693, 2152
KV_HEADS, HEAD_DIM = 8, 128  # config.json: num_key_value_heads, head_dim
RERANK_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
                 "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
RERANK_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"

EMBED_VARIANT = os.environ.get("STANDIN_EMBED_ONNX", "int8")
EMBED_MAX_TOKENS = int(os.environ.get("STANDIN_EMBED_MAX_TOKENS", "640"))
RERANK_MAX_TOKENS = int(os.environ.get("STANDIN_RERANK_MAX_TOKENS", "640"))
EMBED_BATCH = int(os.environ.get("STANDIN_EMBED_BATCH", "16"))
THREADS = max(1, min(int(os.environ.get("STANDIN_THREADS", "4")), os.cpu_count() or 1))
RERANK_CACHE_MAX = 200000

LOCK = threading.Lock()     # one embed request at a time (as provider_server.LOCK)
COMPUTE = threading.Lock()  # one model run at a time, over both models
STATE_LOCK = threading.Lock()
M = {}
STATS = {
    "models": {}, "threads": THREADS, "load_seconds": 0.0, "selftest": {},
    "embed": {"calls": 0, "inputs": 0, "cache_hits": 0, "computed": 0, "truncated": 0, "tokens": 0,
              "max_tokens": 0, "seconds": 0.0, "wait_seconds": 0.0},
    "rerank": {"calls": 0, "inputs": 0, "cache_hits": 0, "computed": 0, "truncated": 0, "tokens": 0,
               "max_tokens": 0, "seconds": 0.0, "wait_seconds": 0.0},
}


def stats():
    with STATE_LOCK:
        out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in STATS.items()}
    for part in ("embed", "rerank"):
        for k in ("seconds", "wait_seconds"):
            out[part][k] = round(out[part][k], 1)
    return out


# ------------------------------------------------------------------ files

def local_path(root, repo, revision, name):
    return os.path.join(root, repo.replace("/", "--"), revision, *name.split("/"))


def wanted(variant):
    return [(EMBED_REPO, EMBED_REVISION, EMBED_ONNX[variant]), (EMBED_REPO, EMBED_REVISION, EMBED_TOKENIZER),
            (RERANK_REPO, RERANK_REVISION, RERANK_ONNX), (RERANK_REPO, RERANK_REVISION, RERANK_TOKENIZER)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fetch(root, variant):
    got, fetched = 0, 0
    for repo, revision, (name, size, digest) in wanted(variant):
        path = local_path(root, repo, revision, name)
        if os.path.exists(path) and os.path.getsize(path) == size and sha256(path) == digest:
            got += size
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = "https://huggingface.co/%s/resolve/%s/%s" % (repo, revision, name)
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "rbench-standin/1"})
                with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as f:
                    while True:
                        block = r.read(1 << 22)
                        if not block:
                            break
                        f.write(block)
                if os.path.getsize(path + ".part") != size or sha256(path + ".part") != digest:
                    raise ValueError("size or SHA-256 differs from the pin")
                os.replace(path + ".part", path)
                break
            except Exception as e:  # network or check failure: retry, then stop the job
                print("fetch %s/%s attempt %d failed: %s" % (repo, name, attempt + 1, type(e).__name__), flush=True)
                if attempt == 3:
                    raise SystemExit("could not fetch %s/%s at %s" % (repo, name, revision))
                time.sleep(10 * (attempt + 1))
        fetched += size
    print("model files: %.0f MB cached, %.0f MB fetched (embed ONNX %s)" % (got / 1e6, fetched / 1e6, variant), flush=True)


# ------------------------------------------------------------------ loading

def session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")  # idle threads leave the cores to the worker
    return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])


def checked(root, repo, revision, item):
    name, size, _ = item
    path = local_path(root, repo, revision, name)
    if not os.path.exists(path) or os.path.getsize(path) != size:
        raise SystemExit("missing or partial model file %s/%s (run: local_models.py fetch DIR)" % (repo, name))
    return path


class DiskCache:
    def __init__(self, path):
        self.lock = threading.Lock()
        self.db = None
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.db = sqlite3.connect(path, check_same_thread=False)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=OFF")
            self.db.execute("CREATE TABLE IF NOT EXISTS e (k TEXT PRIMARY KEY, v BLOB)")
        self.mem = {}

    def get_many(self, keys):
        import numpy as np
        out = {}
        with self.lock:
            for k in keys:
                if k in self.mem:
                    out[k] = self.mem[k]
                elif self.db is not None:
                    row = self.db.execute("SELECT v FROM e WHERE k = ?", (k,)).fetchone()
                    if row:
                        out[k] = np.frombuffer(row[0], dtype=np.float32)
        return out

    def put_many(self, items):
        with self.lock:
            for k, v in items:
                if len(self.mem) < 50000:
                    self.mem[k] = v
            if self.db is not None:
                self.db.executemany("INSERT OR REPLACE INTO e (k, v) VALUES (?, ?)", [(k, v.tobytes()) for k, v in items])
                self.db.commit()


def init(models_dir, cache_dir=""):
    from tokenizers import Tokenizer
    t0 = time.time()
    if EMBED_VARIANT not in EMBED_ONNX:
        raise SystemExit("STANDIN_EMBED_ONNX must be one of %s" % sorted(EMBED_ONNX))
    etok = Tokenizer.from_file(checked(models_dir, EMBED_REPO, EMBED_REVISION, EMBED_TOKENIZER))
    etok.no_padding()
    etok.enable_truncation(max_length=EMBED_MAX_TOKENS)
    pad = etok.token_to_id("<pad>")
    M["etok"], M["epad"] = etok, (0 if pad is None else pad)
    M["esess"] = session(checked(models_dir, EMBED_REPO, EMBED_REVISION, EMBED_ONNX[EMBED_VARIANT]))
    rtok = Tokenizer.from_file(checked(models_dir, RERANK_REPO, RERANK_REVISION, RERANK_TOKENIZER))
    rtok.no_padding()
    rtok.no_truncation()
    if rtok.token_to_id("yes") != YES_ID or rtok.token_to_id("no") != NO_ID:
        raise SystemExit("reranker tokenizer: yes/no token ids differ from the model card's")
    M["rtok"] = rtok
    M["rprefix"] = rtok.encode(RERANK_PREFIX, add_special_tokens=False).ids
    M["rsuffix"] = rtok.encode(RERANK_SUFFIX, add_special_tokens=False).ids
    M["rsess"] = session(checked(models_dir, RERANK_REPO, RERANK_REVISION, RERANK_ONNX))
    outs = [o.name for o in M["rsess"].get_outputs()]
    M["rlogits"] = "logits" if "logits" in outs else outs[0]
    M["ecache"] = DiskCache(os.path.join(cache_dir, "embeddings.sqlite") if cache_dir else "")
    M["ekey"] = "%s@%s:%s:%d" % (EMBED_REPO, EMBED_REVISION, EMBED_ONNX[EMBED_VARIANT][0], EMBED_MAX_TOKENS)
    M["rcache"] = {}
    STATS["models"] = {
        "embed": {"repo": EMBED_REPO, "revision": EMBED_REVISION, "file": EMBED_ONNX[EMBED_VARIANT][0],
                  "name": EMBED_MODEL_NAME, "dimensions": DIMENSIONS, "max_tokens": EMBED_MAX_TOKENS},
        "rerank": {"repo": RERANK_REPO, "revision": RERANK_REVISION, "file": RERANK_ONNX[0],
                   "name": RERANK_MODEL_NAME, "max_pair_tokens": RERANK_MAX_TOKENS,
                   "inputs": [i.name for i in M["rsess"].get_inputs()][:4] + ["..."]},
    }
    selftest()
    STATS["load_seconds"] = round(time.time() - t0, 1)


def selftest():
    """Model-card examples (public sentences): matching pairs must win, or the stand-in stops."""
    import numpy as np
    queries = ["What is the tallest mountain in Japan?", "Wer hat das Lied Achy Breaky Heart geschrieben?",
               "ドイツの首都はどこですか？"]
    passages = ["富士山は、静岡県と山梨県にまたがる"
                "活火山で、標高3776.12 mで日本最高峰の独立"
                "峰である。",
                "Achy Breaky Heart is a country song written by Don Von Tress. Originally titled Don't Tell My Heart "
                "and performed by The Marcy Brothers in 1991.",
                "Berlin ist die Hauptstadt und ein Land der Bundesrepublik Deutschland. Die Stadt ist mit rund 3,7 "
                "Millionen Einwohnern die bevölkerungsreichste Kommune Deutschlands."]
    q = np.array(embed_raw(queries)[0])
    p = np.array(embed_raw(passages)[0])
    sim = q @ p.T
    norms = [round(float(np.linalg.norm(v)), 3) for v in q]
    rq = "What is the capital of China?"
    docs = ["The capital of China is Beijing.",
            "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and "
            "is responsible for the movement of planets around the sun."]
    scores = [rerank_one(rq, d)[0] for d in docs]
    STATS["selftest"] = {"embed_cosine": [[round(float(x), 3) for x in row] for row in sim], "embed_norms": norms,
                         "rerank_scores": [round(s, 4) for s in scores]}
    print("self-test: %s" % STATS["selftest"], flush=True)
    if list(np.argmax(sim, axis=1)) != [0, 1, 2] or any(abs(n - 1.0) > 1e-3 for n in norms):
        raise SystemExit("embedding self-test failed (model-card pairs do not match)")
    if not (scores[0] > 0.5 > scores[1]):
        raise SystemExit("rerank self-test failed (model-card pair not ranked)")


# ------------------------------------------------------------------ embeddings

def embed_raw(texts):
    """(vectors as float32 arrays, truncated texts, tokens, longest, compute s, wait s), no cache.
    Texts run longest-last in batches of STANDIN_EMBED_BATCH; the model lock is taken per batch."""
    import numpy as np
    sess, tok = M["esess"], M["etok"]
    names = [i.name for i in sess.get_inputs()]
    outs = [o.name for o in sess.get_outputs()]
    hidden_name = "last_hidden_state" if "last_hidden_state" in outs else outs[0]
    encs = tok.encode_batch(list(texts), add_special_tokens=True)
    truncated = sum(1 for e in encs if e.overflowing)
    order = sorted(range(len(encs)), key=lambda i: len(encs[i].ids))
    vecs = [None] * len(encs)
    tokens = 0
    compute = wait = 0.0
    for start in range(0, len(order), EMBED_BATCH):
        idx = order[start:start + EMBED_BATCH]
        width = max(len(encs[i].ids) for i in idx)
        ids = np.full((len(idx), width), M["epad"], dtype=np.int64)
        mask = np.zeros((len(idx), width), dtype=np.int64)
        for r, i in enumerate(idx):
            n = len(encs[i].ids)
            ids[r, :n] = encs[i].ids
            mask[r, :n] = 1
            tokens += n
        feeds = {}
        for name in names:
            if name == "input_ids":
                feeds[name] = ids
            elif name == "attention_mask":
                feeds[name] = mask
            elif name == "token_type_ids":
                feeds[name] = np.zeros_like(ids)
            elif name == "position_ids":
                feeds[name] = np.tile(np.arange(width, dtype=np.int64), (len(idx), 1))
            else:
                raise RuntimeError("embedding model input %s is not supported" % name)
        tw = time.time()
        with COMPUTE:
            tc = time.time()
            hidden = sess.run([hidden_name], feeds)[0]
            done = time.time()
        compute += done - tc
        wait += tc - tw
        cls = hidden[:, 0, :].astype(np.float32)
        cls /= np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12)
        for r, i in enumerate(idx):
            vecs[i] = cls[r].copy()
    longest = max((len(e.ids) for e in encs), default=0)
    return vecs, truncated, tokens, longest, compute, wait


def embed(texts, query=False):
    """Same interface as provider_server.embed; search_query and search_document alike (no prompts)."""
    cache = M["ecache"]
    keys = [hashlib.sha256((M["ekey"] + "\0" + t).encode("utf-8")).hexdigest() for t in texts]
    have = cache.get_many(set(keys))
    todo = {}
    for k, t in zip(keys, texts):
        if k not in have and k not in todo:
            todo[k] = t
    truncated = tokens = longest = 0
    compute = wait = 0.0
    if todo:
        arrays, truncated, tokens, longest, compute, wait = embed_raw(list(todo.values()))
        fresh = list(zip(todo.keys(), arrays))
        cache.put_many(fresh)
        have.update(fresh)
    with STATE_LOCK:
        e = STATS["embed"]
        e["calls"] += 1
        e["inputs"] += len(texts)
        e["cache_hits"] += len(texts) - len(todo)
        e["computed"] += len(todo)
        e["truncated"] += truncated
        e["tokens"] += tokens
        e["max_tokens"] = max(e["max_tokens"], longest)
        e["seconds"] += compute
        e["wait_seconds"] += wait
    return [[float(x) for x in have[k]] for k in keys]


# ------------------------------------------------------------------ rerank

def rerank_ids(query, document):
    body = "<Instruct>: %s\n<Query>: %s\n<Document>: %s" % (RERANK_INSTRUCTION, query, document)
    ids = M["rtok"].encode(body, add_special_tokens=False).ids
    budget = max(1, RERANK_MAX_TOKENS - len(M["rprefix"]) - len(M["rsuffix"]))
    cut = len(ids) > budget
    return M["rprefix"] + ids[:budget] + M["rsuffix"], cut


def rerank_one(query, document):
    """(score, truncated, tokens, compute seconds, wait seconds) for one pair."""
    import numpy as np
    ids, cut = rerank_ids(query, document)
    sess = M["rsess"]
    n = len(ids)
    feeds = {}
    for inp in sess.get_inputs():
        name = inp.name
        if name == "input_ids":
            feeds[name] = np.array([ids], dtype=np.int64)
        elif name == "attention_mask":
            feeds[name] = np.ones((1, n), dtype=np.int64)
        elif name == "position_ids":
            feeds[name] = np.arange(n, dtype=np.int64)[None, :]
        elif name.startswith("past_key_values") or name.startswith("past."):
            shape = [1, KV_HEADS, 0, HEAD_DIM]
            dims = list(inp.shape or [])
            if len(dims) == 4:
                for k in (1, 3):
                    if isinstance(dims[k], int):
                        shape[k] = dims[k]
            dtype = np.float16 if "float16" in inp.type else np.float32
            feeds[name] = np.zeros(shape, dtype=dtype)
        elif name == "use_cache_branch":
            feeds[name] = np.array([False])
        elif name in ("num_logits_to_keep", "logits_to_keep"):
            feeds[name] = np.array(1, dtype=np.int64)
        else:
            raise RuntimeError("rerank model input %s is not supported" % name)
    tw = time.time()
    with COMPUTE:
        tc = time.time()
        logits = sess.run([M["rlogits"]], feeds)[0]
        done = time.time()
    last = logits[0, -1].astype(np.float64)
    score = 1.0 / (1.0 + float(np.exp(last[NO_ID] - last[YES_ID])))
    return score, cut, n, done - tc, tc - tw


def rerank(query, documents):
    """Same interface as provider_server.rerank: one P(yes) score per document."""
    cache = M["rcache"]
    out = []
    hits = truncated = tokens = longest = 0
    compute = wait = 0.0
    for d in documents:
        k = hashlib.sha256((query + "\0" + d).encode("utf-8")).hexdigest()
        s = cache.get(k)
        if s is not None:
            hits += 1
            out.append(s)
            continue
        s, cut, n, c, w = rerank_one(query, d)
        truncated += int(cut)
        tokens += n
        longest = max(longest, n)
        compute += c
        wait += w
        with STATE_LOCK:
            if len(cache) >= RERANK_CACHE_MAX:
                cache.pop(next(iter(cache)))
            cache[k] = s
        out.append(s)
    with STATE_LOCK:
        r = STATS["rerank"]
        r["calls"] += 1
        r["inputs"] += len(documents)
        r["cache_hits"] += hits
        r["computed"] += len(documents) - hits
        r["truncated"] += truncated
        r["tokens"] += tokens
        r["max_tokens"] = max(r["max_tokens"], longest)
        r["seconds"] += compute
        r["wait_seconds"] += wait
    return out


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "fetch":
        fetch(sys.argv[2], EMBED_VARIANT)
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
