"""Rehearsal and benchmark Cohere v2 stand-in (never shipped): open models behind the request checks
of Cohere's v2 /embed and /rerank, so the harness's real Cohere clients (contextual-cohere) run
unchanged. STANDIN_MODELS picks the models:
- fastembed (default): the e2e stand-in's models (eval/e2e/provider_server.py: bge-small-en-v1.5
  and ms-marco-MiniLM-L-6-v2, --e2e DIR), with the production model names and settings (embed-v4.0
  with output_dimension 1536, rerank-v3.5 with max_tokens_per_doc).
- granite-qwen: granite-embedding-311m-multilingual-r2 (768 dimensions) and Qwen3-Reranker-0.6B
  on ONNX Runtime (eval/rehearsal/local_models.py, --models DIR from its fetch, --cache DIR for the
  embedding cache). The harness then uses model names granite-embedding-311m-multilingual-r2 and
  qwen3-reranker-0.6b with dimensions 768 (no output_dimension is sent for them); other names
  are answered too and counted as warnings. Cohere's own truncation rules are checked as before;
  the stand-in's token limits (local_models.py) cut longer texts and count them in --stats.

- Authorization: Bearer <key> is required (401 otherwise). Two keys drive the error-path probes:
  rehearsal-revoked answers 401 (the client must not retry), rehearsal-overloaded answers 503
  with Retry-After: 2 every time (the client must wait 2 s between attempts, then give up).
- Requests the real API rejects answer 400 with a reason; doubtful rules are counted as warnings.
- Embeddings shorter than output_dimension are zero-padded to it (cosine order unchanged).
- STANDIN_FAULTS="429:0.04,503:0.02" answers that share of request bodies with the status the
  first time the body is seen (deterministic by body hash); the retry gets a normal answer.
- Only counts are recorded (in --stats and at GET /, the models' own counts under "_models"),
  never texts.

usage: python -I cohere_standin.py --port 8977 --e2e eval/e2e --stats out.json
       STANDIN_MODELS=granite-qwen python -I cohere_standin.py --port 8977 --models DIR --cache DIR --stats out.json"""
import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

EMBED_INPUT_TYPES = {"search_document", "search_query", "classification", "clustering", "image"}
EMBED_TYPES = {"float", "int8", "uint8", "binary", "ubinary", "base64"}
TRUNCATE = {"NONE", "START", "END"}
V4_DIMENSIONS = {256, 512, 1024, 1536}
MAX_TEXTS = 96
MAX_DOCUMENTS = 1000
EMBED_CONTEXT_TOKENS = 128000
REVOKED_KEY = "rehearsal-revoked"
OVERLOADED_KEY = "rehearsal-overloaded"
OVERLOADED_RETRY_AFTER = "2"

LOCK = threading.Lock()
STATE = {"phase": "main", "seen": {}, "faulted": set()}
STATS = {}
BACKEND = {"module": None}
EXPECT = {"embed": None, "rerank": None}  # model names the local models answer to (warnings otherwise)


def tokens_estimate(text):
    return max(1, math.ceil(len(text) / 4))


def bucket():
    phase = STATE["phase"]
    if phase not in STATS:
        STATS[phase] = {
            "requests": 0, "status": {}, "rejected": {}, "warnings": {}, "faults_injected": {},
            "faulted_then_ok": 0, "repeated_bodies": 0, "max_attempts_per_body": 0,
            "retry_gaps_s": [], "auth": {"bearer": 0, "missing": 0},
            "embed": {"requests": 0, "texts": 0, "max_texts": 0, "input_types": {}, "models": {},
                      "output_dimension": {}, "truncate": {}, "max_text_tokens_est": 0},
            "rerank": {"requests": 0, "documents": 0, "max_documents": 0, "models": {},
                       "max_tokens_per_doc": {}, "truncated_documents_est": 0,
                       "max_document_tokens_est": 0, "top_n_missing": 0},
            "billed": {"input_tokens": 0, "search_units": 0},
            "first_at": None, "last_at": None,
        }
    return STATS[phase]


def bump(d, key, n=1):
    key = str(key)
    d[key] = d.get(key, 0) + n


def save(path):
    if not path:
        return
    tmp = path + ".tmp"
    out = dict(STATS)
    module = BACKEND["module"]
    if module is not None and hasattr(module, "stats"):
        out["_models"] = module.stats()
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, path)


def parse_faults(spec):
    out = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        code, share = part.split(":")
        out.append((int(code), float(share)))
    return out


class Reject(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status
        self.reason = reason


def check_embed(req, st):
    model = req.get("model")
    if not isinstance(model, str) or not model:
        raise Reject(400, "embed: model is required")
    texts = req.get("texts")
    if not isinstance(texts, list) or not texts:
        raise Reject(400, "embed: texts must be a non-empty list")
    if len(texts) > MAX_TEXTS:
        raise Reject(400, "embed: more than 96 texts")
    if not all(isinstance(t, str) for t in texts):
        raise Reject(400, "embed: texts must be strings")
    if any(not t.strip() for t in texts):
        bump(st["warnings"], "embed: empty text")
    input_type = req.get("input_type")
    if input_type not in EMBED_INPUT_TYPES:
        raise Reject(400, "embed: input_type missing or invalid")
    types = req.get("embedding_types")
    if types is None:
        bump(st["warnings"], "embed: embedding_types missing")
    elif not isinstance(types, list) or not set(types) <= EMBED_TYPES or "float" not in types:
        raise Reject(400, "embed: embedding_types invalid or without float")
    truncate = req.get("truncate", "END")
    if truncate not in TRUNCATE:
        raise Reject(400, "embed: truncate invalid")
    longest = max(tokens_estimate(t) for t in texts)
    if truncate == "NONE" and longest > EMBED_CONTEXT_TOKENS:
        raise Reject(400, "embed: text over the model context with truncate NONE")
    if EXPECT["embed"] and model != EXPECT["embed"]:
        bump(st["warnings"], "embed: model is not " + EXPECT["embed"])
    dimension = req.get("output_dimension")
    if dimension is not None:
        if not model.startswith("embed-v4"):
            raise Reject(400, "embed: output_dimension on a model without it")
        if dimension not in V4_DIMENSIONS:
            raise Reject(400, "embed: output_dimension not 256/512/1024/1536")
    elif model.startswith("embed-v4"):
        dimension = 1536
    e = st["embed"]
    e["requests"] += 1
    e["texts"] += len(texts)
    e["max_texts"] = max(e["max_texts"], len(texts))
    e["max_text_tokens_est"] = max(e["max_text_tokens_est"], longest)
    bump(e["input_types"], input_type)
    bump(e["models"], model)
    bump(e["output_dimension"], dimension)
    bump(e["truncate"], truncate)
    return model, texts, input_type, dimension, sum(tokens_estimate(t) for t in texts)


def check_rerank(req, st):
    model = req.get("model")
    if not isinstance(model, str) or not model:
        raise Reject(400, "rerank: model is required")
    query = req.get("query")
    if not isinstance(query, str) or not query.strip():
        raise Reject(400, "rerank: query must be a non-empty string")
    docs = req.get("documents")
    if not isinstance(docs, list) or not docs:
        raise Reject(400, "rerank: documents must be a non-empty list")
    if len(docs) > MAX_DOCUMENTS:
        raise Reject(400, "rerank: more than 1000 documents")
    if not all(isinstance(d, str) for d in docs):
        raise Reject(400, "rerank: documents must be strings")
    if any(not d.strip() for d in docs):
        bump(st["warnings"], "rerank: empty document")
    if EXPECT["rerank"] and model != EXPECT["rerank"]:
        bump(st["warnings"], "rerank: model is not " + EXPECT["rerank"])
    top_n = req.get("top_n")
    if top_n is None:
        st["rerank"]["top_n_missing"] += 1
        top_n = len(docs)
    elif not isinstance(top_n, int) or top_n < 1:
        raise Reject(400, "rerank: top_n must be a positive integer")
    elif top_n > len(docs):
        bump(st["warnings"], "rerank: top_n above the number of documents")
    max_tokens = req.get("max_tokens_per_doc", 4096)
    if not isinstance(max_tokens, int) or max_tokens < 1:
        raise Reject(400, "rerank: max_tokens_per_doc must be a positive integer")
    r = st["rerank"]
    r["requests"] += 1
    r["documents"] += len(docs)
    r["max_documents"] = max(r["max_documents"], len(docs))
    bump(r["models"], model)
    bump(r["max_tokens_per_doc"], max_tokens)
    cut = []
    for d in docs:
        t = tokens_estimate(d)
        r["max_document_tokens_est"] = max(r["max_document_tokens_est"], t)
        if t > max_tokens:
            r["truncated_documents_est"] += 1
            d = d[: max_tokens * 4]
        cut.append(d)
    return query, cut, min(top_n, len(docs))


def make_handler(base, faults, stats_path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, obj, st=None, retry_after=None):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if retry_after is not None:
                self.send_header("Retry-After", retry_after)
            elif code == 429:
                self.send_header("Retry-After", "1")
            self.end_headers()
            self.wfile.write(body)
            if st is not None:
                with LOCK:
                    bump(st["status"], code)
                    save(stats_path)

        def do_GET(self):
            with LOCK:
                snapshot = json.loads(json.dumps(STATS))
                if hasattr(base, "stats"):
                    snapshot["_models"] = base.stats()
            self.reply(200, {"ok": True, "phase": STATE["phase"], "stats": snapshot})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n)
            if self.path == "/rehearsal/phase":
                try:
                    phase = str(json.loads(raw.decode("utf-8")).get("phase") or "main")
                except ValueError:
                    phase = "main"
                with LOCK:
                    STATE["phase"] = phase
                    STATE["seen"] = {}
                    STATE["faulted"] = set()
                    bucket()
                    save(stats_path)
                return self.reply(200, {"phase": phase})
            now = time.time()
            digest = hashlib.sha256(self.path.encode("utf-8") + b"\0" + raw).hexdigest()
            with LOCK:
                st = bucket()
                st["requests"] += 1
                st["first_at"] = st["first_at"] or now
                st["last_at"] = now
                seen = STATE["seen"].get(digest)
                if seen:
                    st["repeated_bodies"] += 1
                    st["retry_gaps_s"] = (st["retry_gaps_s"] + [round(now - seen["last"], 2)])[-200:]
                    seen["count"] += 1
                    seen["last"] = now
                else:
                    seen = STATE["seen"][digest] = {"count": 1, "last": now}
                st["max_attempts_per_body"] = max(st["max_attempts_per_body"], seen["count"])
            auth = self.headers.get("Authorization") or ""
            key = auth[len("Bearer "):] if auth.startswith("Bearer ") else ""
            with LOCK:
                st["auth"]["bearer" if key else "missing"] += 1
            if not key:
                return self.reply(401, {"message": "no api key supplied"}, st)
            if key == REVOKED_KEY:
                return self.reply(401, {"message": "invalid api token"}, st)
            if key == OVERLOADED_KEY:
                return self.reply(503, {"message": "service unavailable"}, st, retry_after=OVERLOADED_RETRY_AFTER)
            if seen["count"] == 1:
                slot = int(digest[:8], 16) % 10000 / 10000.0
                edge = 0.0
                for code, share in faults:
                    if edge <= slot < edge + share:
                        with LOCK:
                            bump(st["faults_injected"], code)
                            STATE["faulted"].add(digest)
                        return self.reply(code, {"message": "rehearsal fault %d" % code}, st)
                    edge += share
            try:
                req = json.loads(raw.decode("utf-8"))
                if not isinstance(req, dict):
                    raise Reject(400, "body is not a JSON object")
                if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                    with LOCK:
                        bump(st["warnings"], "content-type is not application/json")
                if self.path == "/v2/embed":
                    with LOCK:
                        model, texts, input_type, dimension, billed = check_embed(req, st)
                    with base.LOCK:
                        vectors = base.embed(texts, input_type == "search_query")
                    if dimension:
                        vectors = [(v + [0.0] * dimension)[:dimension] for v in vectors]
                    out = {"id": "rehearsal", "response_type": "embeddings_by_type",
                           "embeddings": {"float": vectors}, "texts": texts,
                           "meta": {"api_version": {"version": "2"}, "billed_units": {"input_tokens": billed}}}
                    with LOCK:
                        st["billed"]["input_tokens"] += billed
                elif self.path == "/v2/rerank":
                    with LOCK:
                        query, docs, top_n = check_rerank(req, st)
                    scores = base.rerank(query, docs)
                    results = sorted(({"index": i, "relevance_score": s} for i, s in enumerate(scores)),
                                     key=lambda r: -r["relevance_score"])[:top_n]
                    units = math.ceil(len(docs) / 100)
                    out = {"id": "rehearsal", "results": results,
                           "meta": {"api_version": {"version": "2"}, "billed_units": {"search_units": units}}}
                    with LOCK:
                        st["billed"]["search_units"] += units
                else:
                    raise Reject(404, "unknown path " + self.path.split("?")[0][:40])
            except Reject as r:
                with LOCK:
                    bump(st["rejected"], r.reason)
                return self.reply(r.status, {"message": r.reason}, st)
            except ValueError:
                with LOCK:
                    bump(st["rejected"], "body is not JSON")
                return self.reply(400, {"message": "invalid json"}, st)
            except Exception as e:  # the stand-in's own failure, reported as a 500
                with LOCK:
                    bump(st["rejected"], "stand-in error " + type(e).__name__)
                return self.reply(500, {"message": "stand-in error"}, st)
            with LOCK:
                if digest in STATE["faulted"]:
                    st["faulted_then_ok"] += 1
                    STATE["faulted"].discard(digest)
            return self.reply(200, out, st)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8977)
    parser.add_argument("--e2e", default="", help="directory holding provider_server.py (STANDIN_MODELS=fastembed)")
    parser.add_argument("--models", default="", help="model files from local_models.py fetch (STANDIN_MODELS=granite-qwen)")
    parser.add_argument("--cache", default="", help="embedding cache directory (STANDIN_MODELS=granite-qwen)")
    parser.add_argument("--stats", default="")
    args = parser.parse_args()
    kind = os.environ.get("STANDIN_MODELS", "fastembed")
    if kind == "fastembed":
        if not args.e2e:
            parser.error("--e2e is required with STANDIN_MODELS=fastembed")
        sys.path.insert(0, os.path.abspath(args.e2e))
        import provider_server as base  # loads the open models
    elif kind == "granite-qwen":
        if not args.models:
            parser.error("--models is required with STANDIN_MODELS=granite-qwen")
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import local_models as base
        base.init(args.models, args.cache)  # loads the models and runs the model-card self-test
        EXPECT["embed"], EXPECT["rerank"] = base.EMBED_MODEL_NAME, base.RERANK_MODEL_NAME
    else:
        raise SystemExit("STANDIN_MODELS must be fastembed or granite-qwen")
    BACKEND["module"] = base
    print("stand-in models: %s" % kind, flush=True)

    faults = parse_faults(os.environ.get("STANDIN_FAULTS", ""))
    with LOCK:
        bucket()
        save(args.stats)
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(base, faults, args.stats)).serve_forever()


if __name__ == "__main__":
    main()
