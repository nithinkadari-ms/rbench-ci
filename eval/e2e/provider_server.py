"""Benchmark-only stand-in for the Cohere API (never shipped): /v2/embed and /v2/rerank answered by
open models on the CPU through fastembed (Apache-2.0):
- embeddings: BAAI/bge-small-en-v1.5 (MIT), 384 dimensions, query prefix applied for search_query
- rerank: Xenova/ms-marco-MiniLM-L-6-v2 (Apache-2.0), logits turned into 0..1 with a sigmoid
The harness talks to it with its own Cohere clients (base_url http://127.0.0.1:PORT), so the
production code path is what is measured. Embeddings are cached by text for the whole job.

usage: python -I provider_server.py PORT"""
import hashlib
import json
import math
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
LOCK = threading.Lock()
# At most two rerank calls at a time, in small batches: unbounded parallel calls over long
# passages most likely ran a runner out of memory (QASPER, run 45751844314).
RERANK_SLOTS = threading.Semaphore(2)
RERANK_BATCH = 16
EMBED = TextEmbedding(EMBED_MODEL)
RERANK = TextCrossEncoder(RERANK_MODEL)
CACHE = {}
STATS = {"embedded": 0, "cached": 0, "rerank_calls": 0, "rerank_pairs": 0}


def embed(texts, query):
    keys = [hashlib.sha1(((b"q:" if query else b"d:") + t.encode("utf-8"))).hexdigest() for t in texts]
    todo = [(k, t) for k, t in zip(keys, texts) if k not in CACHE]
    if todo:
        fn = EMBED.query_embed if query else EMBED.passage_embed
        for (k, _), v in zip(todo, fn([t for _, t in todo])):
            CACHE[k] = [float(x) for x in v]
    STATS["embedded"] += len(todo)
    STATS["cached"] += len(texts) - len(todo)
    return [CACHE[k] for k in keys]


def rerank(query, documents):
    STATS["rerank_calls"] += 1
    STATS["rerank_pairs"] += len(documents)
    with RERANK_SLOTS:
        scores = list(RERANK.rerank(query, documents, batch_size=RERANK_BATCH))
    return [1.0 / (1.0 + math.exp(-float(s))) for s in scores]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(200, dict(ok=True, stats=STATS))

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path.endswith("/v2/embed"):
                with LOCK:
                    vecs = embed(req.get("texts") or [], req.get("input_type") == "search_query")
                self.reply(200, {"id": "local", "embeddings": {"float": vecs}, "texts": req.get("texts") or []})
            elif self.path.endswith("/v2/rerank"):
                docs = req.get("documents") or []
                scores = rerank(req.get("query") or "", docs) if docs else []
                results = sorted(({"index": i, "relevance_score": s} for i, s in enumerate(scores)), key=lambda r: -r["relevance_score"])
                self.reply(200, {"id": "local", "results": results})
            else:
                self.reply(404, {"message": "unknown path"})
        except Exception as e:  # report, never crash the server
            self.reply(500, {"message": str(e)[:300]})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8977
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
