"""Typesense HTTP adapter for the index comparison."""
from contextlib import closing, contextmanager
import http.client
import json
import threading
import time
from urllib.parse import urlencode

from bench import (Container, TOP, batches, disk_sizes, group_sizes, require_rss,
                   summarize, unique_disk_bytes, wait_until)


NAME = "typesense"
COMMIT = "107fca9068542f5abc12c524b359c4a9d7389b1a"
SEPARATE_BASED = False
PORT = 8108
COLLECTION = "passages"
KEY = "index-comparison-local"
SETTINGS = {
    "build": "official image typesense/typesense:31.0.rc31 (2026-12-16); source read at 107fca9 (2026-12-14)",
    "transport": "HTTP on loopback, persistent connection per client thread",
    "keyword_schema": "text string, file and base int32; numeric filters; '-' kept in codes",
    "keyword_query": "native text match; no prefix/typos/synonyms/split-join; both_sides:10 with drop_tokens_threshold=150",
    "scope": "same collection; numeric base inclusion filter",
    "vectors": "cosine, 1024 dimensions, HNSW defaults for construction, ef=250, filter range covers all IDs",
    "storage": "single-node Raft, default RocksDB settings and manual compact/snapshot",
}
LOCAL = threading.local()


def argv():
    return ("--data-dir=/data", f"--api-key={KEY}", "--api-address=127.0.0.1",
            "--peering-address=127.0.0.1", "--thread-pool-size=8")


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)


def connection():
    if not hasattr(LOCAL, "http"):
        LOCAL.http = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    return LOCAL.http


def mark_restart():
    if hasattr(LOCAL, "http"):
        LOCAL.http.close()
        del LOCAL.http


def request(method, path, params=None, data=None, *, jsonl=False, missing=False):
    if params:
        path += "?" + urlencode(params)
    headers = {"X-TYPESENSE-API-KEY": KEY}
    if data is not None:
        headers["Content-Type"] = "text/plain" if jsonl else "application/json"
        if not jsonl:
            data = json.dumps(data, separators=(",", ":")).encode()
    client = connection()
    try:
        client.request(method, path, body=data, headers=headers)
        response = client.getresponse()
        body = response.read()
    except (OSError, http.client.HTTPException):
        client.close()
        raise
    if response.status == 404 and missing:
        return None
    if response.status >= 300:
        raise RuntimeError(f"{method} {path.split('?')[0]}: HTTP {response.status}: {body[:400]!r}")
    return body if jsonl else (json.loads(body) if body else None)


def ready(server):
    if not server.alive():
        raise RuntimeError("Typesense exited before readiness")
    try:
        return request("GET", "/health").get("ok")
    except (OSError, http.client.HTTPException, RuntimeError):
        return False


def create(collection=COLLECTION, vector=False):
    fields = [{"name": "file", "type": "int32"}, {"name": "base", "type": "int32"}]
    if vector:
        fields.append({"name": "embedding", "type": "float[]", "num_dim": 1024, "vec_dist": "cosine"})
    else:
        fields.append({"name": "text", "type": "string"})
    request("POST", "/collections", data={"name": collection, "symbols_to_index": ["-"], "fields": fields})


def encoded(rows):
    return b"\n".join(json.dumps({**row, "id": str(row["id"])}, separators=(",", ":")).encode()
                      for row in rows) + b"\n"


def ingest(rows, mode, collection=COLLECTION, batch_size=2000):
    for batch in batches(rows, batch_size):
        response = request("POST", f"/collections/{collection}/documents/import",
                           {"action": "create", "return_id": "true", "batch_size": "1000"},
                           encoded(batch), jsonl=True)
        results = [json.loads(line) for line in response.splitlines()]
        failures = [item for item in results if not item.get("success")]
        if len(results) != len(batch) or failures:
            raise RuntimeError(f"import accepted {len(results) - len(failures)}/{len(batch)}: "
                               f"{[item.get('error') for item in failures[:3]]}")


def verify_count(mode, expected, collection=COLLECTION):
    observed = request("GET", f"/collections/{collection}")["num_documents"]
    if observed != expected:
        raise RuntimeError(f"indexed {observed}/{expected} passages")


def compact():
    if not request("POST", "/operations/db/compact", data={}).get("success"):
        raise RuntimeError("database compaction failed")


def snapshot():
    response = request("POST", "/operations/snapshot", data={})
    if isinstance(response, dict) and response.get("success") is False:
        raise RuntimeError(f"snapshot failed: {response}")


def settle():
    compact()
    snapshot()


def parse_search(result):
    if result.get("code") or result.get("search_cutoff"):
        raise RuntimeError(f"search failed or cut off: {result.get('code')} {result.get('error')}")
    return [int(hit["document"]["id"]) for hit in result["hits"]]


def search(query, mode, collection=COLLECTION, **overrides):
    params = {
        "q": query["text"], "query_by": "text", "per_page": TOP, "include_fields": "id",
        "highlight_fields": "none", "prefix": "false", "num_typos": 0,
        "split_join_tokens": "off", "enable_synonyms": "false", "drop_tokens_threshold": TOP,
        "drop_tokens_mode": "both_sides:10",
    }
    if mode == "based":
        params["filter_by"] = f"base:=[{','.join(map(str, query['bases']))}]"
    params.update(overrides)
    return parse_search(request("GET", f"/collections/{collection}/documents/search", params))


def objects_present(rows, mode):
    # Batched exact ID filter verifies all document mappings independently of lexical scoring.
    present = set()
    for batch in batches(iter(rows), TOP):
        ids = ",".join(str(row["id"]) for row in batch)
        present.update(search({"text": "*"}, "all", filter_by=f"id:=[{ids}]"))
    return present


def delete(rows, mode):
    files = sorted({row["file"] for row in rows})
    filters = ",".join(map(str, files))
    result = request("DELETE", f"/collections/{COLLECTION}/documents",
                     {"filter_by": f"file:=[{filters}]", "batch_size": 1000})
    if result["num_deleted"] != len(rows):
        raise RuntimeError(f"logical deletion removed {result['num_deleted']}/{len(rows)} rows")


def dictionary(row, mode):
    return None


def purge_probe():
    start = time.perf_counter()
    compact()
    compact_s = time.perf_counter() - start
    start = time.perf_counter()
    snapshot()
    return {"commands_s": {"POST /operations/db/compact": round(compact_s, 3),
                           "POST /operations/snapshot": round(time.perf_counter() - start, 3)},
            "dictionary": "not applicable"}


@contextmanager
def interrupted_insert(rows, mode):
    path = f"/collections/{COLLECTION}/documents/import?action=create"
    data = encoded(rows)
    split_at = data.rfind(b"\n", 0, 240000) + 1
    if not 196605 <= split_at < len(data):
        raise ValueError("crash fixture cannot reach the streamed import threshold")
    with closing(http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)) as client:
        client.putrequest("POST", path)
        client.putheader("X-TYPESENSE-API-KEY", KEY)
        client.putheader("Content-Type", "text/plain")
        client.putheader("Content-Length", str(len(data)))
        client.endheaders()
        client.send(data[:split_at])
        wait_until(lambda: request("GET", f"/collections/{COLLECTION}/documents/{rows[0]['id']}",
                                   missing=True), timeout=30)
        yield {"bytes_sent": split_at, "declared_bytes": len(data),
               "passage_visible_before_kill": rows[0]["id"]}


def probe(root, logs):
    server = Container(__import__(__name__), root, logs)
    try:
        server.start()
        wait_until(lambda: ready(server), timeout=300)
        create()
        rows = [
            {"id": 0, "file": 0, "base": 0, "text": "alder birch cedar"},
            {"id": 1, "file": 1, "base": 1, "text": "alder cedar birch"},
            {"id": 2, "file": 2, "base": 0, "text": "birch"},
            {"id": 3, "file": 3, "base": 0, "text": "alder alder alder alder"},
            {"id": 4, "file": 4, "base": 0, "text": "alder"},
            {"id": 5, "file": 5, "base": 1, "text": "po-123456"},
            {"id": 6, "file": 6, "base": 1, "text": "po 123456"},
        ]
        ingest(iter(rows), "all")
        return {
            "term_order_and_middle_term_only": search({"text": "alder birch cedar"}, "all"),
            "filter_only_or": search({"text": "*"}, "all", filter_by="text:alder || text:birch || text:cedar"),
            "single_term_frequency": search({"text": "alder"}, "all"),
            "base_filter": search({"text": "alder birch cedar", "bases": [0]}, "based"),
            "hyphenated_code": search({"text": "po-123456"}, "all"),
        }
    finally:
        server.finish("keyword-probe")


def vectors(suite):
    import numpy as np

    dims, centers, queries_n = 1024, 1000, 50
    count = 5000 if suite.smoke else 100000
    rng = np.random.default_rng(7)
    centroids = rng.standard_normal((centers, dims), dtype=np.float32)
    def draw(n):
        chosen = centroids[rng.integers(0, centers, size=n)]
        return (chosen + 0.20 * rng.standard_normal((n, dims), dtype=np.float32)).astype(np.float64).round(6)
    values = draw(count)
    questions = draw(queries_n)
    normalized = values.astype(np.float32)
    normalized /= np.linalg.norm(normalized, axis=1, keepdims=True)
    unit_queries = questions.astype(np.float32)
    unit_queries /= np.linalg.norm(unit_queries, axis=1, keepdims=True)
    cosine = unit_queries @ normalized.T
    # Exact full scan with deterministic ID tie-break.
    truth = [set(np.lexsort((np.arange(count), -scores))[:TOP].tolist()) for scores in cosine]
    collection = "dense"
    server = Container(__import__(__name__), suite.stage_root / "vector", suite.logs)
    try:
        server.start()
        wait_until(lambda: ready(server), timeout=300)
        create(collection, vector=True)
        start = time.perf_counter()
        ingest(({"id": i, "file": i, "base": 0, "embedding": v.tolist()}
                for i, v in enumerate(values)), "all", collection, 500)
        settle()
        verify_count("all", count, collection)
        build_s = time.perf_counter() - start
        build_peak = require_rss(server.memory(), "VmHWM")
        disk = disk_sizes(server.root)
        disk_bytes = unique_disk_bytes(server.root, disk)
        server.finish("vector-build")
        server.start()
        wait_until(lambda: ready(server), timeout=300)
        idle = server.memory()

        def query(vector, cutoff):
            body = {"searches": [{
                "collection": collection, "q": "*", "filter_by": "file:>=0",
                "per_page": TOP, "include_fields": "id", "highlight_fields": "none",
                "vector_query": f"embedding:({json.dumps(vector.tolist(), separators=(',', ':'))},"
                                f"k:{TOP},ef:250,flat_search_cutoff:{cutoff})",
                "search_cutoff_ms": 120000,
            }]}
            return parse_search(request("POST", "/multi_search", data=body)["results"][0])

        results = {}
        for method, cutoff in (("exact", count + 1), ("approximate", 0)):
            for vector in questions[:5]:
                query(vector, cutoff)
            latencies, recalls = [], []
            with server.sample() as peak:
                for vector, expected in zip(questions, truth):
                    start = time.perf_counter()
                    hits = query(vector, cutoff)
                    latencies.append((time.perf_counter() - start) * 1000)
                    if len(set(hits)) != TOP:
                        raise RuntimeError(f"{method} vector search returned {len(set(hits))}/{TOP} unique ids")
                    recalls.append(len(expected.intersection(hits)) / TOP)
            results[method] = {**summarize(latencies), "recall_at_150_vs_numpy_cosine": float(np.mean(recalls)),
                               "peak_mb": require_rss(peak), "flat_search_cutoff": cutoff}
        suite.set("vectors", {"vectors": count, "dimensions": dims, "centers": centers,
                              "queries": queries_n, "build_s": round(build_s, 3), "build_peak_mb": build_peak,
                              "idle_mb": require_rss(idle), "disk_bytes": disk_bytes,
                              "storage_bytes_by_path_including_links": group_sizes(disk), **results})
        if results["exact"]["recall_at_150_vs_numpy_cosine"] < 0.999:
            raise RuntimeError("flat vector search disagreed with the exact reference")
    finally:
        server.finish("vector-final")
