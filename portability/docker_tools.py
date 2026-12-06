"""Inside the production-like container: ingest real files and call every tool.

Uses the installed `contextual` wheel exactly as the platform would: Harness with the worker
binary, Postgres in a sibling container, fake embedding and rerank providers (no keys in this
run), the renderers for page images. Checks the container's own hardening (user, read-only
root, no new privileges, capabilities) and reads the cgroup's peak memory and OOM kills.
Writes a JSON report; prints counts only.
"""

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
import uuid

import contextual

INGEST = {
    "repo": ["eval/docx/files/*", "eval/pptx/files/*", "eval/xlsx/files/*"],
    "docling": [
        "pdf/sources/2206.01062.pdf", "pdf/sources/redp5110_sampled.pdf", "pdf/sources/amt_handbook_sample.pdf",
        "pdf/sources/multi_page.pdf", "pdf/sources/picture_classification.pdf", "pdf/sources/right_to_left_01.pdf",
        "pdf/sources/code_and_formula.pdf", "pdf/sources/newspaper-00.pdf", "pdf/sources/elsevier-00.pdf",
        "pdf/sources/table_mislabeled_as_picture.pdf", "scanned/sources/ocr_test.pdf",
        "scanned/sources/scanned_chart_table.pdf", "docx/sources/word_sample.docx",
        "docx/sources/docx_rich_tables_01.docx", "docx/sources/equations.docx", "pptx/sources/powerpoint_sample.pptx",
        "pptx/sources/pptx_chart.pptx", "xlsx/sources/xlsx_01.xlsx", "html/sources/wiki_duck.html",
        "md/sources/wiki.md", "csv/sources/csv-comma.csv",
    ],
}
IDS = re.compile(r"\b(F\d+)\.(s[\d.]+|t\d+|i\d+)\b")


def expand(root, pattern):
    if pattern.endswith("/*"):
        folder = os.path.join(root, pattern[:-2])
        return sorted(os.path.join(folder, n) for n in os.listdir(folder)
                      if os.path.splitext(n)[1].lower() in (".docx", ".pptx", ".xlsx"))
    return [os.path.join(root, pattern)]


def read(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        return None


def hardening():
    facts = {"uid": os.getuid(), "gid": os.getgid()}
    try:
        with open("/app/.write-test", "w", encoding="utf-8") as handle:
            handle.write("x")
        facts["root_fs_read_only"] = False
    except OSError:
        facts["root_fs_read_only"] = True
    status = read("/proc/self/status") or ""
    for key in ("NoNewPrivs", "CapEff", "CapBnd", "Seccomp"):
        found = re.search(r"^" + key + r":\s*(\S+)", status, re.M)
        facts[key] = found.group(1) if found else None
    return facts


def cgroup():
    events = read("/sys/fs/cgroup/memory.events") or ""
    oom = re.search(r"^oom_kill (\d+)", events, re.M)
    peak = read("/sys/fs/cgroup/memory.peak")
    return {
        "memory_max": read("/sys/fs/cgroup/memory.max"),
        "memory_peak_mib": int(peak) // 1048576 if peak and peak.isdigit() else None,
        "oom_kills": int(oom.group(1)) if oom else None,
        "cpu_max": read("/sys/fs/cgroup/cpu.max"),
    }


class Tally:
    def __init__(self):
        self.calls = {}

    def call(self, session, name, arguments):
        entry = self.calls.setdefault(name, {"ok": 0, "images": 0, "seconds": 0.0})
        started = time.monotonic()
        try:
            result = session.call(name, arguments)
            entry["ok"] += 1
            entry["images"] += len(result.get("images") or [])
            return result
        except Exception as error:  # noqa: BLE001 - counted by type
            kind = type(error).__name__
            entry[kind] = entry.get(kind, 0) + 1
            return None
        finally:
            entry["seconds"] = round(entry["seconds"] + time.monotonic() - started, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--docling", required=True, help="docling.rs tests/data")
    parser.add_argument("--worker", default="/app/bin/contextual-worker")
    parser.add_argument("--config", default="/tmp/contextual.toml")
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    with open(args.config, "w", encoding="utf-8") as handle:
        handle.write(
            "[parser]\nmodels_dir = \"/models\"\n\n"
            "[storage]\npostgres_url_env = \"CONTEXTUAL_TEST_POSTGRES_URL\"\nblob_dir = \"/data/blobs\"\n\n"
            "[providers.embedding]\nprovider = \"fake\"\ndimensions = 64\n\n"
            "[providers.rerank]\nprovider = \"fake\"\n\n"
            "[render]\ndocx_renderer = \"/app/bin/wordcraft-cli\"\npptx_renderer = \"/app/bin/deckcraft-cli\"\n"
        )
    report = {"hardening": hardening()}
    files = []
    for pattern in INGEST["repo"]:
        files += expand(args.repo, pattern)
    for pattern in INGEST["docling"]:
        files += expand(args.docling, pattern)
    files = [f for f in files if os.path.isfile(f)]

    harness = contextual.Harness(args.worker, args.config)
    harness.migrate()
    scope = "docker-" + uuid.uuid4().hex
    started = time.monotonic()
    ingested = {}

    def ingest(path):
        begun = time.monotonic()
        try:
            info = harness.ingest(scope, path)
            return path, info.get("status"), time.monotonic() - begun, info
        except Exception as error:  # noqa: BLE001 - counted by type
            return path, "error:" + type(error).__name__, time.monotonic() - begun, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.threads) as pool:
        for path, status, seconds, info in pool.map(ingest, files):
            ingested[path] = {"status": status, "seconds": round(seconds, 2),
                              "number": (info or {}).get("number"), "format": os.path.splitext(path)[1].lower()}
    report["ingest_wall_seconds"] = round(time.monotonic() - started, 1)
    statuses = {}
    for entry in ingested.values():
        statuses[entry["status"]] = statuses.get(entry["status"], 0) + 1
    report["ingest_status"] = statuses
    report["ingest"] = {os.path.basename(p): v for p, v in ingested.items()}

    tally = Tally()
    session = harness.session(scope)
    listed = tally.call(session, "list_files", {})
    numbers = sorted(e["number"] for e in ingested.values() if e["status"] == "ready" and e["number"])
    formats = {e["number"]: e["format"] for e in ingested.values() if e["number"]}
    for number in numbers:
        file = f"F{number}"
        outline = tally.call(session, "get_outline", {"file": file})
        text = (outline or {}).get("text", "")
        found = {}
        for match in IDS.finditer(text):
            if match.group(1) == file:
                found.setdefault(match.group(2)[0], f"{file}.{match.group(2)}")
        if "s" in found:
            tally.call(session, "read_section", {"id": found["s"]})
        if "t" in found:
            tally.call(session, "get_table", {"id": found["t"], "rows": "1-5"})
            sql_name = found["t"].replace(".t", "_T")
            tally.call(session, "query_table", {"sql": f"SELECT count(*) AS n FROM {sql_name}"})
        if "i" in found:
            tally.call(session, "view_image", {"id": found["i"]})
        if formats.get(number) in (".pdf", ".docx", ".pptx"):
            tally.call(session, "view_page", {"file": file, "page": 1})
    for query in ["introduction", "total revenue", "table of contents", "figure", "summary of results"]:
        tally.call(session, "search", {"query": query})
    tally.call(session, "grep", {"pattern": "the"})
    tally.call(session, "find_tables", {"query": "total"})
    tally.call(session, "scan", {"any": ["data"], "operation": "list"})
    tally.call(session, "query_table", {"sql": "SELECT 41 + 1 AS answer"})
    report["listed"] = bool(listed)
    report["tools"] = tally.calls
    deleted = harness.delete_scope(scope)
    leftovers = [n for n in os.listdir("/data/blobs") if os.path.isdir(os.path.join("/data/blobs", n))
                 and not (n == "incoming" and not os.listdir(os.path.join("/data/blobs", n)))] \
        if os.path.isdir("/data/blobs") else []
    report["deleted"] = deleted
    report["blob_leftovers"] = len(leftovers)
    report["cgroup"] = cgroup()

    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1, sort_keys=True)
    tool_errors = sum(v for c in tally.calls.values() for k, v in c.items()
                      if k not in ("ok", "images", "seconds", "LookupError"))
    print(f"ingest: {len(files)} files in {report['ingest_wall_seconds']} s: "
          + ", ".join(f"{k} {v}" for k, v in sorted(statuses.items())))
    print("tools: " + "; ".join(
        f"{name} ok {c['ok']}" + "".join(f", {k} {v}" for k, v in c.items() if k not in ("ok", "images", "seconds"))
        + (f", images {c['images']}" if c["images"] else "")
        for name, c in sorted(tally.calls.items())))
    print(f"deleted {deleted}, blob folders left {len(leftovers)}; cgroup {report['cgroup']}; "
          f"hardening {report['hardening']}")
    failed_ingest = sum(v for k, v in statuses.items() if k != "ready")
    return 1 if failed_ingest or tool_errors or leftovers or (report["cgroup"]["oom_kills"] or 0) else 0


if __name__ == "__main__":
    sys.exit(main())
