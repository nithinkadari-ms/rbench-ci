import http.client
import json
import os
from pathlib import Path
import signal
from concurrent.futures import ThreadPoolExecutor

from compare import NOW, ROOT, Server, disk_bytes, memory_sample, quantiles, require, scan, wait_for


class Engine(Server):
    health = "/"
    settings = {
        "text": "stored and indexed, whitespace including duplicates and intact hyphens",
        "ranking": "native index component, exact terms OR, k=1.2 b=0.75 d=0",
        "process": "single Node isolate, loopback HTTP, V8 old space 10240 MiB (256 MiB in 512 MiB cgroup)",
        "persistence": "plugin binary MessagePack + harness fsync and atomic rename",
        "vectors": "exact native cosine scan, similarity cutoff -1.01",
    }

    def command(self, mode, capped):
        heap = 256 if capped else 10240
        return ["node", f"--max-old-space-size={heap}", str(ROOT / "orama.mjs"),
                mode, str(self.index), str(self.port)], {}

    def rpc(self, action, timeout=180, **payload):
        return self.request("/", {"action": action, **payload}, timeout=timeout)

    def version(self):
        version = json.loads(Path(os.environ["KBX_BUILD_INFO"]).read_text())
        require(version["version"] == "3.2.0", version)
        return version

    def build(self):
        self.rpc("load", timeout=600, path=str(self.data / "corpus.jsonl"))
        self.rpc("snapshot", timeout=360)

    def settle(self):
        return disk_bytes(self.index)

    def count(self):
        return self.rpc("health")["docs"]

    def search(self, q, based):
        return [id for id, _ in self.lookup(q["text"], q["bases"] if based else None)]

    def lookup(self, term, bases=None):
        return self.rpc("query", term=term, bases=bases)

    def marker(self, f):
        return [id for id, _ in self.lookup(f"marker{f:06d}")]

    def layout(self, queries):
        term, base = "marker000123", 3
        all_hits, filtered = self.lookup(term), self.lookup(term, [base])
        require(all_hits == filtered and len(filtered) == 4 and not self.lookup(term, [2]),
                "same scores and scope under base filter")
        return {"statistics": "one instance", "all_scores": all_hits, "filtered_scores": filtered}

    def delete_witness(self, start, n):
        stored = self.rpc("stored", id=start * 40)["text"]
        needles = {"marker": f"marker{start:06d}", "stored_text": stored}
        marker = self.marker(start)
        witnesses = scan(self.index, needles)
        require(all(witnesses["matches"].values()), witnesses)
        return {"file_rows": self.rpc("countFiles", files=list(range(start, start + n)))["rows"],
                "marker_hits": len(marker), "literal_witnesses": witnesses}, needles

    def delete(self, start, n, needles, t):
        files = list(range(start, start + n))
        deleted = self.rpc("delete", ids=list(range(start * 40, (start + n) * 40)))["removed"]
        marker = self.marker(start)
        hidden = NOW() - t
        require(deleted == n * 40 and not marker, (deleted, marker))
        remaining = self.rpc("countFiles", files=files)["rows"]
        docs = self.count()
        # The old snapshot retains the original stored passage and can resurrect the deletion.
        before_checkpoint = scan(self.index, needles)
        checkpoint = self.rpc("snapshot", timeout=360)
        after_checkpoint = scan(self.index, needles)
        evidence = {"hidden_s": hidden, "file_rows_after": remaining, "marker_hits_after": len(marker),
                    "document_count_after": docs, "before_checkpoint": before_checkpoint,
                    "checkpoint": checkpoint, "after_checkpoint": after_checkpoint,
                    "purge_s": None, "purge_reason": "positive byte witness survives checkpoint"}
        if not any(after_checkpoint["matches"].values()):
            evidence.update(purge_s=NOW() - t, purge_reason="positive literal witnesses cleared from active snapshot")
            return evidence

        # Rebuild from surviving documents when dictionary residue persists. Stream out and
        # restart so the benchmark never holds two full JS indexes in the same heap.
        rebuild = self.out / "live.jsonl"
        began = NOW()
        self.rpc("exportLive", timeout=360, path=str(rebuild))
        self.stop()
        try:
            self.start("empty")
            require(self.rpc("load", timeout=600, path=str(rebuild))["docs"] == docs, "rebuild count")
            self.rpc("snapshot", timeout=360)
        finally:
            rebuild.unlink(missing_ok=True)
        # Remove lexical marker introduced by neither surviving source passage nor a dictionary.
        after_rebuild = scan(self.index, needles)
        require(not any(after_rebuild["matches"].values()) and self.count() == docs and not self.marker(start),
                after_rebuild)
        evidence.update(rebuild_s=NOW() - began, after_rebuild=after_rebuild, purge_s=NOW() - t,
                        purge_reason="rebuild from surviving documents and atomically replace old snapshot")
        return evidence

    def fresh(self, rows, f):
        t = NOW()
        self.rpc("insert", rows=rows)
        ids = wait_for(lambda: (x if len(x := self.marker(f)) == 4 else None), timeout=30)
        visible = NOW() - t
        saved = self.rpc("snapshot", timeout=360)
        return {"ids": ids, "visible_s": visible, "durable_s": NOW() - t, "snapshot": saved}

    def crash(self, rows, f):
        crash_id = f + 1
        changed = [row | {"file": crash_id, "id": crash_id * 40 + i,
                          "text": row["text"].replace(f"marker{f:06d}", f"marker{crash_id:06d}")}
                   for i, row in enumerate(rows)]
        before = self.count()
        ready = self.out / "snapshot-staged"
        self.rpc("insert", rows=changed)
        require(len(self.marker(crash_id)) == 4, "crash fixture not visible in memory")
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(self.rpc, "snapshot", timeout=360, hold=str(ready))
            try:
                wait_for(ready.exists, timeout=300, process=self.process)
                self.stop(signal.SIGKILL)
                try:
                    pending.result(timeout=10)
                except (OSError, http.client.HTTPException):
                    pass
            finally:
                self.stop(signal.SIGKILL)
        self.start("open")
        after, uncommitted = self.count(), len(self.marker(crash_id))
        return {"usable": after == before and uncommitted == 0, "interrupted_write": ready.exists(),
                "committed_marker_hits": len(self.marker(f)), "deleted_marker_hits": len(self.marker(123)),
                "uncommitted_marker_hits": uncommitted, "count": after,
                "staging_bytes": (self.index / "orama.next").stat().st_size,
                "stage": "SIGKILL after next snapshot fsync, before rename"}

    def vectors(self, vectors, queries, truth, result):
        self.index = self.out / "vector-index"
        self.index.mkdir()
        self.start("vector")
        t = NOW()
        docs = self.rpc("loadVectors", timeout=360, path=str(self.out / "vectors.f32"), size=len(vectors))["docs"]
        require(docs == len(vectors), docs)
        answer = {"document_count": docs, "build_s": NOW() - t, "build_peak_mb": self.memory().get("VmHWM"),
                  "idle_mb": self.memory().get("VmRSS"), "exact": None, "ann": None,
                  "ann_reason": "native vector index is a flat exact scan", "disk_bytes": None}
        result["vectors"] = answer
        times, recall = [], []
        with memory_sample(self) as mem:
            for q, want in zip(queries, truth):
                t = NOW()
                got = self.rpc("vectorQuery", vector=q.tolist())
                times.append((NOW() - t) * 1000)
                require(len(got) == len(set(got)) == 150, "vector query did not return 150 distinct IDs")
                recall.append(len(set(got) & want) / 150)
        answer["exact"] = quantiles(times) | mem | {"recall_at_150": sum(recall) / len(recall)}
        require(answer["exact"]["recall_at_150"] >= .99, answer["exact"])
        answer["snapshot"] = self.rpc("snapshot", timeout=360)
        answer["disk_bytes"] = self.settle()
