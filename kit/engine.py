from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import re
import signal
import time

from compare import NOW, ROOT, Server, disk_bytes, memory_sample, quantiles, require, scan, timed_queries, wait_for

PIN = "44a2af8770df57dd8090788952a9b01a590c54a6"
TABLE = "doc.passages"
FIELDS = 'id INTEGER, "file" INTEGER, base INTEGER, "text" TEXT INDEX USING FULLTEXT WITH (analyzer=\'whitespace\')'
CONFIG = "WITH (number_of_replicas=0, refresh_interval='1s')"


class Engine(Server):
    port = 4200
    settings = {
        "text": "stored and indexed, Lucene whitespace, intact hyphens",
        "ranking": "Lucene BM25 defaults, OR MATCH on one text field, one primary shard",
        "process": "one JVM / one node, loopback HTTP SQL, 2 GiB heap (192 MiB in 512 MiB cgroup)",
        "delete": "default retention, scheduled refresh, optimize expunge then merge to one with flush",
        "layouts": "one shared shard, one shard per base partition, four-shard statistics probe",
        "vectors": "FLOAT_VECTOR(1024), vector_similarity exact, knn_match native HNSW, one primary shard",
    }

    def command(self, mode, capped):
        self.mode = mode
        cmd = [str(Path(os.environ["KBX_CRATE_HOME"]) / "bin/crate"),
               "-Cdiscovery.type=single-node", "-Cnetwork.host=127.0.0.1",
               "-Chttp.port=4200", "-Ctransport.port=4300", "-Cpsql.port=5433",
               "-Cudc.enabled=false", "-Ccluster.name=index-comparison",
               f"-Cpath.data={self.index}", f"-Cpath.logs={self.out / 'logs'}"]
        return cmd, {"CRATE_HEAP_SIZE": "192m" if capped else "2g",
                     "CRATE_JAVA_OPTS": "-XX:ActiveProcessorCount=4 -XX:-HeapDumpOnOutOfMemoryError"}

    def sql(self, stmt, args=(), *, bulk=None, timeout=180, sent=None):
        payload = {"stmt": stmt, "args": args} if bulk is None else {"stmt": stmt, "bulk_args": bulk}
        return self.request("/_sql", payload, timeout=timeout, sent=sent)

    def one(self, stmt, args=()):
        return self.sql(stmt, args)["rows"][0][0]

    def ready(self):
        if self.mode == "open":
            response = self.sql("SELECT count(*) FROM sys.shards WHERE schema_name='doc' "
                                "AND table_name='passages' AND routing_state='STARTED'", timeout=2)
            return response["rows"] == [[1]]
        return self.sql("SELECT 1", timeout=2)["rows"] == [[1]]

    def version(self):
        version, sha = self.sql('SELECT version[\'number\'], version[\'build_hash\'] FROM sys.nodes')["rows"][0]
        require(version.removesuffix("-SNAPSHOT") == "6.6.0" and sha == PIN, (version, sha))
        return {"version": version, "commit": sha, "installation": os.environ["KBX_CRATE_INSTALL"]}

    def ddl(self, table, shards=1, partitioned=False):
        pk = "id, base" if partitioned or shards != 1 else "id"
        cluster = " BY (base)" if shards > 1 else ""
        partition = " PARTITIONED BY (base)" if partitioned else ""
        self.sql(f"CREATE TABLE {table} ({FIELDS}, PRIMARY KEY ({pk})) "
                 f"CLUSTERED{cluster} INTO {shards} SHARDS{partition} {CONFIG}")

    def copy(self, table, path, expected):
        response = self.sql(f"COPY {table} FROM ? WITH (shared=false)", (path.resolve().as_uri(),), timeout=600)
        require(response["rowcount"] == expected, response)
        self.sql(f"REFRESH TABLE {table}")
        require(self.one(f"SELECT count(*) FROM {table}") == expected, (table, expected))

    def build(self):
        self.ddl(TABLE)
        expected = json.loads((self.data / "meta.json").read_text())["passages"]
        self.copy(TABLE, self.data / "corpus.jsonl", expected)
        self.sql(f"OPTIMIZE TABLE {TABLE} WITH (max_num_segments=1, flush=true)", timeout=480)
        self.sql(f"REFRESH TABLE {TABLE}")

    def settle(self):
        return disk_bytes(self.index)

    def count(self):
        return self.one(f"SELECT count(*) FROM {TABLE}")

    def lookup(self, term, bases=None, table=TABLE, scores=False):
        args = [term]
        scope = ""
        if bases:
            scope = " AND base IN (" + ", ".join("?" for _ in bases) + ")"
            args += bases
        fields = "id, _score" if scores else "id"
        statement = (f'SELECT {fields} FROM {table} WHERE MATCH("text", ?) USING best_fields '
                     f"WITH (operator='or'){scope} ORDER BY _score DESC, id LIMIT 150")
        return self.sql(statement, args)["rows"]

    def search(self, q, based):
        return [row[0] for row in self.lookup(q["text"], q["bases"] if based else None)]

    def marker(self, f):
        return [row[0] for row in self.lookup(f"marker{f:06d}")]

    def layout(self, queries):
        part, multi, control = "doc.by_base", "doc.four_shards", "doc.shard_control"
        answer = {}
        try:
            t = NOW()
            self.ddl(part, partitioned=True)
            self.copy(part, self.data / "corpus.jsonl", self.count())
            answer["partition_build_s"] = NOW() - t
            shards = ("SELECT count(*) FROM sys.shards WHERE schema_name='doc' "
                      "AND table_name='by_base' AND routing_state='STARTED'")
            answer["partition_shards"] = self.one(shards)
            require(answer["partition_shards"] == 20, answer)
            term = "marker000123"
            for name, table in (("shared", TABLE), ("partitioned", part)):
                answer[name] = {"all": self.lookup(term, table=table, scores=True),
                                "filtered": self.lookup(term, [3], table, scores=True)}
                all_scores = dict(answer[name]["all"])
                filtered_scores = dict(answer[name]["filtered"])
                require(len(all_scores) == 4 and all_scores.keys() == filtered_scores.keys()
                        and not self.lookup(term, [2], table), answer[name])
                answer[name]["filter_score_deltas"] = {
                    id: filtered_scores[id] - score for id, score in all_scores.items()}
            require(answer["shared"]["all"] != answer["partitioned"]["all"], "expected local statistics")
            answer["partition_explain"] = self.sql(
                f'EXPLAIN SELECT id FROM {part} WHERE base=3 AND MATCH("text", \'marker000123\') '
                "ORDER BY _score DESC LIMIT 150")["rows"]
            for name, table, shards in (("four_shard_scores", multi, 4), ("one_shard_scores", control, 1)):
                self.ddl(table, shards=shards)
                inserted = self.sql(f'INSERT INTO {table} SELECT id, "file", base, "text" FROM {TABLE} WHERE id < 20000')
                self.sql(f"REFRESH TABLE {table}")
                require(inserted["rowcount"] == self.one(f"SELECT count(*) FROM {table}") == 20000, inserted)
                answer[name] = self.lookup(term, table=table, scores=True)
                require(len(answer[name]) == 4, answer)
            require(answer["four_shard_scores"] != answer["one_shard_scores"], "expected shard-local statistics")

            adapter = PartitionSearch(self, part)
            answer["based_performance"] = {}
            for callers in (1, 8, 25):
                timed_queries(adapter, queries[:50], True, callers)
                stats, hits = timed_queries(adapter, queries, True, callers)
                answer["based_performance"][str(callers)] = stats
            path = self.out / "partition-answers.json"
            path.write_text(json.dumps({"based": hits}))
            import subprocess
            import sys
            answer["quality"] = json.loads(subprocess.check_output(
                [sys.executable, str(ROOT / "score.py"), str(self.data), str(path)]))
            return answer
        finally:
            self.sql(f"DROP TABLE IF EXISTS {part}")
            self.sql(f"DROP TABLE IF EXISTS {multi}")
            self.sql(f"DROP TABLE IF EXISTS {control}")

    def files_count(self, start, n):
        return self.one(f'SELECT count(*) FROM {TABLE} WHERE "file" >= ? AND "file" < ?', (start, start + n))

    def segment_state(self):
        return self.sql("SELECT segment_name, num_docs, deleted_docs, search, committed, fully_merged_docs "
                        "FROM sys.segments WHERE table_schema='doc' AND table_name='passages' "
                        "ORDER BY segment_name")["rows"]

    def shard_path(self):
        shard = Path(self.one("SELECT path FROM sys.shards WHERE schema_name='doc' AND table_name='passages'"))
        require(shard.is_relative_to(self.index), str(shard))
        return shard

    def disk_state(self, shard, previous):
        present = {str(path.relative_to(shard)) for root in ("index", "translog")
                   for path in (shard / root).glob("*") if path.is_file()}
        mappings = [Path(f"/proc/{self.process.pid}/maps").read_text()]
        for fd in Path(f"/proc/{self.process.pid}/fd").iterdir():
            try:
                mappings.append(os.readlink(fd))
            except FileNotFoundError:
                pass
        deleted_maps = "\n".join(mappings)
        open_removed = [name for name in previous - present if f"{shard / name} (deleted)" in deleted_maps]
        segments = self.segment_state()
        return {"files": sorted(present), "original_files_remaining": sorted(previous & present),
                "original_files_open_after_unlink": sorted(open_removed),
                "segments": segments, "shard_bytes": disk_bytes(shard),
                "translog": self.one("SELECT translog_stats FROM sys.shards "
                                     "WHERE schema_name='doc' AND table_name='passages'")}

    def delete_witness(self, start, n):
        original = self.one(f'SELECT "text" FROM {TABLE} WHERE id=?', (start * 40,))
        require(f"marker{start:06d}" in original, "stored passage missing its marker")
        needles = {"marker": f"marker{start:06d}", "stored_text": original}
        shard = self.shard_path()
        disk = self.disk_state(shard, set())
        marker = self.marker(start)
        require(sum(row[1] for row in disk["segments"] if row[3]) == self.count(), disk)
        return {"file_rows": self.files_count(start, n), "marker_hits": len(marker),
                "literal_witnesses": scan(shard, needles), "disk": disk}, (shard, needles, set(disk["files"]))

    def delete(self, start, n, witness, t):
        shard, needles, original = witness
        response = self.sql(f'DELETE FROM {TABLE} WHERE "file" >= ? AND "file" < ?', (start, start + n))
        ack = NOW() - t
        require(response["rowcount"] == n * 40, response)
        wait_for(lambda: not self.marker(start) and self.files_count(start, n) == 0, timeout=15)
        hidden = NOW() - t
        after_delete = self.disk_state(shard, original)
        evidence = {"ack_s": ack, "hidden_s": hidden, "file_rows_after": self.files_count(start, n),
                    "marker_hits_after": len(self.marker(start)), "document_count_after": self.count(),
                    "natural_disk": after_delete, "natural_witnesses": scan(shard, needles), "maintenance": []}

        def probe():
            state = self.disk_state(shard, original)
            # Locks and checkpoints can be reused. Same segment/translog payload names can retain old bytes.
            payload = [name for name in state["original_files_remaining"] + state["original_files_open_after_unlink"]
                       if re.search(r"/(_[^/]+|translog-\d+\.tlog)$", name)]
            searchable = [row for row in state["segments"] if row[3]]
            # A zero deletion count alone is insufficient when older files stay open.
            literals = scan(shard, needles)
            clean = bool(searchable) and not payload and all(row[2] == 0 for row in searchable)
            clean = clean and sum(row[1] for row in searchable) == self.count()
            clean = clean and not any(literals["matches"].values())
            return state | {"remaining_original_payload": payload, "literal_witnesses": literals}, clean

        # Allow ordinary refresh/merge briefly before forcing maintenance.
        time.sleep(2)
        state, clean = probe()
        evidence["after_background_wait"] = state
        for options in ("only_expunge_deletes=true, flush=true", "max_num_segments=1, flush=true"):
            if clean:
                break
            began = NOW()
            self.sql(f"OPTIMIZE TABLE {TABLE} WITH ({options})", timeout=480)
            self.sql(f"REFRESH TABLE {TABLE}")
            state, clean = probe()
            evidence["maintenance"].append({"options": options, "seconds": NOW() - began, "disk": state})
        evidence.update(purge_s=NOW() - t if clean else None,
                        purge_reason=("tracked segment/translog payload gone with no reported deletions"
                                      if clean else "original payload or retained deletions remain in the probe"))
        return evidence

    def insert(self, docs, sent=None):
        return self.sql(f'INSERT INTO {TABLE} (id, "file", base, "text") VALUES (?, ?, ?, ?)',
                        bulk=[[d["id"], d["file"], d["base"], d["text"]] for d in docs], sent=sent)

    def fresh(self, rows, f):
        t = NOW()
        inserted = self.insert(rows)
        require(sum(r["rowcount"] for r in inserted["results"]) == len(rows), inserted)
        ack = NOW() - t
        ids = wait_for(lambda: (x if len(x := self.marker(f)) == 4 else None), timeout=15)
        return {"ids": ids, "visible_s": NOW() - t, "ack_s": ack, "refresh_ms": 1000}

    def crash(self, rows, f):
        import threading
        crash_file = f + 1
        # Amplify a second upload so there is a window to observe the request in sys.jobs.
        staged = self.out / "interrupted.jsonl"
        with staged.open("w") as target:
            for i in range(40_000):
                row = rows[i % len(rows)]
                text = row["text"].replace(f"marker{f:06d}", f"marker{crash_file:06d}")
                target.write(json.dumps(row | {"id": crash_file * 40 + i, "file": crash_file, "text": text}) + "\n")
        statement = f"COPY {TABLE} FROM ? WITH (shared=false)"
        sent = threading.Event()
        active = False
        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = worker.submit(self.sql, statement, (staged.as_uri(),), sent=sent)
            try:
                require(sent.wait(10), "client did not send COPY")
                active = bool(wait_for(lambda: self.one("SELECT count(*) FROM sys.jobs WHERE stmt = ?", (statement,)),
                                       timeout=10, process=self.process))
                require(not pending.done(), "COPY finished before SIGKILL")
                self.stop(signal.SIGKILL)
                try:
                    pending.result(timeout=10)
                    active = False
                except (OSError, http.client.HTTPException):
                    pass
            finally:
                self.stop(signal.SIGKILL)
                staged.unlink(missing_ok=True)
        self.start("open")
        self.sql(f"REFRESH TABLE {TABLE}")
        count = self.count()
        return {"usable": count > 0, "count": count, "interrupted_write": active,
                "committed_marker_hits": len(self.marker(f)), "deleted_marker_hits": len(self.marker(123)),
                "interrupted_file_rows": self.files_count(crash_file, 1),
                "stage": "SIGKILL after COPY appeared in sys.jobs and before client acknowledgement"}

    def vectors(self, vectors, queries, truth, result):
        self.index = self.out / "vector-index"
        self.index.mkdir()
        self.start("empty")
        self.sql("CREATE TABLE doc.vectors (id INTEGER PRIMARY KEY, embedding FLOAT_VECTOR(1024)) "
                 "CLUSTERED INTO 1 SHARDS WITH (number_of_replicas=0, refresh_interval=-1)")
        path = self.out / "vectors.jsonl"
        with path.open("w") as target:
            for id, v in enumerate(vectors):
                target.write(json.dumps({"id": id, "embedding": v.tolist()}, separators=(",", ":")) + "\n")
        t = NOW()
        try:
            self.copy("doc.vectors", path, len(vectors))
            self.sql("OPTIMIZE TABLE doc.vectors WITH (max_num_segments=1, flush=true)", timeout=480)
            self.sql("REFRESH TABLE doc.vectors")
        finally:
            path.unlink(missing_ok=True)
        answer = {"document_count": len(vectors), "build_s": NOW() - t, "build_peak_mb": self.memory().get("VmHWM"),
                  "idle_mb": self.memory().get("VmRSS"), "disk_bytes": self.settle(), "exact": None, "ann": None}
        result["vectors"] = answer
        for method, stmt in (
            ("exact", "SELECT id FROM doc.vectors ORDER BY vector_similarity(embedding, ?::float_vector(1024)) DESC, id LIMIT 150"),
            ("ann", "SELECT id FROM doc.vectors WHERE knn_match(embedding, ?::float_vector(1024), 150) "
                    "ORDER BY _score DESC, id LIMIT 150"),
        ):
            times, recall = [], []
            with memory_sample(self) as mem:
                for q, want in zip(queries, truth):
                    t = NOW()
                    response = self.sql(stmt, (q.tolist(),))
                    times.append((NOW() - t) * 1000)
                    got = {row[0] for row in response["rows"]}
                    require(len(got) == 150, (method, len(got)))
                    recall.append(len(got & want) / 150)
            answer[method] = quantiles(times) | mem | {"recall_at_150": sum(recall) / len(recall)}
        require(answer["exact"]["recall_at_150"] >= .99, answer["exact"])


class PartitionSearch:
    def __init__(self, engine, table):
        self.engine = engine
        self.table = table

    def memory(self):
        return self.engine.memory()

    def search(self, q, based):
        return [row[0] for row in self.engine.lookup(q["text"], q["bases"] if based else None, self.table)]
