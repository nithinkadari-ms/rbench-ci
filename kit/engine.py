"""Sonic Channel adapter for the index comparison."""
from contextlib import contextmanager
import itertools
from pathlib import Path
import socket
import threading
import time

from bench import Container, TOP, batches, wait_until


NAME = "sonic"
COMMIT = "45c3cffb223348d222bdd9ec9e79235d9d791ee2"
SEPARATE_BASED = True
COLLECTION = "passages"
PORT = 1491
PASSWORD = "index-comparison-local"
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-"
LOCAL = threading.local()
SETTINGS = {
    "build": "sonic-server 1.10.2, sonic-core 0.4.2, locked release build, experimental-api enabled",
    "transport": "Sonic Channel on loopback, persistent socket per client thread, 256 acknowledged commands per ingest pipeline",
    "key_encoding": "passage number reversibly encoded as four base-64 ASCII characters",
    "keyword_query": "LANG(none), code is a single special token, query_alternates_try=0, minimum IDF gate=0",
    "limits": "150 results, 1000 scoring candidates, FST defaults, WAL enabled",
    "scope": "separate all/based indexes; one bucket per base and deterministic ascending-base rank interleave for based",
    "storage": "RocksDB zstd, 16 MiB write buffer, 64 MiB cache; forced flush, compaction and FST consolidate",
}


def argv():
    return ("--config", "/data/index-comparison.cfg")


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    Path(root, "index-comparison.cfg").write_text(f'''
[server]
log_level = "warn"

[channel]
inet = "127.0.0.1:{PORT}"
tcp_timeout = 300
auth_password = "{PASSWORD}"

[normalization]
unicode_normalization = "nfkc"

[tokenization]
detect_special_patterns = true
compat_split_special_patterns = false

[search]
query_limit_maximum = 150
query_alternates_try = 0
query_minimum_term_idf_default = 0.0

[store.kv]
path = "/data/kv"
retain_word_objects = 1000
database.write_buffer_size = 16384
database.block_cache_size = 64
database.cache_index_and_filter_blocks = true
database.write_ahead_log = true

[store.fst]
path = "/data/fst"
''', encoding="utf-8")


def oid(ident):
    if not 0 <= ident < 64 ** 4:
        raise ValueError(f"passage id beyond four-character encoding: {ident}")
    return "".join(ALPHABET[(ident >> shift) & 63] for shift in (18, 12, 6, 0))


def un_oid(token):
    if len(token) != 4:
        raise ValueError(f"bad object id: {token!r}")
    number = 0
    for char in token:
        number = (number << 6) + ALPHABET.index(char)
    return number


def bucket(mode, base):
    return "all" if mode == "all" else f"b{base:02d}"


class Channel:
    def __init__(self, mode):
        self.socket = socket.create_connection(("127.0.0.1", PORT), timeout=120)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.stream = self.socket.makefile("rb")
        try:
            self.expect("CONNECTED")
            self.send(f"START {mode} {PASSWORD}")
            self.expect("STARTED")
        except Exception:
            self.close()
            raise

    def close(self):
        self.stream.close()
        self.socket.close()

    def send(self, commands):
        self.socket.sendall((commands + "\r\n").encode())

    def expect(self, expected):
        line = self.stream.readline(65536).decode().strip()
        fields = line.split()
        if not fields:
            raise EOFError(f"expected {expected}, got no Sonic reply")
        if fields[0] != expected:
            raise RuntimeError(f"expected {expected}, received {line[:300]}")
        return fields[1:]

    def command(self, method, expected):
        self.send(method)
        return self.expect(expected)

    def event(self, command, event_type):
        (token,) = self.command(command, "PENDING")
        header = self.expect("EVENT")
        if header[:2] != [event_type, token]:
            raise RuntimeError(f"unexpected Sonic event: {header[:2]}")
        return header[2:]


@contextmanager
def channel(mode):
    client = Channel(mode)
    try:
        yield client
    finally:
        client.close()


def ready(server):
    if not server.alive():
        raise RuntimeError("Sonic exited before readiness")
    try:
        with channel("search") as client:
            client.command("PING", "PONG")
        return True
    except (OSError, EOFError):
        return False


def create():
    pass  # Collections and buckets are created by the first PUSH.


def encode_text(text):
    # Sonic's Channel uses quotes with backslash escaping. The kit text is ASCII.
    if "\r" in text or "\n" in text:
        raise ValueError("newline in Sonic input")
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def push_command(row, mode):
    return (f"PUSH {COLLECTION} {bucket(mode, row['base'])} {oid(row['id'])} "
            f"{encode_text(row['text'])} LANG(none)")


def pipeline(client, commands, expected):
    client.send("\r\n".join(commands))
    return [client.expect(expected) for _ in commands]


def ingest(rows, mode):
    with channel("ingest") as client:
        for batch in batches(rows, 256):
            pipeline(client, [push_command(row, mode) for row in batch], "OK")


def verify_count(mode, expected):
    buckets = ("all",) if mode == "all" else tuple(bucket(mode, base) for base in range(20))
    with channel("ingest") as client:
        counts = [int(client.command(f"COUNTB {COLLECTION} {b}", "RESULT")[0]) for b in buckets]
    if sum(counts) != expected:
        raise RuntimeError(f"indexed {sum(counts)}/{expected} passages (bucket counts {counts})")


def settle():
    purge_probe()


def search(query, mode, limit=TOP, offset=0):
    if not hasattr(LOCAL, "search"):
        LOCAL.search = Channel("search")
    client = LOCAL.search
    try:
        buckets = ["all"] if mode == "all" else [bucket(mode, base) for base in sorted(set(query["bases"]))]
        hits = []
        for b in buckets:
            command = (f"QUERY {COLLECTION} {b} {encode_text(query['text'])} "
                       f"LIMIT({limit}) OFFSET({offset}) LANG(none)")
            hits.append([un_oid(value) for value in client.event(command, "QUERY")])
        if len(hits) == 1:
            return hits[0]
        # Scores are absent from the wire format. Interleave bucket rank lists to top 150.
        return list(itertools.islice((item for row in itertools.zip_longest(*hits)
                                      for item in row if item is not None), limit))
    except Exception:
        client.close()
        del LOCAL.search
        raise


def mark_restart():
    if hasattr(LOCAL, "search"):
        LOCAL.search.close()
        del LOCAL.search


def object_counts(rows, mode):
    with channel("ingest") as client:
        for batch in batches(iter(rows), 256):
            commands = [f"COUNTO {COLLECTION} {bucket(mode, row['base'])} {oid(row['id'])}" for row in batch]
            for row, result in zip(batch, pipeline(client, commands, "RESULT")):
                yield row, int(result[0])


def objects_present(rows, mode):
    return {row["id"] for row, terms in object_counts(rows, mode) if terms > 0}


def delete(rows, mode):
    with channel("ingest") as client:
        for batch in batches(iter(rows), 32):
            commands = [f"FLUSHO {COLLECTION} {bucket(mode, row['base'])} {oid(row['id'])}" for row in batch]
            pipeline(client, commands, "RESULT")


def dictionary(row, mode):
    marker = f"marker{row['file']:06d}"
    with channel("search") as client:
        words = client.event(f'SUGGEST {COLLECTION} {bucket(mode, row["base"])} "{marker}" LIMIT(20)',
                             "SUGGEST")
    return {"marker": marker, "present_in_suggestions": marker in words}


def purge_probe():
    commands = ["TRIGGER flush", f"TRIGGER compact {COLLECTION}", "TRIGGER consolidate"]
    durations = {}
    with channel("control") as client:
        for command in commands:
            start = time.perf_counter()
            client.command(command, "OK")
            durations[command] = round(time.perf_counter() - start, 3)
    return {"commands_s": durations}


@contextmanager
def interrupted_insert(rows, mode):
    with channel("ingest") as client:
        # Leave a command unfinished and verify a preceding write on a separate channel.
        commands = [push_command(row, mode) for row in rows[:8]]
        data = ("\r\n".join(commands) + "\r\n" + push_command(rows[8], mode)[:40]).encode()
        client.socket.sendall(data)
        wait_until(lambda: objects_present(rows[:1], mode), timeout=30)
        yield {"bytes_sent": len(data), "complete_commands_sent": len(commands),
               "passage_visible_before_kill": rows[0]["id"]}


def probe(root, logs):
    server = Container(__import__(__name__), root, logs)
    result = {}
    try:
        server.start()
        wait_until(lambda: ready(server), timeout=300)
        rows = [
            {"id": 0, "file": 0, "base": 0, "text": "alder birch cedar"},
            {"id": 1, "file": 1, "base": 0, "text": "alder cedar birch"},
            {"id": 2, "file": 2, "base": 0, "text": "birch"},
            {"id": 3, "file": 3, "base": 0, "text": "alder alder alder alder"},
            {"id": 4, "file": 4, "base": 0, "text": "alder"},
            {"id": 5, "file": 5, "base": 0, "text": "po-123456"},
            {"id": 6, "file": 6, "base": 0, "text": "po 123456"},
        ]
        ingest(iter(rows), "all")
        result["term_order_and_middle_term_only"] = search({"text": "alder birch cedar"}, "all")
        result["single_term_frequency_and_ingestion_ties"] = search({"text": "alder"}, "all")
        result["hyphenated_code"] = search({"text": "po-123456"}, "all")

        # A common term beyond the candidate cap and an otherwise matchable rare term.
        common = [{"id": i, "base": 0, "text": "populous"} for i in range(10, 1060)]
        rare = {"id": 1060, "base": 0, "text": "scarcity"}
        many = {"id": 1061, "base": 0, "file": 999991}
        def word(i):
            return "token" + "".join("abcdefghijklmnop"[(i >> shift) & 15] for shift in (8, 4, 0))

        # One existing object, 1024 distinct pushed terms in valid frame sizes.
        chunks = [{**many, "text": " ".join(word(i) for i in range(start, start+256))}
                  for start in range(0, 1024, 256)]
        delete_fixture = {"id": 1062, "file": 999992, "base": 0, "text": "marker999992"}
        long_word = "a" * 45
        lengthy = {"id": 1063, "base": 0, "text": long_word}
        flusho_fixture = {"id": 1064, "file": 999993, "base": 0, "text": "marker999993"}
        ingest(iter([*common, rare, *chunks, delete_fixture, lengthy, flusho_fixture]), "all")
        settle()
        result.update(
            one_word_objects_ingested=len(common),
            page_before_candidate_cap=search({"text": "populous"}, "all", offset=950),
            page_after_candidate_cap=search({"text": "populous"}, "all", offset=1000),
            rare_in_common_first=rare["id"] in search({"text": "populous scarcity"}, "all"),
            rare_in_rare_first=rare["id"] in search({"text": "scarcity populous"}, "all"),
            distinct_terms_counted=next(object_counts([many], "all"))[1],
            last_term_search=search({"text": word(1023)}, "all"),
            long_word_exact=search({"text": long_word}, "all"),
            flusho_dictionary_probe_before=dictionary(flusho_fixture, "all"),
            pop_dictionary_probe_before=dictionary(delete_fixture, "all"),
        )
        delete([flusho_fixture], "all")
        result["flusho_term_hidden"] = not search({"text": "marker999993"}, "all")
        with channel("ingest") as client:
            client.command(f'POP {COLLECTION} all {oid(delete_fixture["id"])} "marker999992" LANG(none)', "RESULT")
        result["pop_term_hidden"] = not search({"text": "marker999992"}, "all")
        result["pop_before_consolidate"] = dictionary(delete_fixture, "all")
        settle()
        result["pop_after_consolidate"] = dictionary(delete_fixture, "all")
        server.finish("keyword-probe-before-restart")
        server.start()
        wait_until(lambda: ready(server), timeout=300)
        result["pop_after_restart"] = dictionary(delete_fixture, "all")
        result["flusho_after_restart"] = dictionary(flusho_fixture, "all")
        return result
    finally:
        server.finish("keyword-probe")


def vectors(suite):
    suite.set("vectors", None, "Sonic has no vector storage or vector-search API.")
