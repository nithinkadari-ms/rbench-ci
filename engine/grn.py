"""Small ctypes binding: one grn_ctx per thread on one database, commands through grn_ctx_send."""
import ctypes as C, json, os, threading
L = C.CDLL(os.environ.get("LIBGROONGA", "libgroonga.so.0"))
L.grn_ctx_open.restype = C.c_void_p; L.grn_ctx_open.argtypes = [C.c_int]
L.grn_db_open.restype = C.c_void_p; L.grn_db_open.argtypes = [C.c_void_p, C.c_char_p]
L.grn_db_create.restype = C.c_void_p; L.grn_db_create.argtypes = [C.c_void_p, C.c_char_p, C.c_void_p]
L.grn_ctx_use.argtypes = [C.c_void_p, C.c_void_p]
L.grn_ctx_send.argtypes = [C.c_void_p, C.c_char_p, C.c_uint, C.c_int]
L.grn_ctx_recv.argtypes = [C.c_void_p, C.POINTER(C.POINTER(C.c_char)), C.POINTER(C.c_uint), C.POINTER(C.c_int)]
L.grn_ctx_set_wal_role.argtypes = [C.c_void_p, C.c_int]
L.grn_default_logger_set_path.argtypes = [C.c_char_p]
L.grn_get_version.restype = C.c_char_p
class DB:
    def __init__(self, path, create=False, wal=0):
        L.grn_default_logger_set_path((path + ".log").encode()); assert L.grn_init() == 0
        self.wal = wal; self.local = threading.local(); self.db = None
        ctx = self.ctx()
        self.db = (L.grn_db_create(ctx, path.encode(), None) if create else L.grn_db_open(ctx, path.encode()))
        assert self.db, "database did not open"
    def ctx(self):
        c = getattr(self.local, "ctx", None)
        if c is None:
            c = L.grn_ctx_open(0); L.grn_ctx_set_wal_role(c, self.wal)
            if self.db: assert L.grn_ctx_use(c, self.db) == 0
            self.local.ctx = c
        return c
    def send(self, line, more=False):
        c = self.ctx(); b = line.encode(); L.grn_ctx_send(c, b, len(b), 1 if more else 0)
        failed = C.cast(c, C.POINTER(C.c_int))[0]
        p = C.POINTER(C.c_char)(); n = C.c_uint(); f = C.c_int(); rc = L.grn_ctx_recv(c, C.byref(p), C.byref(n), C.byref(f))
        body = C.string_at(p, n.value).decode("utf8", "replace") if n.value else ""
        return failed or rc, body
    def cmd(self, line, ok=True):
        rc, body = self.send(line)
        if ok and rc: raise RuntimeError(f"rc {rc}: {line[:200]} -> {body[:300]}")
        return json.loads(body) if body and body[0] in "[{tf0123456789" else body
    def load(self, table, rows):
        self.send(f"load --table {table}", True); self.send("[", True); last = None
        for r in rows:
            if last: self.send(last + ",", True)
            last = json.dumps(r, separators=(",", ":"))
        self.send(last, True); rc, body = self.send("]")
        if rc: raise RuntimeError(f"load rc {rc} {body[:300]}")
        return body
