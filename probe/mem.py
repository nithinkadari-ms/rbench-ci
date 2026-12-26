"""Peak memory of the parse worker, by process and step. Prints sizes, times, step names and
function names only: files by number (a public fixture by its name), never their text.

usage: mem.py MODE --worker W --lib DIR --src SRC --models M --renderers R [--set DIR] [--files DIR ...]
"""
import argparse, hashlib, json, os, re, signal, struct, subprocess, sys, tempfile, threading, time, tomllib, uuid
from pathlib import Path

MB = 1 << 20
STOP = 12 << 30  # a worker over this is stopped: the machine has 16 GiB
HZ = os.sysconf("SC_CLK_TCK")


def status(pid):
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    out = {}
    for line in text.splitlines():
        k, _, v = line.partition(":")
        if k in ("VmRSS", "VmHWM", "RssAnon"):
            out[k] = int(v.split()[0]) * 1024
    return out if "VmRSS" in out else None


def label(pid):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return "?"
    exe = os.path.basename(args[0].decode(errors="replace"))
    flag = next((a.decode() for a in args[1:2] if a.startswith(b"--")), "")
    return (exe + " " + flag).strip()


def tree(root):
    kids = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                stat = Path(f"/proc/{entry}/stat").read_text()
            except OSError:
                continue
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
            kids.setdefault(ppid, []).append(int(entry))
    out, todo = [], [root]
    while todo:
        pid = todo.pop()
        out.append(pid)
        todo += kids.get(pid, [])
    return out


NAME = re.compile(r"^#\d+\s+(?:0x[0-9a-f]+ in )?(.+?) \(")
KEEP = re.compile(r"docling|contextual|deckcraft|wordcraft|image::|image_|resize|jpeg|png|zune|onnx|Ort|ort::|lopdf|resvg|usvg|tiny_skia|cosmic|fontdb|serde_json|flate|pdf|tiktoken|zip")


def stacks(pid):
    try:
        got = subprocess.run(["sudo", "gdb", "-nx", "-batch", "-p", str(pid), "-ex", "thread apply all bt 60"],
                             capture_output=True, text=True, timeout=90, errors="replace").stdout
    except subprocess.TimeoutExpired:
        return ["(gdb timed out)"]
    out = []
    for block in re.split(r"\nThread ", got)[1:]:
        names = []
        for line in block.splitlines():
            m = NAME.match(line)
            if m:
                n = re.sub(r"::h[0-9a-f]{16}$", "", m.group(1))
                n = re.sub(r"<.*>", "<>", n) if len(n) > 140 else n
                names.append(n[:110])
        keep = [n for n in names if KEEP.search(n)]
        if keep:
            out.append(f"top {names[0]} | " + " < ".join(keep[:14]))
    return out[:6]


class Sampler(threading.Thread):
    """Samples the summed resident memory of a process tree (the engine's own measure: VmRSS)."""

    def __init__(self, root, trace=0, watch=lambda label: True):
        super().__init__(daemon=True)
        self.root, self.trace, self.watch = root, trace, watch
        self.stop = self.killed = False
        self.reset()

    def reset(self):
        self.t0, self.peak, self.at, self.parts, self.each, self.line = time.time(), 0, 0.0, {}, {}, []
        self.next = self.trace

    def run(self):
        pids, seen, names = [self.root], 0.0, {}
        while not self.stop:
            now = time.time()
            if now - seen > 0.03:
                pids, seen = tree(self.root), now
            parts = {}
            for pid in pids:
                s = status(pid)
                if s:
                    if names.get(pid, "?") == "?" or now - names.get((pid, "t"), 0) < 0.2:
                        names[pid] = label(pid)
                        names.setdefault((pid, "t"), now)
                    if not self.watch(names[pid]):
                        continue
                    key = f"{names[pid]}#{pid}"
                    parts[key] = s["VmRSS"]
                    self.each[key] = max(self.each.get(key, 0), s["VmRSS"], s["VmHWM"])
            total = sum(parts.values())
            if total > self.peak:
                self.peak, self.at, self.parts = total, now - self.t0, parts
            if not self.line or now - self.t0 - self.line[-1][0] >= 0.5:
                self.line.append((round(now - self.t0, 1), total // MB))
            if total > STOP and not self.killed and self.root != os.getpid():
                self.killed = True
                os.killpg(self.root, signal.SIGKILL)
            if self.next and total >= self.next and parts:
                big = max(parts, key=parts.get)
                print(f"    at {total // MB} MiB, {now - self.t0:.1f} s, largest {big.split('#')[0]} {parts[big] // MB} MiB", flush=True)
                for s in stacks(int(big.split("#")[1])):
                    print("      " + s, flush=True)
                self.next = total + self.trace
            time.sleep(0.004)


def docling_env(cfg, models, lib, job_dir):
    p, l = cfg["parser"], cfg["limits"]
    cpus = len(os.sched_getaffinity(0))
    flag = lambda on: "1" if on else "0"
    env = {
        "DOCLING_RS_MODELS_DIR": models, "DOCLING_RS_FP32": "0", "DOCLING_RS_NO_ARENA": flag(not p["onnx_cpu_arena"]),
        "DOCLING_RS_FONT_DIRS": models + "/fonts", "DOCLING_RS_SYSTEM_FONTS": flag(p["system_fonts"]),
        "DOCLING_OCR_REC_ONNX": f"{models}/{p['ocr_rec_model']}", "DOCLING_OCR_DICT": f"{models}/{p['ocr_dict']}",
        "DOCLING_RS_PDF_WORKERS": str(p["page_workers"]), "DOCLING_RS_PDF_INTRA": str(min(p["intra_threads"], cpus)),
        "DOCLING_RS_TF_INTRA": str(min(p["table_intra_threads"], cpus)), "DOCLING_RS_OCR_SESSIONS": str(p["ocr_sessions"]),
        "DOCLING_RS_OCR_ENGINE": p["ocr_engine"], "DOCLING_RS_OCR_LANG": p["ocr_lang"],
        "DOCLING_RS_MAX_XML_DEPTH": str(l["max_xml_depth"]), "DOCLING_RS_MAX_TABLE_CELLS": str(l["max_table_cells"]),
        "DOCLING_RS_SHEET_MAX_CELLS": str(l["max_table_cells"]), "DOCLING_RS_MAX_IMAGE_PIXELS": str(int(l["max_image_pixels"] ** 0.5)),
        "DOCLING_RS_ZIP_MAX_ENTRIES": str(l["max_zip_entries"]), "DOCLING_RS_ZIP_MAX_TOTAL_MB": str(-(-l["max_decompressed_bytes"] // MB)),
        "CONTEXTUAL_JOB_DIR": job_dir, "LD_LIBRARY_PATH": lib,
    }
    for k in ("PATH", "LANG", "LC_ALL", "TMPDIR"):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def config(args, over=()):
    cfg = tomllib.loads((Path(args.src) / "contextual.example.toml").read_text(encoding="utf-8"))
    cfg["parser"]["models_dir"] = args.models
    cfg["limits"]["parse_timeout_secs"] = 3600
    cfg["render"]["docx_renderer"] = args.renderers + "/wordcraft-cli"
    cfg["render"]["pptx_renderer"] = args.renderers + "/deckcraft-cli"
    for key, value in over:
        section = cfg
        *path, last = key.split(".")
        for part in path:
            section = section[part]
        assert last in section, key
        section[last] = value
    return cfg


def job(path, cfg):
    return json.dumps({"path": str(path), "file": str(uuid.UUID(int=7)), "version": 1, "name": Path(path).name, "config": cfg}).encode()


class Worker:
    """A warm worker (`--serve`), driven as the pool drives one, with no memory limit."""

    def __init__(self, args, cfg, trace=0, build="new"):
        self.cfg, self.dir = cfg, tempfile.TemporaryDirectory()
        worker, lib = args.builds[build]
        self.p = subprocess.Popen([worker, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  env=docling_env(cfg, args.models, lib, self.dir.name), start_new_session=True)
        self.s = Sampler(self.p.pid, trace)
        self.s.start()

    def parse(self, path):
        self.s.reset()
        started = time.time()
        body = job(path, self.cfg)
        self.p.stdin.write(struct.pack("<Q", len(body)) + body)
        self.p.stdin.flush()
        head = self.p.stdout.read(8)
        if len(head) < 8:
            code = self.p.wait()
            kind = f"stopped by the probe at {STOP >> 30} GiB" if self.s.killed else f"ended ({code})"
            return {"kind": kind, "secs": time.time() - started, "after": 0, "sha": "-", "bytes": 0}
        data = self.p.stdout.read(struct.unpack("<Q", head)[0])
        out = json.loads(data)["output"]
        after = sum((status(pid) or {}).get("VmRSS", 0) for pid in tree(self.p.pid))
        kind = next(iter(out)) if isinstance(out, dict) else "?"
        # The document as replied; the readers' own timing is not in it.
        told = [x for x in (out.get("document") or {}).get("warnings", []) if x.startswith("picture OCR:")]
        sha = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()[:16]
        return {"kind": kind, "secs": time.time() - started, "after": after, "sha": sha, "bytes": len(data), "notes": f" [{len(told)} pictures with rows unread]" if told else ""}

    def close(self):
        self.s.stop = True
        self.s.join()
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            self.p.wait(20)
        except subprocess.TimeoutExpired:
            self.p.kill()


def compare(args, name, path, builds=("base", "new")):
    """The file read by each build in a fresh worker: peak, time, and whether the reply is the
    base build's, byte for byte."""
    got = []
    for build in builds:
        w = Worker(args, config(args), build=build)
        got.append((build, w, w.parse(path)))
        w.close()
    first = got[0][2]
    cells = []
    for build, w, r in got:
        note = "" if build == builds[0] else (" same" if r["sha"] == first["sha"] else " DIFFERENT")
        kind = "" if r["kind"] == "status" else " " + r["kind"]
        cells.append(f"{build} {w.s.peak // MB} MiB {r['secs']:.1f} s {r['bytes']} b{kind}{r.get('notes', '')}{note}")
    print(name + "\t" + "\t".join(cells), flush=True)


def pptx(path, pictures):
    from pptx import Presentation
    from pptx.util import Inches
    deck = Presentation()
    for n, picture in enumerate(pictures, 1):
        slide = deck.slides.add_slide(deck.slide_layouts[5])
        slide.shapes.title.text = f"Slide {n} of the made up deck"
        slide.shapes.add_picture(str(picture), Inches(1), Inches(2), Inches(7))
    deck.save(path)
    return path


def docx(path, pictures):
    from docx import Document
    from docx.shared import Inches
    text = Document()
    for n, picture in enumerate(pictures, 1):
        text.add_paragraph(f"Paragraph {n} of the made up report.")
        text.add_picture(str(picture), Inches(6))
    text.save(path)
    return path


def photos(folder, count, width, height):
    """Made up photos: soft noise at several sizes, no two alike, no text."""
    import numpy as np
    from PIL import Image
    out = []
    for n in range(count):
        rng = np.random.default_rng(n)
        total = np.zeros((height, width, 3), np.float32)
        for size, weight in ((6, 0.5), (24, 0.25), (96, 0.15), (384, 0.1)):
            small = rng.integers(0, 256, (size * 3 // 4, size, 3), dtype=np.uint8)
            total += weight * np.asarray(Image.fromarray(small).resize((width, height), Image.BICUBIC), np.float32)
        out.append(Path(folder) / f"photo{n}.jpg")
        Image.fromarray(total.clip(0, 255).astype(np.uint8)).save(out[-1], quality=90)
    return out


def made(args, folder):
    """Decks of one hard picture each."""
    from PIL import Image, ImageDraw
    folder = Path(folder)
    fixtures = Path(args.worker2_src) / "crates/contextual-worker/tests/fixtures"
    table = Image.open(fixtures / "pictures/wide_table.png").convert("RGB")
    mixed = table.copy()
    draw = ImageDraw.Draw(mixed)
    for row in range(12):
        draw.rectangle((0, 40 + row * 48, 7999, 41 + row * 48), fill="black")
    ruled = Image.new("RGB", (800, 600), "white")
    draw = ImageDraw.Draw(ruled)
    for y in range(18, 600, 20):
        draw.rectangle((0, y, 799, y + 1), fill="black")
    margins = Image.new("RGB", (800, 280), "white")
    draw = ImageDraw.Draw(margins)
    for y in range(18, 270, 20):
        draw.rectangle((40, y, 759, y + 1), fill="black")
    out = []
    for name, picture in (("wide_table", table), ("table_and_rules", mixed), ("ruled", ruled), ("ruled_with_margins", margins)):
        picture.save(folder / f"{name}.png")
        out.append((name + ".pptx", pptx(folder / f"{name}.pptx", [folder / f"{name}.png"])))
    return out


def show(name, w, r, parts=True):
    s = w.s
    print(f"{name}\tpeak {s.peak // MB} MiB at {s.at:.1f} s of {r['secs']:.1f} s\tafter {r['after'] // MB} MiB\t{r['kind']} {r['bytes']} bytes sha {r['sha']}", flush=True)
    if parts:
        short = lambda d: ", ".join(f"{k.split('#')[0]} {v // MB}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]) if v // MB > 5)
        print("    at the peak: " + short(s.parts))
        print("    own peaks:   " + short(s.each))


def decks(args):
    sys.path.insert(0, str(Path(args.eval) / "eval/evidence"))
    import common as E
    root = Path(args.set)
    chats, questions, _, _ = E.select_questions(root)
    _, shard_of = E.shard_plan(chats, questions, 8)
    order = []
    for k in range(8):
        for chat in sorted(c for c in shard_of if shard_of[c] == k):
            for f in chats[chat]["files"]:
                if f["name"].lower().endswith((".pptx", ".pptm")):
                    order.append((k, root / f["path"]))
    return order


def without(path, folder):
    """Copies of the deck, each with one picture made 8 x 8 pixels, then with all of them."""
    import io, zipfile
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    z = zipfile.ZipFile(path)
    media = sorted(i.filename for i in z.infolist() if "/media/" in i.filename)
    for n, small in enumerate([[m] for m in media] + [media], 1):
        out = Path(folder) / f"variant{n}.pptx"
        sizes = []
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as new:
            for i in z.infolist():
                data = z.read(i)
                if i.filename in small:
                    try:
                        im = Image.open(io.BytesIO(data))
                        sizes.append(f"{im.format} {im.mode} {im.width}x{im.height}")
                        tiny = io.BytesIO()
                        im.resize((8, 8)).save(tiny, im.format)
                        data = tiny.getvalue()
                    except Exception as error:
                        sizes.append(type(error).__name__)
                new.writestr(i.filename, data)
        yield (f"picture {n} small ({sizes[0]})" if len(small) == 1 else "all pictures small"), out


def pool(args, order, at, names):
    """The engine's own pool and limit: the shard's decks up to the target, as uploads."""
    import contextual
    cfg = os.environ["PROBE_CONFIG"]
    harness = contextual.Harness(args.worker2 or args.worker, cfg)
    harness.migrate()
    s = Sampler(os.getpid(), watch=lambda name: "--" in name or "cli" in name)
    s.start()
    first = next(i for i, (k, _) in enumerate(order) if k == order[at][0])
    for _, path in order[first : at + 1]:
        s.reset()
        started = time.time()
        try:
            info = harness.ingest("probe-" + uuid.uuid4().hex, str(path), path.name)
        except Exception as error:
            info = {"status": type(error).__name__, "failure": str(error)}
        why = re.search(r"exceeded the memory limit: \d+ MiB used, limit \d+ MiB", str(info.get("failure") or info.get("error") or ""))
        print(f"{names[path]}\t{info.get('status')}\t{why.group(0) if why else ''}\t{time.time() - started:.1f} s", flush=True)
        for key, v in sorted(s.each.items(), key=lambda kv: int(kv[0].split("#")[1])):
            if v > 20 * MB:
                print(f"    process {key}: own peak {v // MB} MiB")
        print("    timeline: " + " ".join(f"{t}:{m}" for t, m in s.line[:240]), flush=True)
    s.stop = True


VARIANTS = [
    ("default", []),
    ("no renderer", [("render.pptx_renderer", "")]),
    ("no picture OCR", [("parser.picture_ocr", False)]),
    ("no picture OCR, no renderer", [("parser.picture_ocr", False), ("render.pptx_renderer", "")]),
    ("ocr_scale 0 (docling's own)", [("parser.ocr_scale", 0.0)]),
    ("one OCR session", [("parser.ocr_sessions", 1)]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    for a in ("worker", "lib", "src", "models", "renderers"):
        ap.add_argument("--" + a, required=True)
    ap.add_argument("--set")
    ap.add_argument("--eval")
    ap.add_argument("--target", default="")
    ap.add_argument("--worker2", default="")
    ap.add_argument("--lib2", default="")
    ap.add_argument("--worker3", default="")
    ap.add_argument("--lib3", default="")
    ap.add_argument("--worker2_src", default="")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--files", nargs="*", default=[])
    args = ap.parse_args()
    args.builds = {"base": (args.worker, args.lib), "prev": (args.worker3, args.lib3), "new": (args.worker2, args.lib2)}
    part, parts = (int(x) for x in args.part.split("/"))
    if args.mode in ("target", "pictures", "decks", "pool", "repeat"):
        order = decks(args)
        names = {}
        for i, (k, path) in enumerate(order, 1):
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            names[path] = f"deck {i:02} (shard {k}, {sha[:8]}, {path.stat().st_size // 1024} KiB)"
            if sha.startswith(args.target) and args.target:
                target, at = path, i - 1
    if args.mode == "target":
        compare(args, names[target], target)
        print("-- the new build: the shard's decks, then the target three times, in one warm worker", flush=True)
        w = Worker(args, config(args), build="new")
        first = next(i for i, (k, _) in enumerate(order) if k == order[at][0])
        for path in [p for _, p in order[first : at + 1]] + [target, target]:
            show(names[path], w, w.parse(path), False)
        w.close()
        print("-- the new build, each in a fresh worker: two lanes three times, then one lane", flush=True)
        for sessions in (2, 2, 2, 1, 1):
            w = Worker(args, config(args, [("parser.ocr_sessions", sessions)]), build="new")
            show(f"{sessions} lanes", w, w.parse(target), False)
            print("    timeline: " + " ".join(f"{t}:{m}" for t, m in w.s.line[:240]), flush=True)
            show(f"{sessions} lanes, again", w, w.parse(target), False)
            w.close()
        with tempfile.TemporaryDirectory() as folder:
            for name, path in made(args, folder):
                compare(args, name, path)
    elif args.mode == "photos":
        with tempfile.TemporaryDirectory() as folder:
            pictures = photos(folder, 24, 4000, 3000)
            compare(args, "photos.pptx, 24 photos 4000 x 3000", pptx(Path(folder) / "photos.pptx", pictures))
            compare(args, "photos.docx, 24 photos 4000 x 3000", docx(Path(folder) / "photos.docx", pictures))
    elif args.mode == "decks":
        for _, path in order[part::parts]:
            compare(args, names[path], path)
    elif args.mode == "pool":
        pool(args, order, at, names)
    else:
        files = [(n, Path(path).resolve()) for n, path in enumerate(sorted(args.files), 1)]
        for n, path in files[part::parts]:
            # The source repository's own fixtures by number, the public corpus files by name.
            own = path.is_relative_to(Path(args.src).resolve())
            compare(args, f"fixture {n}{path.suffix}" if own else path.name, path, ("base", "new"))


main()
