"""Shared helpers for the end-to-end benchmark. Nothing here prints document text: the logs of
this repository are public, so only counts and aggregate scores may be printed."""
import hashlib
import json
import os
import random
import re
import time
import unicodedata

DATA = os.environ.get("E2E_DATA", os.path.expanduser("~/e2e-data"))
OUT = os.environ.get("E2E_OUT", os.path.expanduser("~/e2e-out"))
MODE = os.environ.get("E2E_MODE", "probe")
UA = {"User-Agent": "e2e-doc-benchmark/1.0 (document parsing evaluation)"}


def probe():
    return MODE != "full"


def n(full, small):
    return small if probe() else full


def h(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def set_dir(name):
    return os.path.join(DATA, name)


def jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def dump(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def log(*a):
    print(*a, flush=True)


def http_get(url, dest=None, delay=0.0, tries=5, timeout=300, min_bytes=1):
    import requests
    for k in range(tries):
        if delay:
            time.sleep(delay)
        try:
            r = requests.get(url, headers=UA, timeout=timeout, stream=dest is not None)
            if r.status_code == 200:
                if dest is None:
                    return r
                tmp = dest + ".part"
                os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
                with open(tmp, "wb") as f:
                    for ch in r.iter_content(1 << 20):
                        f.write(ch)
                if os.path.getsize(tmp) < min_bytes:
                    os.remove(tmp)
                    return None
                os.replace(tmp, dest)
                return dest
            if r.status_code in (403, 404, 410):
                return None
        except Exception:
            pass
        time.sleep(3 * (k + 1))
    return None


def is_pdf(path):
    try:
        with open(path, "rb") as f:
            return f.read(1024).lstrip().startswith(b"%PDF")
    except OSError:
        return False


def pdf_pages(path):
    try:
        import pypdfium2 as pdfium
        d = pdfium.PdfDocument(path)
        try:
            return len(d)
        finally:
            d.close()
    except Exception:
        return 0


LIG = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "‐": "-", "‑": "-"}


def norm_text(s):
    s = unicodedata.normalize("NFKC", s or "")
    for a, b in LIG.items():
        s = s.replace(a, b)
    return s


def tokens(s):
    s = norm_text(s).lower()
    s = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", s)
    return re.findall(r"[^\W_]+", s)


def ngrams(toks, k):
    return {tuple(toks[i:i + k]) for i in range(len(toks) - k + 1)}


class Shown:
    """The tokens of a text an agent received, for evidence containment checks."""

    def __init__(self, text):
        self.toks = tokens(text)
        self.joined = " " + " ".join(self.toks) + " "
        self.grams = {k: ngrams(self.toks, k) for k in (3, 4)}

    def contains(self, evidence, threshold=0.7):
        ev = tokens(evidence)
        if not ev:
            return None
        if len(ev) < 6:
            return (" " + " ".join(ev) + " ") in self.joined
        k = 3 if len(ev) < 12 else 4
        g = ngrams(ev, k)
        hit = sum(1 for x in g if x in self.grams[k])
        return hit / max(1, len(g)) >= threshold


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def boot_mean(values, B=2000, seed=7):
    v = [x for x in values if x is not None]
    if not v:
        return None, None, None
    rng = random.Random(seed)
    m = sum(v) / len(v)
    reps = []
    for _ in range(B):
        s = [v[rng.randrange(len(v))] for _ in range(len(v))]
        reps.append(sum(s) / len(s))
    reps.sort()
    return m, reps[int(0.025 * B)], reps[int(0.975 * B) - 1]


def paired(a, b, B=2000, seed=11):
    """Paired bootstrap of mean(b - a) over items present in both (dicts id -> value)."""
    ids = sorted(k for k in a if k in b and a[k] is not None and b[k] is not None)
    if not ids:
        return None
    d = [b[k] - a[k] for k in ids]
    m, lo, hi = boot_mean(d, B, seed)
    rng = random.Random(seed + 1)
    nonpos = 0
    for _ in range(B):
        s = [d[rng.randrange(len(d))] for _ in range(len(d))]
        if (sum(s) / len(s) <= 0) == (m > 0):
            nonpos += 1
    p = min(1.0, 2 * nonpos / B) if m != 0 else 1.0
    return dict(n=len(ids), a=sum(a[k] for k in ids) / len(ids), b=sum(b[k] for k in ids) / len(ids), diff=m, lo=lo, hi=hi, p=p)


def fmt(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def ci(m, lo, hi, nd=3):
    if m is None:
        return "–"
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def summary_out(text):
    print(text, flush=True)
    p = os.environ.get("GITHUB_STEP_SUMMARY")
    if p:
        with open(p, "a", encoding="utf-8") as f:
            f.write(text + "\n")
