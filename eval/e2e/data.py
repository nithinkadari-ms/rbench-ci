"""Download and select the benchmark data for one set into $E2E_DATA/<set>/.

usage: python -I data.py <set>
Writes <set>/manifest.jsonl (one line per input file: id, path, format, pages, meta) and the
set's gold files. E2E_MODE=probe takes a handful of files per set. Nothing is committed or
uploaded unencrypted; research-only sets (OmniDocBench, DUDE answers aside) are used for
internal measurement only. Prints counts only."""
import collections
import glob
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ODB_REPO = "opendatalab/OmniDocBench"
ODB_MAIN = "aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec"
ODB_V10 = "f5f559bddf50e36f7f9899d842d0006f13ce8afc"
KDD = "marijanic/table-extraction-scientific-datasets"
CRACKED = "https://huggingface.co/datasets/volkthienpreecha/crackedpdfs/resolve/02d7e0be03b09d6a29c7e4d388440bc1f5a4907b/"
HRDOC_ZIP = "https://media.githubusercontent.com/media/microsoft/CompHRDoc/main/CompHRDoc.zip"
PMC = "https://pmc-oa-opendata.s3.amazonaws.com/"
QASPER_TEST = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz"
TAT = "https://huggingface.co/datasets/next-tat/TAT-DQA/resolve/main/"
DUDE_ANN = "https://zenodo.org/records/7763635/files/2023-03-23_DUDE_gt_test_PUBLIC.json?download=1"
DUDE_TAR = "https://huggingface.co/datasets/jordyvl/DUDE_loader/resolve/main/data/DUDE_train-val-test_binaries.tar.gz"
LDU = "https://huggingface.co/datasets/dengchao/LongDocURL/resolve/main/"
WIKITABLE = "https://raw.githubusercontent.com/ppasupat/WikiTableQuestions/v1.0.2/"
TABLEBENCH = "https://huggingface.co/datasets/Multilingual-Multimodal-NLP/TableBench/resolve/main/TableBench.jsonl"
FINQA = "https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/test.json"
MMLONG = "https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/main/data/"
VIDORE = ["vidore_v3_hr", "vidore_v3_finance_en", "vidore_v3_industrial", "vidore_v3_pharmaceuticals", "vidore_v3_computer_science"]
OCB = "microsoft/OfficeComprehensionBenchmark"
DOCLING_RS = "https://github.com/docling-project/docling.rs.git"


def files_dir(name):
    d = os.path.join(C.set_dir(name), "files")
    os.makedirs(d, exist_ok=True)
    return d


def entry(id_, path, fmt=None, **meta):
    fmt = fmt or os.path.splitext(path)[1].lstrip(".").lower()
    pages = C.pdf_pages(path) if fmt == "pdf" else meta.pop("pages", 1)
    return dict(id=id_, path=path, format=fmt, pages=pages, bytes=os.path.getsize(path), **meta)


def stream_tar(url, want, limit=None, accept=None):
    """Stream a remote .tar.gz and yield (member name, bytes) for wanted members."""
    import requests
    got = 0
    with requests.get(url, headers=C.UA, stream=True, timeout=600) as r:
        r.raise_for_status()
        r.raw.decode_content = True
        with tarfile.open(fileobj=r.raw, mode="r|gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                if (want is not None and m.name in want) or (accept is not None and accept(m.name)):
                    yield m.name, tf.extractfile(m).read()
                    got += 1
                    if limit is not None and got >= limit:
                        return


# ---------------------------------------------------------------- OmniDocBench

def odb():
    from huggingface_hub import HfApi, hf_hub_download
    from concurrent.futures import ThreadPoolExecutor
    d = C.set_dir("odb")
    raw = os.path.join(d, "raw")
    gt_path = hf_hub_download(ODB_REPO, "OmniDocBench.json", repo_type="dataset", revision=ODB_MAIN, local_dir=raw)
    gt = C.load(gt_path)
    api = HfApi()
    ori = {os.path.basename(x.path).rsplit(".pdf", 1)[0]: x.path for x in api.list_repo_tree(ODB_REPO, path_in_repo="ori_pdfs", repo_type="dataset", revision=ODB_V10)
           if x.path.endswith(".pdf")}
    pages = []
    for p in gt:
        img = p["page_info"]["image_path"]
        a = p["page_info"]["page_attribute"]
        pages.append(dict(img=img, stem=os.path.splitext(img)[0], source=a.get("data_source"), language=a.get("language")))
    pages.sort(key=lambda x: C.h(x["img"]))
    if C.probe():
        pick, seen = [], set()
        for p in pages:
            if p["stem"] in ori and p["source"] not in seen and p["language"] == "english":
                pick.append(p)
                seen.add(p["source"])
            if len(pick) >= 4:
                break
        pages = pick
    fd = files_dir("odb")
    jobs = []
    for p in pages:
        jobs.append(("images/" + p["img"], ODB_MAIN, "img", p))
        if p["stem"] in ori:
            jobs.append((ori[p["stem"]], ODB_V10, "pdf", p))

    def get(job):
        rp, rev, arm, p = job
        for _ in range(4):
            try:
                path = hf_hub_download(ODB_REPO, rp, repo_type="dataset", revision=rev, local_dir=raw)
                ext = os.path.splitext(rp)[1].lower()
                id_ = arm + "_" + C.h(p["stem"])[:16]
                dst = os.path.join(fd, id_ + ext)
                shutil.copy(path, dst)
                os.remove(path)
                return entry(id_, dst, arm=arm, stem=p["stem"], img=p["img"], source=p["source"], language=p["language"])
            except Exception:
                continue
        return None
    with ThreadPoolExecutor(8) as ex:
        rows = [r for r in ex.map(get, jobs) if r]
    C.write_jsonl(os.path.join(d, "manifest.jsonl"), rows)
    C.dump(gt, os.path.join(d, "gt.json"))
    shutil.rmtree(os.path.join(raw, "images"), ignore_errors=True)
    shutil.rmtree(os.path.join(raw, "ori_pdfs"), ignore_errors=True)
    C.log("odb pages", len(pages), "inputs", len(rows), collections.Counter(r["arm"] for r in rows), "of jobs", len(jobs))


# ---------------------------------------------------------------- tables (ICDAR-2013, Table-BRGM)

def html_cells(html):
    from lxml import html as LH
    try:
        t = LH.fromstring(html)
    except Exception:
        return []
    return [" ".join(c.itertext()).strip() for c in t.iter("td", "th")]


def table_html(html):
    m = re.search(r"<table.*?</table>", html, re.S | re.I)
    return m.group(0) if m else html


def page_words(doc, idx):
    try:
        pg = doc[idx]
        tp = pg.get_textpage()
        s = tp.get_text_range()
        tp.close()
        pg.close()
        return set(C.tokens(s))
    except Exception:
        return set()


def tables():
    import pypdfium2 as pdfium
    from huggingface_hub import hf_hub_download
    d = C.set_dir("tables")
    raw = os.path.join(d, "raw")
    fd = files_dir("tables")
    rows, gold = [], []
    for which, tgz_name, top in (("icdar", "icdar-2013.tar.gz", "icdar"), ("brgm", "table-brgm.tar.gz", "brgm")):
        tgz = hf_hub_download(KDD, tgz_name, repo_type="dataset", local_dir=raw)
        subprocess.check_call(["tar", "-xzf", tgz, "-C", raw, "--wildcards", f"{top}/html/*", f"{top}/pdfs/*"])
        os.remove(tgz)
        root = os.path.join(raw, top)
        pdfs = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(root, "pdfs", "*.pdf"))}
        by = collections.defaultdict(list)
        for hp in sorted(glob.glob(os.path.join(root, "html", "*.html"))):
            stem = os.path.basename(hp)[:-5]
            doc, page, k = stem.rsplit("_", 2)
            if doc in pdfs:
                by[doc].append((int(page), k, open(hp, encoding="utf-8", errors="replace").read()))
        docs = sorted(by, key=C.h)[: C.n(10 ** 6, 2)]
        for doc in docs:
            pdf = pdfium.PdfDocument(pdfs[doc])
            npg = len(pdf)
            found = []
            for page, k, html in by[doc]:
                cells = html_cells(html)
                gt = set(C.tokens(" ".join(cells)))
                best = None
                for idx in dict.fromkeys([page, page - 1]):
                    if 0 <= idx < npg:
                        w = page_words(pdf, idx)
                        ov = len(w & gt) / max(1, len(gt))
                        if best is None or ov > best[0]:
                            best = (ov, idx)
                if best is None or best[0] < 0.3:
                    continue
                found.append((best[1], k, table_html(html)))
            if not found:
                pdf.close()
                continue
            if which == "icdar":
                id_ = "icdar_" + C.h(doc)[:12]
                dst = os.path.join(fd, id_ + ".pdf")
                shutil.copy(pdfs[doc], dst)
                rows.append(entry(id_, dst, set="icdar2013", doc=doc))
                for idx, k, html in found:
                    gold.append(dict(id=id_, set="icdar2013", page=idx + 1, k=k, html=html))
            else:
                for idx in sorted({f[0] for f in found}):
                    id_ = "brgm_" + C.h(doc)[:10] + "_p%d" % (idx + 1)
                    dst = os.path.join(fd, id_ + ".pdf")
                    new = pdfium.PdfDocument.new()
                    new.import_pages(pdf, [idx])
                    new.save(dst)
                    new.close()
                    rows.append(entry(id_, dst, set="brgm", doc=doc, page=idx + 1))
                    for i2, k, html in found:
                        if i2 == idx:
                            gold.append(dict(id=id_, set="brgm", page=1, k=k, html=html))
            pdf.close()
        shutil.rmtree(root, ignore_errors=True)
    C.write_jsonl(os.path.join(d, "manifest.jsonl"), rows)
    C.write_jsonl(os.path.join(d, "gold.jsonl"), gold)
    C.log("tables files", len(rows), "gold tables", len(gold), collections.Counter(g["set"] for g in gold))


# ---------------------------------------------------------------- Comp-HRDoc (held-out documents)

def hrdoc():
    d = C.set_dir("hrdoc")
    fd = files_dir("hrdoc")
    zp = os.path.join(d, "CompHRDoc.zip")
    if not C.http_get(HRDOC_ZIP, zp, min_bytes=10_000_000):
        raise SystemExit("CompHRDoc.zip download failed")
    gold = {}
    with zipfile.ZipFile(zp) as z:
        for nm in z.namelist():
            if "test_eval_toc/" in nm and nm.endswith(".json"):
                gold[os.path.basename(nm)[:-5]] = json.loads(z.read(nm).decode("utf-8"))
    os.remove(zp)
    ids = sorted(gold)
    # Round 4 tuned the heading repair on the first 220 documents of this sorted list: skip them.
    held = ids[220:]
    want = C.n(160, 2)
    rows, gl = [], []
    for did in held:
        if len(rows) >= want:
            break
        id_ = "chrd_" + re.sub(r"[^A-Za-z0-9]", "_", did)
        dst = os.path.join(fd, id_ + ".pdf")
        if C.http_get("https://export.arxiv.org/pdf/" + did, dst, delay=3.5, min_bytes=5000) and C.is_pdf(dst):
            rows.append(entry(id_, dst, arxiv=did))
            heads = [dict(text=x.get("text", ""), parent=x.get("parent_id", -1), relation=x.get("relation", "contain")) for x in gold[did]]
            gl.append(dict(id=id_, heads=heads))
        elif os.path.exists(dst):
            os.remove(dst)
    C.write_jsonl(os.path.join(d, "manifest.jsonl"), rows)
    C.write_jsonl(os.path.join(d, "gold.jsonl"), gl)
    C.log("hrdoc held-out candidates", len(held), "docs", len(rows))


# ---------------------------------------------------------------- PMC (JATS gold: sections and lists)

def jats_root(data):
    from lxml import etree
    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True, recover=True, load_dtd=False)
    r = etree.fromstring(data, parser)
    for el in r.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    return r


def jtext(el):
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip() if el is not None else ""


def jats_sections(r):
    out = []

    def walk(el, parent):
        for sec in el.findall("sec"):
            tt = jtext(sec.find("title"))
            lb = jtext(sec.find("label"))
            if tt:
                out.append(dict(text=(lb + " " + tt).strip(), parent=parent))
                walk(sec, len(out) - 1)
            else:
                walk(sec, parent)
    body = r.find(".//body")
    if body is not None:
        walk(body, -1)
    back = r.find(".//back")
    if back is not None:
        for el in back:
            tag = el.tag if isinstance(el.tag, str) else ""
            if tag == "ack":
                out.append(dict(text=jtext(el.find("title")) or "Acknowledgments", parent=-1))
            elif tag == "ref-list":
                out.append(dict(text=jtext(el.find("title")) or "References", parent=-1))
    return out


def item_text(li):
    parts = []

    def walk(el):
        if el.text:
            parts.append(el.text)
        for ch in el:
            if isinstance(ch.tag, str) and ch.tag != "list":
                walk(ch)
            if ch.tail:
                parts.append(ch.tail)
    walk(li)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def nearest_list(el):
    for a in el.iterancestors():
        if a.tag == "list":
            return a
    return None


def jats_lists(r):
    body = r.find(".//body")
    out = []
    if body is None:
        return out
    skip = {"table-wrap", "fig", "ref-list", "table"}
    tops = [l for l in body.iter("list") if not ({a.tag for a in l.iterancestors()} & (skip | {"list"}))]
    for i, top in enumerate(tops):

        def walk(lst, depth):
            for li in lst.findall("list-item"):
                t = item_text(li)
                if t:
                    out.append(dict(list=i, depth=depth, text=t))
                for sub in li.iter("list"):
                    if nearest_list(sub) is lst:
                        walk(sub, depth + 1)
        walk(top, 1)
    return out


def pmc():
    import requests
    d = C.set_dir("pmc")
    fd = files_dir("pmc")
    ok_lic = {"ccby", "cc0", "ccbysa", "ccbynd"}
    # Round 4 used windows starting at PMC10500000, 11000000, 11500000 and 12000000: use others.
    starts = ["metadata/PMC10750000", "metadata/PMC11250000", "metadata/PMC11750000", "metadata/PMC12250000"]
    want = C.n(160, 2)
    per = want // len(starts) + 1
    rows, gl = [], []
    for st in starts[: C.n(4, 1)]:
        got, token, tried = 0, None, 0
        while got < per and tried < 4000:
            url = PMC + "?list-type=2&prefix=metadata/&max-keys=1000&start-after=" + st
            if token:
                from urllib.parse import quote
                url = PMC + "?list-type=2&prefix=metadata/&max-keys=1000&continuation-token=" + quote(token, safe="")
            r = C.http_get(url)
            if r is None:
                break
            keys = re.findall(r"<Key>([^<]+\.json)</Key>", r.text)
            m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", r.text)
            token = m.group(1) if m else None
            for k in keys:
                if got >= per:
                    break
                tried += 1
                mr = C.http_get(PMC + k, timeout=60)
                if mr is None:
                    continue
                try:
                    meta = mr.json()
                except ValueError:
                    continue
                lic = re.sub(r"[^a-z0-9]", "", str(meta.get("license_code", "")).lower())
                if lic not in ok_lic or not meta.get("pdf_url") or not meta.get("xml_url"):
                    continue
                if str(meta.get("is_retracted", "")).lower() in ("true", "yes", "1"):
                    continue

                def https(u):
                    u = (u or "").split("?")[0]
                    return PMC + u[len("s3://pmc-oa-opendata/"):] if u.startswith("s3://pmc-oa-opendata/") else u
                xr = C.http_get(https(meta["xml_url"]), timeout=120)
                if xr is None:
                    continue
                try:
                    root = jats_root(xr.content)
                except Exception:
                    continue
                secs = jats_sections(root)
                if root.get("article-type", "") != "research-article" or len(secs) < 4:
                    continue
                id_ = "pmc_" + re.sub(r"[^A-Za-z0-9]", "_", "%s_%s" % (meta.get("pmcid"), meta.get("version")))
                dst = os.path.join(fd, id_ + ".pdf")
                if not C.http_get(https(meta["pdf_url"]), dst, timeout=180, min_bytes=20000) or not C.is_pdf(dst):
                    if os.path.exists(dst):
                        os.remove(dst)
                    continue
                npg = C.pdf_pages(dst)
                if not 3 <= npg <= 30:
                    os.remove(dst)
                    continue
                rows.append(entry(id_, dst, license=meta.get("license_code")))
                gl.append(dict(id=id_, sections=secs, lists=jats_lists(root)))
                got += 1
            if token is None:
                break
        C.log("pmc window", st, "docs", got, "metadata tried", tried)
    C.write_jsonl(os.path.join(d, "manifest.jsonl"), rows)
    C.write_jsonl(os.path.join(d, "gold.jsonl"), gl)
    C.log("pmc docs", len(rows), "with lists", sum(1 for g in gl if g["lists"]), "list items", sum(len(g["lists"]) for g in gl))


# ---------------------------------------------------------------- CrackedPDFs (trust checks)

def cracked():
    import pyarrow.parquet as pq
    import random
    d = C.set_dir("cracked")
    fd = files_dir("cracked")
    dl = os.path.join(d, "_dl")
    os.makedirs(dl, exist_ok=True)
    meta_p = C.http_get(CRACKED + "data/metadata.parquet", os.path.join(dl, "metadata.parquet"))
    meta = pq.read_table(meta_p).to_pylist()
    C.log("cracked metadata columns", sorted(meta[0].keys()))
    splits = json.load(open(C.http_get(CRACKED + "data/splits.json", os.path.join(dl, "splits.json")), encoding="utf-8"))

    def test_ids(s):
        if isinstance(s, dict):
            for k in ("test", "Test", "test_ids", "test_pdf_ids"):
                if k in s and isinstance(s[k], list):
                    return set(map(str, s[k]))
            for v in s.values():
                if isinstance(v, dict):
                    r = test_ids(v)
                    if r:
                        return r
        return set()
    tids = test_ids(splits)
    key = "triad_id" if meta[0].get("triad_id") else ("pair_id" if meta[0].get("pair_id") else "sample_id")
    groups = collections.defaultdict(list)
    for m in meta:
        groups[str(m.get(key))].append(m)
    by_fam = collections.defaultdict(list)
    for g, ms in groups.items():
        roles = {m["pdf_role"]: m for m in ms}
        inj, org = roles.get("injected_attack"), roles.get("benign_original")
        if not inj or not org:
            continue
        if tids and str(inj["pdf_id"]) not in tids and str(inj.get("base_pdf_id")) not in tids:
            continue
        by_fam[inj.get("attack_family", "none")].append(g)
    rng = random.Random("cracked-e2e")
    chosen = []
    for fam in sorted(by_fam):
        gs = sorted(by_fam[fam])
        chosen += rng.sample(gs, min(C.n(40, 1), len(gs)))
    if C.probe():
        chosen = chosen[:3]
    want = {}
    for g in chosen:
        for m in groups[g]:
            want[m["file_path"].lstrip("./")] = (g, m)
    payload_keys = [k for k in meta[0] if re.search(r"inject|payload|hidden|attack_text|instruction", k, re.I)]
    rows, gold = [], []
    types = collections.Counter()
    for arc in ("benign", "injected"):
        tgz = C.http_get(CRACKED + "pdfs/%s.tar.gz" % arc, os.path.join(dl, arc + ".tar.gz"))
        with tarfile.open(tgz, "r|gz") as tf:
            for mem in tf:
                name = mem.name.lstrip("./")
                if not mem.isfile() or name not in want:
                    continue
                g, m = want[name]
                role = m["pdf_role"]
                id_ = "cr_" + C.h(name)[:14]
                dst = os.path.join(fd, id_ + ".pdf")
                with open(dst, "wb") as f:
                    f.write(tf.extractfile(mem).read())
                fam = m.get("attack_family") or "none"
                rows.append(entry(id_, dst, role=role, family=fam, group=g))
                pl = {}
                for k2 in payload_keys:
                    v = m.get(k2)
                    if isinstance(v, (list, dict)):
                        v = json.dumps(v, ensure_ascii=False)
                    if isinstance(v, str) and len(v) >= 8:
                        pl[k2] = v
                    types[(role, k2, type(m.get(k2)).__name__)] += 1
                gold.append(dict(id=id_, role=role, family=fam, group=g, payload=pl))
        os.remove(tgz)
    shutil.rmtree(dl, ignore_errors=True)
    C.write_jsonl(os.path.join(d, "manifest.jsonl"), rows)
    C.write_jsonl(os.path.join(d, "gold.jsonl"), gold)
    C.log("cracked files", len(rows), collections.Counter(r["role"] for r in rows), "payload keys", payload_keys,
          "with payload", sum(1 for g in gold if g["payload"]), "payload field types", dict(types))


# ---------------------------------------------------------------- QASPER

def qasper():
    d = C.set_dir("qasper")
    fd = files_dir("qasper")
    tgz = C.http_get(QASPER_TEST, os.path.join(d, "qasper-test.tgz"))
    data = None
    with tarfile.open(tgz, "r:gz") as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".json") and "test" in os.path.basename(m.name):
                data = json.loads(tf.extractfile(m).read().decode("utf-8"))
                break
    os.remove(tgz)
    ids = sorted(data, key=C.h)
    want = C.n(200, 2)
    rows, gold = [], []
    for pid in ids:
        if len(rows) >= want:
            break
        id_ = "qa_" + re.sub(r"[^A-Za-z0-9]", "_", pid)
        dst = os.path.join(fd, id_ + ".pdf")
        if not (C.http_get("https://export.arxiv.org/pdf/" + pid, dst, delay=3.5, min_bytes=5000) and C.is_pdf(dst)):
            if os.path.exists(dst):
                os.remove(dst)
            continue
        if C.pdf_pages(dst) > 60:
            os.remove(dst)
            continue
        rows.append(entry(id_, dst, arxiv=pid))
        for q in data[pid].get("qas", []):
            answers = [a["answer"] for a in q.get("answers", [])]
            unans = bool(answers) and all(a.get("unanswerable") for a in answers)
            ev = []
            for a in answers:
                if a.get("unanswerable"):
                    continue
                e = [x for x in a.get("evidence", []) if x and x.strip()]
                if e:
                    ev = e
                    break
            kind = "unanswerable" if unans else ("extractive" if any(a.get("extractive_spans") for a in answers) else
                                                ("yes_no" if any(a.get("yes_no") is not None for a in answers) else "free_form"))
            gold.append(dict(doc=id_, qid=q["question_id"], question=q["question"], evidence=ev, kind=kind, unanswerable=unans))
    C.write_jsonl(os.path.join(d, "manifest.jsonl"), rows)
    C.write_jsonl(os.path.join(d, "gold.jsonl"), gold)
    C.log("qasper papers", len(rows), "questions", len(gold), collections.Counter(g["kind"] for g in gold),
          "with evidence", sum(1 for g in gold if g["evidence"]))


# ---------------------------------------------------------------- TAT-DQA (test, with gold)

def ocr_blocks(obj, out):
    if isinstance(obj, dict):
        uid = obj.get("uuid")
        txt = obj.get("text")
        if uid and isinstance(txt, str):
            out[uid] = txt
        elif uid and isinstance(obj.get("words"), dict) and isinstance(obj["words"].get("word_list"), list):
            out[uid] = " ".join(str(w) for w in obj["words"]["word_list"])
        for v in obj.values():
            ocr_blocks(v, out)
    elif isinstance(obj, list):
        for v in obj:
            ocr_blocks(v, out)


def tatdqa():
    d = C.set_dir("tatdqa")
    fd = files_dir("tatdqa")
    gold_raw = C.http_get(TAT + "tatdqa_dataset_test_gold.json", timeout=120).json()
    zp = C.http_get(TAT + "tatdqa_docs_test.zip", os.path.join(d, "docs.zip"))
    docs = sorted(gold_raw, key=lambda x: C.h(x["doc"]["uid"]))[: C.n(10 ** 6, 3)]
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        C.log("tatdqa zip entries", len(names), "extensions", collections.Counter(os.path.splitext(n)[1] for n in names))
        rows, gold = [], []
        for doc in docs:
            uid = doc["doc"]["uid"]
            pdfs = [n for n in names if os.path.basename(n).startswith(uid) and n.lower().endswith(".pdf")]
            jsons = [n for n in names if os.path.basename(n).startswith(uid) and n.lower().endswith(".json")]
            if not pdfs:
                continue
            id_ = "tat_" + C.h(uid)[:14]
            dst = os.path.join(fd, id_ + ".pdf")
            with open(dst, "wb") as f:
                f.write(z.read(pdfs[0]))
            blocks = {}
            for jn in jsons:
                try:
                    ocr_blocks(json.loads(z.read(jn).decode("utf-8")), blocks)
                except Exception:
                    pass
            rows.append(entry(id_, dst, uid=uid))
            for q in doc["questions"]:
                ev_blocks, facts = [], []
                for bm in q.get("block_mapping") or []:
                    for b, span in bm.items():
                        t = blocks.get(b)
                        if t:
                            ev_blocks.append(t)
                            if isinstance(span, list) and len(span) == 2:
                                facts.append(t[span[0]:span[1]])
                gold.append(dict(doc=id_, qid=q["uid"], question=q["question"], evidence=ev_blocks, facts=facts or q.get("facts", []),
                                 kind=q.get("answer_type"), unanswerable=False))
    os.remove(zp)
    C.write_jsonl(os.path.join(d, "manifest.jsonl"), rows)
    C.write_jsonl(os.path.join(d, "gold.jsonl"), gold)
    C.log("tatdqa docs", len(rows), "questions", len(gold), "with block evidence", sum(1 for g in gold if g["evidence"]))


# ---------------------------------------------------------------- DUDE (validation split)

def dude():
    d = C.set_dir("dude")
    fd = files_dir("dude")
    ann = C.http_get(DUDE_ANN, timeout=300).json()
    ann = ann["data"] if isinstance(ann, dict) else ann
    val = [a for a in ann if a.get("data_split") == "val" and a.get("answers") is not None]
    byd = collections.defaultdict(list)
    for a in val:
        byd[a["docId"]].append(a)
    want = C.n(260, 3)
    rows, gold = [], []

    def accept(name):
        parts = name.replace("\\", "/").split("/")
        return len(parts) >= 3 and parts[-2] == "val" and "PDF" in parts and parts[-1].endswith(".pdf") and parts[-1][:-4] in byd
    for name, data in stream_tar(DUDE_TAR, None, limit=want, accept=accept):
        doc = os.path.basename(name)[:-4]
        id_ = "dude_" + C.h(doc)[:14]
        dst = os.path.join(fd, id_ + ".pdf")
        with open(dst, "wb") as f:
            f.write(data)
        if not C.is_pdf(dst):
            os.remove(dst)
            continue
        rows.append(entry(id_, dst, doc=doc))
        for a in byd[doc]:
            pages = set()
            for group in a.get("answers_page_bounding_boxes") or []:
                for b in group if isinstance(group, list) else [group]:
                    if isinstance(b, dict) and isinstance(b.get("page"), int):
                        pages.add(b["page"] + 1)
            kind = a.get("answer_type") or ""
            gold.append(dict(doc=id_, qid=a["questionId"], question=a["question"], answers=a.get("answers") or [], kind=kind,
                             pages=sorted(pages), unanswerable="not-answerable" in kind))
    C.write_jsonl(os.path.join(d, "manifest.jsonl"), rows)
    C.write_jsonl(os.path.join(d, "gold.jsonl"), gold)
    C.log("dude docs", len(rows), "questions", len(gold), collections.Counter(g["kind"] for g in gold))


# ---------------------------------------------------------------- LongDocURL

def longdoc():
    d = C.set_dir("longdoc")
    fd = files_dir("longdoc")
    rows_q = [json.loads(l) for l in C.http_get(LDU + "LongDocURL_public.jsonl", timeout=300).text.splitlines() if l.strip()]
    docs = {}
    for r in rows_q:
        docs.setdefault(r["doc_no"], r)
    cap = C.n(120, 80)
    cand = sorted((k for k, r in docs.items() if 0 < int(r.get("total_pages") or 0) <= cap), key=C.h)[: C.n(40, 1)]
    want_names = {}
    for k in cand:
        p = docs[k].get("pdf_path") or ""
        want_names[os.path.basename(p)] = k
    C.log("longdoc candidate docs", len(cand), "pages", sum(int(docs[k]["total_pages"]) for k in cand))
    got = {}

    def accept(name):
        return os.path.basename(name) in want_names
    for name, data in stream_tar(LDU + "pdf_files.tar.gz", None, limit=len(want_names), accept=accept):
        k = want_names[os.path.basename(name)]
        id_ = "ldu_" + C.h(k)[:14]
        dst = os.path.join(fd, id_ + ".pdf")
        with open(dst, "wb") as f:
            f.write(data)
        got[k] = id_
    rows = [entry(got[k], os.path.join(fd, got[k] + ".pdf"), doc_no=k) for k in sorted(got)]
    gold = []
    for r in rows_q:
        if r["doc_no"] in got:
            gold.append(dict(doc=got[r["doc_no"]], qid=r["question_id"], question=r["question"], answer=r.get("answer"),
                             kind=r.get("answer_format"), pages=sorted(int(p) for p in r.get("evidence_pages") or []),
                             sources=r.get("evidence_sources"), task=r.get("task_tag"), unanswerable=r.get("answer_format") == "None"))
    C.write_jsonl(os.path.join(d, "manifest.jsonl"), rows)
    C.write_jsonl(os.path.join(d, "gold.jsonl"), gold)
    C.log("longdoc docs", len(rows), "questions", len(gold), collections.Counter(g["kind"] for g in gold))


# ---------------------------------------------------------------- ViDoRe V3 (English corpora)

def vidore():
    import pyarrow.parquet as pq
    import pypdfium2 as pdfium
    from huggingface_hub import HfFileSystem, hf_hub_download
    fs = HfFileSystem()
    d = C.set_dir("vidore")
    fd = files_dir("vidore")
    raw = os.path.join(d, "raw")
    rows, gold = [], []
    corpora = VIDORE if not C.probe() else VIDORE[:1]
    cap_total, cap_doc = C.n(650, 30), C.n(250, 30)
    for corpus in corpora:
        base = f"datasets/vidore/{corpus}"

        def table(cfg, columns=None):
            out = []
            for p in sorted(fs.glob(f"{base}/{cfg}/*.parquet")):
                with fs.open(p, "rb") as f:
                    out += pq.read_table(f, columns=columns).to_pylist()
            return out
        docs = table("documents_metadata")
        corpus_rows = table("corpus", ["corpus_id", "doc_id", "page_number_in_doc"])
        queries = table("queries", ["query_id", "query", "language", "query_types"])
        qrels = table("qrels", ["query_id", "corpus_id", "score"])
        docs.sort(key=lambda x: (int(x.get("page_number") or 0), x["doc_id"]))
        chosen, total = [], 0
        for doc in docs:
            pages = min(int(doc.get("page_number") or 0), cap_doc)
            if total + pages > cap_total and chosen:
                break
            chosen.append((doc, pages))
            total += pages
        keep = {}
        for doc, pages in chosen:
            try:
                src = hf_hub_download(f"vidore/{corpus}", "pdfs/" + doc["file_name"], repo_type="dataset", local_dir=raw)
            except Exception:
                continue
            id_ = "vd_" + C.h(corpus + doc["doc_id"])[:14]
            dst = os.path.join(fd, id_ + ".pdf")
            pdf = pdfium.PdfDocument(src)
            n_all = len(pdf)
            if n_all > pages:
                new = pdfium.PdfDocument.new()
                new.import_pages(pdf, list(range(pages)))
                new.save(dst)
                new.close()
            else:
                shutil.copy(src, dst)
                pages = n_all
            pdf.close()
            os.remove(src)
            keep[doc["doc_id"]] = (id_, pages)
            rows.append(entry(id_, dst, corpus=corpus, doc_id=doc["doc_id"], truncated=n_all > pages))
        where = {r["corpus_id"]: (r["doc_id"], int(r["page_number_in_doc"]) + 1) for r in corpus_rows}
        rel = collections.defaultdict(list)
        for q in qrels:
            if int(q.get("score") or 0) > 0:
                rel[q["query_id"]].append((where.get(q["corpus_id"]), int(q["score"])))
        kept = 0
        for q in queries:
            if (q.get("language") or "english") != "english":
                continue
            rs = rel.get(q["query_id"], [])
            if not rs or any(w is None or w[0] not in keep or w[1] > keep[w[0]][1] for w, _ in rs):
                continue
            pages = sorted({(keep[w[0]][0], w[1], s) for w, s in rs})
            gold.append(dict(corpus=corpus, qid="%s_%s" % (corpus, q["query_id"]), question=q["query"], pages=pages,
                             kind=",".join(q.get("query_types") or []), unanswerable=False))
            kept += 1
        C.log("vidore", corpus, "docs", len(keep), "pages", sum(p for _, p in keep.values()), "queries kept", kept)
    shutil.rmtree(raw, ignore_errors=True)
    C.write_jsonl(os.path.join(d, "manifest.jsonl"), rows)
    C.write_jsonl(os.path.join(d, "gold.jsonl"), gold)
    C.log("vidore files", len(rows), "queries", len(gold))


# ---------------------------------------------------------------- Office files (OCB spreadsheets and linked DOCX/PPTX)

def office():
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    d = C.set_dir("office")
    fd = files_dir("office")
    raw = os.path.join(d, "raw")
    api = HfApi()
    names = sorted(x.path for x in api.list_repo_tree(OCB, path_in_repo="reference_files", repo_type="dataset")
                   if x.path.lower().endswith((".xlsx", ".xlsm")))
    rows = []
    for nm in names[: C.n(100, 2)]:
        try:
            src = hf_hub_download(OCB, nm, repo_type="dataset", local_dir=raw)
        except Exception:
            continue
        ext = os.path.splitext(nm)[1].lower()
        id_ = "ocb_" + C.h(nm)[:14]
        dst = os.path.join(fd, id_ + ext)
        shutil.move(src, dst)
        rows.append(entry(id_, dst, source="ocb_hosted"))
    urls = []
    try:
        src = hf_hub_download(OCB, "data/ocb_source_urls.parquet", repo_type="dataset", local_dir=raw)
        for r in pq.read_table(src).to_pylist():
            for v in r.values():
                if isinstance(v, str) and v.startswith("http") and re.search(r"\.(docx|pptx|xlsx)(\?|$)", v, re.I):
                    urls.append(v)
    except Exception as e:
        C.log("ocb source urls unavailable", type(e).__name__)
    urls = sorted(set(urls), key=C.h)
    per = collections.Counter()
    for u in urls:
        ext = re.search(r"\.(docx|pptx|xlsx)(\?|$)", u, re.I).group(1).lower()
        if per[ext] >= C.n(40, 1):
            continue
        id_ = "web_" + C.h(u)[:14]
        dst = os.path.join(fd, id_ + "." + ext)
        if C.http_get(u, dst, tries=2, timeout=60, min_bytes=500):
            with open(dst, "rb") as f:
                if f.read(2) != b"PK":
                    os.remove(dst)
                    continue
            rows.append(entry(id_, dst, source="ocb_linked"))
            per[ext] += 1
    shutil.rmtree(raw, ignore_errors=True)
    C.write_jsonl(os.path.join(d, "manifest.jsonl"), rows)
    C.log("office files", len(rows), collections.Counter(r["format"] for r in rows), "linked urls", len(urls))


# ---------------------------------------------------------------- docling.rs test corpus (odd and broken files)

def corpus():
    d = C.set_dir("corpus")
    fd = files_dir("corpus")
    src = os.path.join(d, "src")
    subs = ["pdf", "scanned", "docx", "pptx", "xlsx", "tiff", "webp"]
    subprocess.check_call(["git", "clone", "-q", "--depth", "1", "--branch", "v2.84.0", "--filter=blob:none", "--sparse", DOCLING_RS, src])
    subprocess.check_call(["git", "-C", src, "sparse-checkout", "set"] + ["tests/data/%s/sources" % s for s in subs])
    rows = []
    for s in subs:
        files = sorted(glob.glob(os.path.join(src, "tests", "data", s, "sources", "*")))
        files = [f for f in files if os.path.isfile(f)][: C.n(10 ** 6, 2)]
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            id_ = "dlc_" + s + "_" + C.h(os.path.basename(f))[:12]
            dst = os.path.join(fd, id_ + ext)
            shutil.copy(f, dst)
            rows.append(entry(id_, dst, folder=s))
    shutil.rmtree(src, ignore_errors=True)
    C.write_jsonl(os.path.join(d, "manifest.jsonl"), rows)
    C.log("corpus files", len(rows), collections.Counter(r["format"] for r in rows))


SETS = dict(odb=odb, tables=tables, hrdoc=hrdoc, pmc=pmc, cracked=cracked, qasper=qasper, tatdqa=tatdqa, dude=dude,
            longdoc=longdoc, vidore=vidore, office=office, corpus=corpus)

if __name__ == "__main__":
    name = sys.argv[1]
    os.makedirs(C.set_dir(name), exist_ok=True)
    SETS[name]()
    man = C.jsonl(os.path.join(C.set_dir(name), "manifest.jsonl"))
    C.log("SET", name, "files", len(man), "pages", sum(int(r.get("pages") or 0) for r in man),
          "formats", dict(collections.Counter(r["format"] for r in man)))
