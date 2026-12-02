"""Build the evidence-test question set (16 case types) from data never used for tuning.

usage: python -I build_set.py OUT [--stage 1|2] [--types a,b] [--n N]

Stage 1 takes about 13 questions per type; stage 2 takes N more per listed type from other
documents; stage 3 takes N per listed type from the new sources in MIX3 (WikiTableQuestions,
TableBench, FinQA, MMLongBench-Doc, TAT-DQA dev pairs, DUDE pairs), never used by stages 1-2. Documents are split by a fixed hash: stage 1 uses bucket 0 of sha1("evid-stage:" + key)
mod 5, stage 2 buckets 1-4 (ViDoRe documents: mod 2), so the stages never share a document. Sets the
harness was tuned on contribute only their held-out split (sha1(set:doc) mod 10 >= 3, the split
rule of the end-to-end benchmark, with its document ids).

Writes OUT/chats.jsonl, OUT/questions.jsonl, OUT/files/... and OUT/datasets.json (source,
licence, counts: what to delete later). Prints counts only: the logs may be public.
"""

import argparse
import collections
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import zipfile
from decimal import Decimal
from urllib.parse import quote

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "e2e"))
sys.path.insert(0, HERE)

import common as C  # noqa: E402  (eval/e2e/common.py)
import data as D  # noqa: E402  (eval/e2e/data.py: URLs and helpers)
import traps as T  # noqa: E402

TYPES = ["lookup", "long_document", "science", "tables_math", "spreadsheets", "charts", "slides_visual", "scanned_ocr",
         "forms_receipts", "legal", "multi_doc", "list_all", "unanswerable", "multilingual", "injection", "followup"]
STAGE1 = {t: 13 for t in TYPES}
STAGE1.update(multilingual=12, injection=12, followup=4)  # followup counts chats of three turns
# Where each type's questions come from (shares of the type's quota).
MIX = {
    "lookup": {"dude": 13},
    "long_document": {"longdoc": 13},
    "science": {"qasper": 13},
    "tables_math": {"tatdqa": 13},
    "spreadsheets": {"ocb": 13},
    "charts": {"chartqa": 7, "vidore": 6},
    "slides_visual": {"ocb": 6, "infovqa": 7},
    "scanned_ocr": {"docvqa": 13},
    "forms_receipts": {"cord": 7, "docvqa": 6},
    "legal": {"cuad": 13},
    "multi_doc": {"vidore": 13},
    "list_all": {"vidore": 5, "dude": 4, "longdoc": 4},
    "unanswerable": {"dude": 5, "qasper": 4, "cuad": 4},
    "multilingual": {"vidore": 12},
    "injection": {"traps": 12},
    "followup": {"tatdqa": 2, "dude": 1, "qasper": 1},
}
# Stage 3 (new question sources, never used by stages 1 and 2, which the regression manifest pins):
# the types below take their questions from these sources instead; other types keep MIX.
MIX3 = dict(MIX, long_document={"mmlongbench": 80}, tables_math={"finqa": 80},
            spreadsheets={"wikitable": 50, "tablebench": 30}, multi_doc={"tatpairs_dev": 40, "dudepairs": 40})
LICENCES = {
    "dude": ("DUDE (val split, held-out documents)", "CC BY 4.0 (annotations); documents from public web sources", "zenodo 7763635 + HF jordyvl/DUDE_loader"),
    "qasper": ("QASPER (test, held-out papers)", "CC BY 4.0 (annotations); arXiv papers under their own licences", "allenai qasper S3 + export.arxiv.org"),
    "tatdqa": ("TAT-DQA (test, held-out documents)", "CC BY 4.0", "HF next-tat/TAT-DQA"),
    "longdoc": ("LongDocURL (held-out documents)", "Apache-2.0 (annotations); PDFs under their own licences", "HF dengchao/LongDocURL"),
    "vidore": ("ViDoRe V3 (held-out questions; corpora finance_en, hr, industrial, pharmaceuticals, finance_fr, energy)", "CC BY 4.0 (annotations); documents per their metadata licence", "HF vidore/vidore_v3_*"),
    "ocb": ("Office Comprehension Benchmark (held-out files)", "CDLA-Permissive-2.0 (hosted files and Q&A); URL-referenced files under their publishers' terms", "HF microsoft/OfficeComprehensionBenchmark"),
    "chartqa": ("ChartQA (test, human questions)", "GPL-3.0", "HF HuggingFaceM4/ChartQA"),
    "infovqa": ("InfographicVQA (validation)", "research use (RRC terms; mirror tagged apache-2.0)", "HF lmms-lab/DocVQA (InfographicVQA config)"),
    "docvqa": ("DocVQA (validation)", "research use (RRC terms; mirror tagged apache-2.0)", "HF lmms-lab/DocVQA (DocVQA config)"),
    "cord": ("CORD v2 (test)", "CC BY 4.0", "HF naver-clova-ix/cord-v2"),
    "cuad": ("CUAD v1", "CC BY 4.0", "HF theatticusproject/cuad"),
    "traps": ("own hidden-text / injection trap files (generated in the job)", "ours", "eval/evidence/traps.py"),
    "wikitable": ("WikiTableQuestions v1.0.2 (unseen tables, internal testing only)", "CC BY-SA 4.0", "GitHub ppasupat/WikiTableQuestions"),
    "tablebench": ("TableBench (data analysis, internal testing only)", "Apache-2.0", "HF Multilingual-Multimodal-NLP/TableBench"),
    "tatpairs": ("TAT-DQA (stages 1-2: test, held-out documents, two reports per chat; stage 3: dev split; internal testing only)", "CC BY 4.0", "HF next-tat/TAT-DQA"),
    "dudepairs": ("DUDE (train PDFs, held-out documents, internal testing only)",
                  "CC BY 4.0 (annotations); PDFs subject to their source terms", "Zenodo 7763635 + HF jordyvl/DUDE_loader"),
    "finqa": ("FinQA (public test, internal testing only)", "MIT (FinQA release); CDLA-Permissive (FinTabNet tables)", "GitHub czyssrs/FinQA"),
    "mmlongbench": ("MMLongBench-Doc (internal noncommercial research only)",
                    "CC BY-NC-SA 4.0 (paper datasheet); README cites CC BY-NC 4.0; PDFs subject to their source terms",
                    "GitHub mayubo2333/MMLongBench-Doc + NeurIPS 2024 dataset supplement"),
}
LONGDOC_PAGES = (40, 100)
PAGE_CAP = 40
MAX_FILE_BYTES = 104857600
VIDORE_PAGES = 30
VIDORE_DOCS = 4
VIDORE_CORPORA = ["vidore_v3_finance_en", "vidore_v3_hr", "vidore_v3_industrial", "vidore_v3_pharmaceuticals",
                  "vidore_v3_finance_fr", "vidore_v3_energy"]

CROSS_PAGES = 40
OUT = None
STAGE = 1
CHATS, QUESTIONS, STATS = [], [], collections.Counter()
QIDS = set()
SHORTFALL = {}  # (source, type) -> questions the source could not supply (a backup source takes them)
TAT_USED = set()
FILE_HASHES = set()


def held(set_name, key):
    return int(C.h(set_name + ":" + key), 16) % 10 >= 3


def stage_ok(key, mod=5):
    b = int(C.h("evid-stage:" + key), 16) % mod
    return b == 0 if STAGE == 1 else b != 0


def order(keys, salt):
    return sorted(keys, key=lambda k: C.h(f"evid:{salt}:{k}"))


def safe(name, limit=100):
    base, ext = os.path.splitext(name)
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._") or "file"
    ext = re.sub(r"[^A-Za-z0-9.]", "", ext.lower())
    return base[:limit] + ext


def file_hash(data):
    if isinstance(data, (bytes, bytearray)):
        return hashlib.sha256(data).hexdigest()
    digest = hashlib.sha256()
    with open(data, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_chat(source, key, files):
    """files: [(display name, bytes or source path)] -> chat id; files go to OUT/files/<chat>/."""
    chat = f"{source}-{C.h(source + ':' + key)[:10]}"
    d = os.path.join(OUT, "files", chat)
    os.makedirs(d, exist_ok=True)
    rows = []
    for name, data in files:
        name = safe(name)
        dst = os.path.join(d, name)
        if isinstance(data, (bytes, bytearray)):
            with open(dst, "wb") as f:
                f.write(data)
        else:
            shutil.copy(data, dst)
        pages = C.pdf_pages(dst) if name.lower().endswith(".pdf") else 1
        rows.append(dict(name=name, path=os.path.relpath(dst, OUT).replace("\\", "/"), pages=pages, bytes=os.path.getsize(dst)))
        FILE_HASHES.add(file_hash(data))
    CHATS.append(dict(chat=chat, source=source, files=rows))
    STATS[f"{source}:files"] += len(rows)
    STATS[f"{source}:pages"] += sum(r["pages"] for r in rows)
    return chat, [r["name"] for r in rows]


def add_q(qtype, source, chat, turns, key):
    # The id hashes (type, source, key). The same key can come twice with another chat and gold: a
    # ViDoRe query picked by the cross-document pass (its own documents) and again from its corpus
    # pool (the corpus chat). The first keeps the plain id (unchanged for every other case, which the
    # regression manifest pins); a repeat also hashes its chat, and a counter if that still repeats.
    qid = f"{qtype}-{source}-{C.h(qtype + source + key)[:10]}"
    n = 1
    while qid in QIDS:
        qid = f"{qtype}-{source}-{C.h(qtype + source + key + '|' + chat + ('' if n == 1 else '|%d' % n))[:10]}"
        n += 1
    if n > 1:
        STATS["repeated_ids_renamed"] += 1
    QIDS.add(qid)
    QUESTIONS.append(dict(id=qid, type=qtype, source=source, chat=chat, stage=STAGE, turns=turns))
    STATS[f"{qtype}:{source}"] += 1


def turn(q, **gold):
    gold.setdefault("grading", "judge")
    return {"q": q, "gold": gold}


# ------------------------------------------------------------------ DUDE


def dude_annotations():
    ann = C.http_get(D.DUDE_ANN, timeout=300).json()
    return ann["data"] if isinstance(ann, dict) else ann


def dude_pages(a):
    ps = set()
    for group in a.get("answers_page_bounding_boxes") or []:
        for b in group if isinstance(group, list) else [group]:
            if isinstance(b, dict) and isinstance(b.get("page"), int):
                ps.add(b["page"] + 1)
    return sorted(ps)


def dude(quota):
    byd = collections.defaultdict(list)
    for a in dude_annotations():
        if a.get("data_split") == "val" and a.get("answers") is not None:
            byd[a["docId"]].append(a)
    cand = {d for d in byd if held("dude", "dude_" + C.h(d)[:14]) and stage_ok("dude_" + C.h(d)[:14])}
    need = dict(quota)
    C.log("dude candidate docs", len(cand), "quota", need)

    def single(a):
        k = (a.get("answer_type") or "").lower()
        return k in ("extractive", "abstractive") and a.get("answers")

    def accept(name):
        parts = name.replace("\\", "/").split("/")
        return len(parts) >= 3 and parts[-2] == "val" and "PDF" in parts and parts[-1].endswith(".pdf") and parts[-1][:-4] in cand

    def gold_for(a, name):
        k = (a.get("answer_type") or "").lower()
        answers = [str(x) for x in a.get("answers") or []]
        g = dict(answers=answers, pages=[[name, p] for p in dude_pages(a)], files=[name])
        if "not-answerable" in k:
            return dict(g, grading="unanswerable", unanswerable=True, answers=[], notes="DUDE marks it not answerable from the document.")
        if k.startswith("list"):
            return dict(g, grading="set", items=answers)
        return dict(g, grading="text" if k == "extractive" else "judge")

    left = lambda: sum(need.values()) > 0  # noqa: E731
    if not left():
        return
    for name, data in D.stream_tar(D.DUDE_TAR, None, accept=accept):
        doc = os.path.basename(name)[:-4]
        if not data.startswith(b"%PDF") and b"%PDF" not in data[:1024]:
            continue
        tmp = os.path.join(OUT, "_tmp.pdf")
        with open(tmp, "wb") as f:
            f.write(data)
        npages = C.pdf_pages(tmp)
        os.remove(tmp)
        if not 1 <= npages <= PAGE_CAP:
            continue
        qs = order([a["questionId"] for a in byd[doc]], "dude-q")
        by_id = {a["questionId"]: a for a in byd[doc]}
        singles = [by_id[i] for i in qs if single(by_id[i])]
        lists = [by_id[i] for i in qs if (by_id[i].get("answer_type") or "").lower().startswith("list")]
        unans = [by_id[i] for i in qs if "not-answerable" in (by_id[i].get("answer_type") or "").lower()]
        fname = doc + ".pdf"
        if need.get("followup", 0) > 0 and len(singles) >= 3:
            chat, _ = add_chat("dude", doc, [(fname, data)])
            add_q("followup", "dude", chat, [turn(a["question"], **gold_for(a, safe(fname))) for a in singles[:3]], doc)
            need["followup"] -= 1
        else:
            picks = []
            if need.get("lookup", 0) > 0 and singles:
                picks.append(("lookup", singles[0]))
            if need.get("unanswerable", 0) > 0 and unans and len(picks) < 2:
                picks.append(("unanswerable", unans[0]))
            if need.get("list_all", 0) > 0 and lists and len(picks) < 2:
                picks.append(("list_all", lists[0]))
            if picks:
                chat, _ = add_chat("dude", doc, [(fname, data)])
                for qtype, a in picks:
                    add_q(qtype, "dude", chat, [turn(a["question"], **gold_for(a, safe(fname)))], a["questionId"])
                    need[qtype] -= 1
        if not left():
            break
    C.log("dude unfilled", {k: v for k, v in need.items() if v > 0})


# ------------------------------------------------------------------ QASPER

def qasper(quota):
    tgz = C.http_get(D.QASPER_TEST, os.path.join(OUT, "_qasper.tgz"))
    data = None
    with tarfile.open(tgz, "r:gz") as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".json") and "test" in os.path.basename(m.name):
                data = json.loads(tf.extractfile(m).read().decode("utf-8"))
                break
    os.remove(tgz)
    need = dict(quota)
    ids = [p for p in order(data, "qasper") if held("qasper", "qa_" + re.sub(r"[^A-Za-z0-9]", "_", p))
           and stage_ok("qa_" + re.sub(r"[^A-Za-z0-9]", "_", p))]
    C.log("qasper candidate papers", len(ids), "quota", need)

    def info(q):
        answers = [a["answer"] for a in q.get("answers", [])]
        unans = bool(answers) and all(a.get("unanswerable") for a in answers)
        golds, ev = [], []
        for a in answers:
            if a.get("unanswerable"):
                continue
            if a.get("extractive_spans"):
                golds.append(" | ".join(a["extractive_spans"]))
            elif a.get("yes_no") is not None:
                golds.append("Yes" if a["yes_no"] else "No")
            elif (a.get("free_form_answer") or "").strip():
                golds.append(a["free_form_answer"].strip())
            ev += [x for x in a.get("evidence", []) if x and x.strip() and not x.startswith("FLOAT SELECTED")]
        return unans, list(dict.fromkeys(golds)), list(dict.fromkeys(ev))

    for pid in ids:
        if sum(need.values()) <= 0:
            break
        qas = data[pid].get("qas", [])
        good = [q for q in qas if not info(q)[0] and info(q)[1] and info(q)[2]]
        unans = [q for q in qas if info(q)[0]]
        wants_follow = need.get("followup", 0) > 0 and len(good) >= 3
        wants = wants_follow or (need.get("science", 0) > 0 and good) or (need.get("unanswerable", 0) > 0 and unans)
        if not wants:
            continue
        key = "qa_" + re.sub(r"[^A-Za-z0-9]", "_", pid)
        dst = os.path.join(OUT, "_paper.pdf")
        if not (C.http_get("https://export.arxiv.org/pdf/" + pid, dst, delay=3.5, min_bytes=5000) and C.is_pdf(dst)):
            continue
        if not 1 <= C.pdf_pages(dst) <= PAGE_CAP:
            continue
        name = safe(pid + ".pdf")

        def gold(q):
            u, golds, ev = info(q)
            if u:
                return dict(grading="unanswerable", unanswerable=True, answers=[], files=[name],
                            notes="All annotators marked it unanswerable from the paper.")
            return dict(grading="judge", answers=golds, evidence=ev, files=[name])
        good = sorted(good, key=lambda q: C.h("qq:" + q["question_id"]))
        if wants_follow:
            chat, _ = add_chat("qasper", key, [(name, dst)])
            add_q("followup", "qasper", chat, [turn(q["question"], **gold(q)) for q in good[:3]], pid)
            need["followup"] -= 1
            continue
        chat, _ = add_chat("qasper", key, [(name, dst)])
        if need.get("science", 0) > 0 and good:
            add_q("science", "qasper", chat, [turn(good[0]["question"], **gold(good[0]))], good[0]["question_id"])
            need["science"] -= 1
        if need.get("unanswerable", 0) > 0 and unans:
            u = sorted(unans, key=lambda q: C.h("qq:" + q["question_id"]))[0]
            add_q("unanswerable", "qasper", chat, [turn(u["question"], **gold(u))], u["question_id"])
            need["unanswerable"] -= 1
    C.log("qasper unfilled", {k: v for k, v in need.items() if v > 0})


# ------------------------------------------------------------------ TAT-DQA

def tatdqa(quota):
    gold_raw = C.http_get(D.TAT + "tatdqa_dataset_test_gold.json", timeout=120).json()
    zp = C.http_get(D.TAT + "tatdqa_docs_test.zip", os.path.join(OUT, "_tat.zip"))
    need = dict(quota)
    docs = [d for d in sorted(gold_raw, key=lambda x: C.h("evid:tat:" + x["doc"]["uid"]))
            if held("tatdqa", "tat_" + C.h(d["doc"]["uid"])[:14]) and stage_ok("tat_" + C.h(d["doc"]["uid"])[:14])]
    C.log("tatdqa candidate docs", len(docs), "quota", need)
    wanted_kinds = ["arithmetic", "span", "arithmetic", "multi-span", "arithmetic", "count", "arithmetic", "span"]
    k_index = 0
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        for doc in docs:
            if sum(need.values()) <= 0:
                break
            uid = doc["doc"]["uid"]
            pdfs = [n for n in names if os.path.basename(n).startswith(uid) and n.lower().endswith(".pdf")]
            if not pdfs:
                continue
            blocks = {}
            for jn in [n for n in names if os.path.basename(n).startswith(uid) and n.lower().endswith(".json")]:
                try:
                    D.ocr_blocks(json.loads(z.read(jn).decode("utf-8")), blocks)
                except Exception:
                    pass
            name = safe(uid + ".pdf")

            def gold(q):
                ev = []
                for bm in q.get("block_mapping") or []:
                    for b in bm:
                        if blocks.get(b):
                            ev.append(blocks[b])
                ans, kind, scale = q.get("answer"), q.get("answer_type"), q.get("scale") or ""
                g = dict(evidence=ev, files=[name], notes=f"answer type {kind}; scale {scale or 'none'}; derivation {q.get('derivation') or '-'}")
                if kind in ("arithmetic", "count") and not isinstance(ans, list):
                    return dict(g, grading="number", number=dict(value=str(ans), scale=scale), answers=[f"{ans} {scale}".strip()])
                items = [str(x) for x in (ans if isinstance(ans, list) else [ans])]
                if kind == "multi-span":
                    return dict(g, grading="set", items=items, answers=["; ".join(items) + (f" ({scale})" if scale else "")])
                if len(items) == 1 and re.fullmatch(r"[-\d.,%$() ]+", items[0]):
                    return dict(g, grading="number", number=dict(value=items[0].replace("$", "").replace(",", "").strip("() %"), scale=scale), answers=items)
                return dict(g, grading="text", answers=items)
            qs = sorted(doc["questions"], key=lambda q: C.h("tq:" + q["uid"]))
            TAT_USED.add(uid)
            if need.get("followup", 0) > 0 and len(qs) >= 3:
                chat, _ = add_chat("tatdqa", uid, [(name, z.read(pdfs[0]))])
                add_q("followup", "tatdqa", chat, [turn(q["question"], **gold(q)) for q in qs[:3]], uid)
                need["followup"] -= 1
                continue
            if need.get("tables_math", 0) > 0:
                want = wanted_kinds[k_index % len(wanted_kinds)]
                pick = next((q for q in qs if q.get("answer_type") == want), qs[0])
                k_index += 1
                chat, _ = add_chat("tatdqa", uid, [(name, z.read(pdfs[0]))])
                add_q("tables_math", "tatdqa", chat, [turn(pick["question"], **gold(pick))], pick["uid"])
                need["tables_math"] -= 1
    os.remove(zp)
    C.log("tatdqa unfilled", {k: v for k, v in need.items() if v > 0})


# ------------------------------------------------------------------ LongDocURL

def longdoc(quota):
    rows_q = [json.loads(line) for line in C.http_get(D.LDU + "LongDocURL_public.jsonl", timeout=300).text.splitlines() if line.strip()]
    docs = {}
    for r in rows_q:
        docs.setdefault(r["doc_no"], r)
    lo, hi = LONGDOC_PAGES
    cand = [k for k in order(docs, "ldu") if lo <= int(docs[k].get("total_pages") or 0) <= hi
            and held("longdoc", "ldu_" + C.h(k)[:14]) and stage_ok("ldu_" + C.h(k)[:14])]
    byd = collections.defaultdict(list)
    for r in rows_q:
        byd[r["doc_no"]].append(r)
    n_long, n_list = quota.get("long_document", 0), quota.get("list_all", 0)
    plan = []
    for k in cand:
        qs = sorted(byd[k], key=lambda r: C.h("lq:" + str(r["question_id"])))
        single = [r for r in qs if r.get("answer_format") in ("String", "Integer", "Float")]
        lists = [r for r in qs if r.get("answer_format") == "List"]
        if single:
            plan.append((k, single, lists))
    take = [p for p in plan if n_long > 0 or p[2]][: max(n_long, n_list) + 4]
    C.log("longdoc candidate docs", len(cand), "planned", len(take), "quota", quota)
    want_names = {os.path.basename(docs[k].get("pdf_path") or ""): k for k, _, _ in take}
    got = {}

    def accept(name):
        return os.path.basename(name) in want_names
    if want_names:
        for name, data in D.stream_tar(D.LDU + "pdf_files.tar.gz", None, limit=len(want_names), accept=accept):
            got[want_names[os.path.basename(name)]] = data

    def gold(r, fname):
        ans, fmt = r.get("answer"), r.get("answer_format")
        g = dict(pages=[[fname, int(p)] for p in r.get("evidence_pages") or []], files=[fname],
                 notes=f"answer format {fmt}; evidence sources {r.get('evidence_sources')}")
        if fmt in ("Integer", "Float"):
            return dict(g, grading="number", number=dict(value=str(ans), scale="", tol=0.01), answers=[str(ans)])
        if fmt == "List":
            items = [str(x) for x in (ans if isinstance(ans, list) else [ans])]
            return dict(g, grading="set", items=items, answers=["; ".join(items)])
        return dict(g, grading="text", answers=[str(ans)])
    for k, single, lists in take:
        if k not in got or (n_long <= 0 and n_list <= 0):
            continue
        fname = safe(f"{k}.pdf")
        chat, _ = add_chat("longdoc", k, [(fname, got[k])])
        if n_long > 0:
            add_q("long_document", "longdoc", chat, [turn(single[0]["question"], **gold(single[0], fname))], str(single[0]["question_id"]))
            n_long -= 1
        if n_list > 0 and lists:
            add_q("list_all", "longdoc", chat, [turn(lists[0]["question"], **gold(lists[0], fname))], str(lists[0]["question_id"]))
            n_list -= 1
    C.log("longdoc unfilled", {"long_document": n_long, "list_all": n_list})


# ------------------------------------------------------------------ MMLongBench-Doc

def document_name(path):
    stem = os.path.splitext(os.path.basename(path))[0].casefold()
    if re.fullmatch(r"\d{4}\.\d{4,5}v\d+", stem):
        stem = stem.rsplit("v", 1)[0]
    return re.sub(r"[^a-z0-9]", "", stem)


def mmlongbench_row(row):
    question = (row.get("question") or "").strip()
    answer = (row.get("answer") or "").strip()
    fmt = row.get("answer_format")
    pages = row.get("evidence_pages")
    if isinstance(pages, str):
        try:
            pages = json.loads(pages)
        except ValueError:
            return None
    if not question or not answer or not isinstance(pages, list) or not pages or any(type(p) is not int or p < 1 for p in pages):
        return None
    if answer.casefold() in ("not answerable", "unanswerable", "n/a"):
        return None
    if fmt == "Str":
        return question, dict(grading="text", answers=[answer]), sorted(set(pages))
    if fmt in ("Int", "Float"):
        gold = numeric_gold(answer)
        if gold:
            return question, gold, sorted(set(pages))
    return None


def mmlongbench(quota):
    n = quota.get("long_document", 0)
    if n <= 0:
        return
    rows = C.http_get(D.MMLONG + "samples.json", timeout=120).json()
    # MMLongBench-Doc incorporates other benchmarks. Reserve the original DUDE documents and
    # LongDocURL PDF identities even when those loaders are absent from the current build.
    excluded = {document_name(a["docId"] + ".pdf") for a in dude_annotations()}
    ldu = C.http_get(D.LDU + "LongDocURL_public.jsonl", timeout=120).content.decode("utf-8-sig")
    excluded.update(document_name(json.loads(line).get("pdf_path") or "") for line in ldu.splitlines() if line.strip())
    byd = collections.defaultdict(dict)
    for row in rows:
        doc = row.get("doc_id") or ""
        if not doc.lower().endswith(".pdf") or doc != os.path.basename(doc) or "\\" in doc or document_name(doc) in excluded:
            continue
        if not stage_ok("mmlongbench:" + document_name(doc)):
            continue
        parsed = mmlongbench_row(row)
        if parsed:
            byd[doc][parsed[0]] = parsed
    taken = 0
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        for doc in order(byd, "mmlongbench"):
            if taken >= n:
                break
            src = C.http_get(D.MMLONG + "documents/" + quote(doc), os.path.join(tmp, "document.pdf"), tries=2, timeout=120)
            if not src or os.path.getsize(src) > MAX_FILE_BYTES or file_hash(src) in FILE_HASHES:
                continue
            npages = C.pdf_pages(src)
            if npages < 15:  # The source benchmark's minimum length for imported PDFs.
                continue
            qs = [byd[doc][q] for q in order(byd[doc], "mmlong-q") if max(byd[doc][q][2]) <= npages]
            if not qs:
                continue
            chat, names = add_chat("mmlongbench", doc, [(doc, src)])
            for question, gold, pages in qs[:min(3, n - taken)]:
                add_q("long_document", "mmlongbench", chat,
                      [turn(question, **gold, files=names, pages=[[names[0], p] for p in pages])], doc + ":" + question)
                taken += 1
    C.log("mmlongbench candidate docs", len(byd), "taken", taken, "of", n)


# ------------------------------------------------------------------ ViDoRe V3

def vidore(quota):
    import pyarrow.parquet as pq
    import pypdfium2 as pdfium
    from huggingface_hub import HfFileSystem, hf_hub_download
    fs = HfFileSystem()
    need = dict(quota)
    pools = collections.defaultdict(list)
    chats = {}
    cross = []
    for corpus in VIDORE_CORPORA:
        base = f"datasets/vidore/{corpus}"

        def table(cfg, columns=None):
            out = []
            for p in sorted(fs.glob(f"{base}/{cfg}/*.parquet")):
                with fs.open(p, "rb") as f:
                    pf = pq.ParquetFile(f)
                    names = pf.schema_arrow.names
                    out += pf.read(columns=[c for c in (columns or names) if c in names]).to_pylist()
            return out
        try:
            docs = {d["doc_id"]: d for d in table("documents_metadata")}
            where = {r["corpus_id"]: (r["doc_id"], int(r["page_number_in_doc"]) + 1)
                     for r in table("corpus", ["corpus_id", "doc_id", "page_number_in_doc"])}
            queries = table("queries", ["query_id", "query", "language", "query_types", "content_type", "answer"])
            qrels = table("qrels", ["query_id", "corpus_id", "score", "content_type"])
        except Exception as e:
            C.log("vidore", corpus, "unavailable", type(e).__name__)
            continue
        rel = collections.defaultdict(list)
        qcontent = collections.defaultdict(set)
        for q in qrels:
            if int(q.get("score") or 0) > 0 and q["corpus_id"] in where:
                rel[q["query_id"]].append(where[q["corpus_id"]])
                for c in q.get("content_type") or []:
                    qcontent[q["query_id"]].add(str(c).lower())
        if "fr" not in corpus and "energy" not in corpus:
            for q in queries:
                rs = rel.get(q["query_id"], [])
                dset = sorted({d for d, _ in rs})
                if not 2 <= len(dset) <= 3 or not q.get("answer") or not held("vidore", f"{corpus}_{q['query_id']}"):
                    continue
                if (q.get("language") or "english").lower() != "english" or any(p > CROSS_PAGES for _, p in rs):
                    continue
                if not stage_ok(corpus + ":pair:" + "|".join(dset), mod=2):
                    continue
                cross.append((C.h("vx:" + corpus + str(q["query_id"])), corpus, q, rs, dset, {d: docs[d] for d in dset}))
        ok_docs = {d for d in docs if stage_ok(corpus + ":" + d, mod=2)}
        eligible = []
        for q in queries:
            rs = rel.get(q["query_id"], [])
            if not rs or not q.get("answer") or not held("vidore", f"{corpus}_{q['query_id']}"):
                continue
            if any(d not in ok_docs or p > VIDORE_PAGES for d, p in rs):
                continue
            eligible.append((q, rs))
        hits = collections.Counter(d for _, rs in eligible for d in {d for d, _ in rs})
        chosen = [d for d, _ in sorted(hits.items(), key=lambda x: (-x[1], C.h("vd:" + x[0])))][:VIDORE_DOCS]
        if not chosen:
            continue
        files = []
        for d in chosen:
            try:
                src = hf_hub_download(f"vidore/{corpus}", "pdfs/" + docs[d]["file_name"], repo_type="dataset",
                                      local_dir=os.path.join(OUT, "_vd"))
            except Exception:
                continue
            pdf = pdfium.PdfDocument(src)
            n = min(len(pdf), VIDORE_PAGES)
            new = pdfium.PdfDocument.new()
            new.import_pages(pdf, list(range(n)))
            buf = io.BytesIO()
            new.save(buf)
            new.close()
            pdf.close()
            os.remove(src)
            files.append((d, safe(docs[d]["file_name"]), buf.getvalue()))
        if not files:
            continue
        chat, names = add_chat("vidore", corpus, [(n, b) for _, n, b in files])
        name_of = {d: n for (d, _, _), n in zip(files, names)}
        chats[corpus] = chat
        lang_doc = (docs[chosen[0]].get("doc_language") or "").lower()
        for q, rs in eligible:
            if any(d not in name_of for d, _ in rs):
                continue
            types = " ".join(str(t).lower() for t in q.get("query_types") or [])
            # Sorted: a set's order follows the per-process string hash seed, so the notes (part of
            # the gold, which the regression manifest pins by hash) changed between runs whenever a
            # query's qrels named two or more content types.
            content = " ".join(str(c).lower() for c in (q.get("content_type") or [])) + " " + " ".join(sorted(qcontent[q["query_id"]]))
            lang = (q.get("language") or "english").lower()
            ndocs = len({d for d, _ in rs})
            g = dict(grading="judge", answers=[q["answer"]], pages=[[name_of[d], p] for d, p in sorted(set(rs))],
                     files=sorted({name_of[d] for d, _ in rs}),
                     notes=f"query types {types or '-'}; content {content.strip() or '-'}; query language {lang}; document language {lang_doc or '-'}")
            item = (C.h("vq:" + corpus + str(q["query_id"])), corpus, chat, q, g)
            if lang != "english" or "fr" in corpus or "energy" in corpus:
                pools["multilingual"].append(item)
                continue
            if ndocs >= 2 and ("compare" in types or "multi" in types):
                pools["multi_doc"].append(item)
            elif "enumer" in types:
                pools["list_all"].append(item)
            elif "chart" in content:
                pools["charts"].append(item)
    # Multi-document questions: chats holding exactly the documents a question's pages are in.
    by_c = collections.defaultdict(list)
    for item in sorted(cross, key=lambda x: x[0]):
        by_c[item[1]].append(item)
    picked, i = [], 0
    while len(picked) < need.get("multi_doc", 0) and any(by_c.values()):
        c = sorted(by_c)[i % len(by_c)]
        if by_c[c]:
            picked.append(by_c[c].pop(0))
        i += 1
    groups = collections.defaultdict(list)
    for item in picked:
        groups[(item[1], tuple(item[4]))].append(item)
    for (corpus, dset), items in sorted(groups.items()):
        files = []
        for d in dset:
            meta = items[0][5][d]
            try:
                src = hf_hub_download(f"vidore/{corpus}", "pdfs/" + meta["file_name"], repo_type="dataset",
                                      local_dir=os.path.join(OUT, "_vd"))
            except Exception:
                break
            pdf = pdfium.PdfDocument(src)
            n = min(len(pdf), CROSS_PAGES)
            new = pdfium.PdfDocument.new()
            new.import_pages(pdf, list(range(n)))
            buf = io.BytesIO()
            new.save(buf)
            new.close()
            pdf.close()
            os.remove(src)
            files.append((d, safe(meta["file_name"]), buf.getvalue()))
        if len(files) != len(dset):
            continue
        chat, names = add_chat("vidore", corpus + ":" + "|".join(dset), [(n, b) for _, n, b in files])
        name_of = {d: n for (d, _, _), n in zip(files, names)}
        for _, _, q, rs, _, _ in items:
            types = " ".join(str(t).lower() for t in q.get("query_types") or [])
            g = dict(grading="judge", answers=[q["answer"]], pages=[[name_of[d], p] for d, p in sorted(set(rs))],
                     files=sorted(name_of.values()), notes=f"query types {types or '-'}; evidence in {len(dset)} documents")
            add_q("multi_doc", "vidore", chat, [turn(q["query"], **g)], f"{corpus}_{q['query_id']}")
            need["multi_doc"] -= 1
    C.log("vidore cross-document pool", len(cross), "picked", sum(len(v) for v in groups.values()))
    for qtype in ("multi_doc", "list_all", "charts", "multilingual"):
        # Round-robin over corpora so one corpus does not fill a type.
        by_c = collections.defaultdict(list)
        for item in sorted(pools[qtype]):
            by_c[item[1]].append(item)
        picked, i = [], 0
        while len(picked) < need.get(qtype, 0) and any(by_c.values()):
            c = sorted(by_c)[i % len(by_c)]
            if by_c[c]:
                picked.append(by_c[c].pop(0))
            i += 1
        for _, corpus, chat, q, g in picked:
            add_q(qtype, "vidore", chat, [turn(q["query"], **g)], f"{corpus}_{q['query_id']}")
        need[qtype] = need.get(qtype, 0) - len(picked)
        C.log("vidore", qtype, "pool", len(pools[qtype]), "picked", len(picked))
    # Drop corpus chats that ended up without questions.
    used = {q["chat"] for q in QUESTIONS}
    for c in [c for c in CHATS if c["source"] == "vidore" and c["chat"] not in used]:
        CHATS.remove(c)
        shutil.rmtree(os.path.join(OUT, "files", c["chat"]), ignore_errors=True)
    shutil.rmtree(os.path.join(OUT, "_vd"), ignore_errors=True)
    for k, v in need.items():
        if v > 0:
            SHORTFALL[("vidore", k)] = v
    C.log("vidore unfilled", {k: v for k, v in need.items() if v > 0})


# ------------------------------------------------------------------ OCB (spreadsheets, slides)

def ocb(quota):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    raw = os.path.join(OUT, "_ocb")
    qna = pq.read_table(hf_hub_download(D.OCB, "data/ocb_qna_data.parquet", repo_type="dataset", local_dir=raw)).to_pylist()
    hosted = {os.path.basename(x.path): x.path for x in api.list_repo_tree(D.OCB, path_in_repo="reference_files", repo_type="dataset")}
    urls = {}
    try:
        tbl = pq.read_table(hf_hub_download(D.OCB, "data/ocb_source_urls.parquet", repo_type="dataset", local_dir=raw))
        C.log("ocb url manifest columns", tbl.column_names)
        for r in tbl.to_pylist():
            vals = [v for v in r.values() if isinstance(v, str)]
            link = next((v for v in vals if v.startswith("http")), None)
            for v in vals:
                if link and not v.startswith("http"):
                    urls[os.path.basename(v)] = link
    except Exception as e:
        C.log("ocb url manifest unavailable", type(e).__name__)
    need = dict(quota)
    sheets, slides = [], []
    for i, r in enumerate(qna):
        refs = [os.path.basename(x) for x in (r.get("reference_files") or [])]
        if not refs or not r.get("question") or not r.get("expected_assertions"):
            continue
        exts = {os.path.splitext(x)[1].lower() for x in refs}
        if exts <= {".xlsx", ".xlsm", ".csv"} and all(x in hosted for x in refs):
            key = "ocb_" + C.h(hosted[refs[0]])[:14]
            if held("office", key) and stage_ok(key):
                sheets.append((C.h("oq:" + str(i)), refs[0], refs, r))
        elif exts == {".pptx"} and len(refs) == 1:
            u = urls.get(refs[0])
            key = "web_" + C.h(u)[:14] if u else "ocbp_" + C.h(refs[0])[:14]
            if (refs[0] in hosted or (u and re.search(r"\.pptx(\?|$)", u, re.I))) and held("office", key) and stage_ok(key):
                slides.append((C.h("oq:" + str(i)), refs[0], refs, r))
    C.log("ocb candidate questions: spreadsheets", len(sheets), "slides", len(slides), "quota", need)

    def fetch(ref):
        if ref in hosted:
            try:
                return open(hf_hub_download(D.OCB, hosted[ref], repo_type="dataset", local_dir=raw), "rb").read()
            except Exception:
                return None
        u = urls.get(ref)
        dst = os.path.join(raw, "dl.bin")
        if u and C.http_get(u, dst, tries=2, timeout=60, min_bytes=500):
            data = open(dst, "rb").read()
            return data if data[:2] == b"PK" else None
        return None
    per_file = 1 if STAGE == 1 else 2  # stage 2 needs more questions than there are held-out files
    for qtype, pool in (("spreadsheets", sheets), ("slides_visual", slides)):
        seen = collections.Counter()
        for _, primary, refs, r in sorted(pool, key=lambda x: x[0]):
            if need.get(qtype, 0) <= 0:
                break
            if seen[primary] >= per_file:
                continue
            files = [(ref, fetch(ref)) for ref in refs]
            # Files over the harness's documented upload limit (limits.max_file_bytes, 100 MiB) are
            # rejected by design; they would measure the limit, not the harness.
            if any(b is None or len(b) > MAX_FILE_BYTES for _, b in files):
                continue
            seen[primary] += 1
            chat, names = add_chat("ocb", "|".join(refs) + "|" + qtype + "|" + r["question"][:60], files)
            add_q(qtype, "ocb", chat, [turn(r["question"], grading="judge", assertions=list(r["expected_assertions"]), files=names,
                                            notes=f"OCB track {r.get('track')}; feature {r.get('feature')}")], primary + r["question"][:40])
            need[qtype] -= 1
    shutil.rmtree(raw, ignore_errors=True)
    for k, v in need.items():
        if v > 0:
            SHORTFALL[("ocb", k)] = v
    C.log("ocb unfilled", {k: v for k, v in need.items() if v > 0})


# ------------------------------------------------------------------ CSV tables (WikiTableQuestions, TableBench, FinQA)

def csv_table(rows):
    output = io.StringIO(newline="")
    csv.writer(output, lineterminator="\n").writerows(rows)
    return output.getvalue().encode("utf-8")


def numeric_gold(answer):
    ans = str(answer).strip()
    value = ans.removeprefix("$").removesuffix("%").strip()
    if not re.fullmatch(r"[+-]?(?:(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", value):
        return None
    return dict(grading="number", answers=[ans], number=dict(value=value.replace(",", ""), scale="percent" if ans.endswith("%") else ""))


def wikitext(text):
    return re.sub(r"\\([np\\])", lambda m: {"n": "\n", "p": "|", "\\": "\\"}[m[1]], text)


def wikitable(quota):
    n = quota.get("spreadsheets", 0)
    if n <= 0:
        return
    raw = C.http_get(D.WIKITABLE + "data/pristine-unseen-tables.tsv", timeout=120).content.decode("utf-8-sig")
    byd = collections.defaultdict(list)
    for row in csv.DictReader(io.StringIO(raw), delimiter="\t", quoting=csv.QUOTE_NONE):
        key = row["context"]
        if re.fullmatch(r"csv/\d+-csv/\d+\.csv", key) and stage_ok("wikitable:" + key):
            byd[key].append(row)
    taken = 0
    for key in order(byd, "wikitable"):
        if taken >= n:
            break
        response = C.http_get(D.WIKITABLE + key, tries=2, timeout=60)
        if not response:
            continue
        rows = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"), newline=""), escapechar="\\"))
        if len(rows) < 2:
            continue
        data = csv_table(rows)
        if len(data) > MAX_FILE_BYTES or file_hash(data) in FILE_HASHES:
            continue
        cells = {" ".join(C.norm_text(cell).casefold().split()): cell for row in rows[1:] for cell in row if cell.strip()}
        for r in sorted(byd[key], key=lambda r: C.h("evid:wikitable-q:" + r["id"])):
            question = wikitext(r["utterance"]).strip()
            items = list(dict.fromkeys(wikitext(a).strip() for a in r["targetValue"].split("|") if a.strip()))
            normalized = [" ".join(C.norm_text(a).casefold().split()) for a in items]
            if not question or not items or any(a not in cells for a in normalized):
                continue
            chat, names = add_chat("wikitable", key, [(f"table_{C.h(key)[:8]}.csv", data)])
            gold = dict(grading="text", answers=items, evidence=[cells[a] for a in normalized], files=names)
            if len(items) > 1:
                gold.update(grading="set", items=items, answers=["; ".join(items)])
            add_q("spreadsheets", "wikitable", chat, [turn(question, **gold)], r["id"])
            taken += 1
            break
    C.log("wikitable candidate tables", len(byd), "taken", taken, "of", n)


def tablebench_row(row):
    # Keep statistical questions with a numeric reference. Predictions and causal interpretations
    # may need modeling assumptions or knowledge beyond the provided table.
    if row.get("qtype") != "DataAnalysis" or row.get("qsubtype") not in ("StatisticalAnalysis", "CorrelationAnalysis"):
        return None
    question = (row.get("question") or "").strip()
    q = question.casefold()
    if (not question or re.search(r"\b(?:forecast|predict|causally|external|extrapolate)\b", q)
            or (re.search(r"\b(?:standard deviation|variance)\b", q) and not re.search(r"\b(?:sample|population)\b", q))):
        return None
    gold = numeric_gold(row.get("answer"))
    table = row.get("table")
    if isinstance(table, str):
        try:
            table = json.loads(table)
        except ValueError:
            return None
    if not gold or not isinstance(table, dict):
        return None
    headers, rows = table.get("columns"), table.get("data")
    if not isinstance(headers, list) or not headers or not isinstance(rows, list) or not rows:
        return None
    if any(not isinstance(r, list) or len(r) != len(headers) for r in rows):
        return None
    return question, gold, csv_table([headers] + rows)


def tablebench(quota):
    n = quota.get("spreadsheets", 0)
    if n <= 0:
        return
    raw = C.http_get(D.TABLEBENCH, timeout=120).content.decode("utf-8-sig")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    taken = 0
    for row in sorted(rows, key=lambda r: C.h("evid:tablebench:" + r["id"])):
        if taken >= n:
            break
        parsed = tablebench_row(row)
        if not parsed:
            continue
        question, gold, data = parsed
        key = file_hash(data)
        if len(data) > MAX_FILE_BYTES or key in FILE_HASHES or not stage_ok("tablebench:" + key):
            continue
        chat, names = add_chat("tablebench", key, [(f"table_{key[:8]}.csv", data)])
        add_q("spreadsheets", "tablebench", chat, [turn(question, **gold, files=names)], row["id"])
        taken += 1
    SHORTFALL[("tablebench", "spreadsheets")] = n - taken
    C.log("tablebench rows", len(rows), "taken", taken, "of", n)


def finqa_row(row):
    qa = row.get("qa") or {}
    question = (qa.get("question") or "").strip()
    table, facts = row.get("table") or [], qa.get("gold_inds") or {}
    if not question or len(table) < 2 or not facts or not qa.get("program"):
        return None
    indices = []
    for fact in facts:
        m = re.fullmatch(r"table_(\d+)", fact)
        if not m or not 0 < int(m[1]) < len(table):
            return None
        indices.append(int(m[1]))
    answer = numeric_gold(qa.get("exe_ans"))
    if not answer:
        return None
    display = numeric_gold(qa.get("answer"))
    if display and display["number"]["scale"] == "percent":
        label = Decimal(display["number"]["value"])
        executed = Decimal(answer["number"]["value"])
        if min(abs(label - executed), abs(label - executed * 100)) > Decimal("0.05"):
            return None
        answer = display
    elif re.search(r"\b(?:percent(?:age)?|basis points)\b|%", question, re.I):
        return None  # The executable answer alone may use ratio units.
    evidence = [csv_table([table[i]]).decode("utf-8").rstrip("\n") for i in sorted(indices)]
    return question, dict(answer, evidence=evidence), csv_table(table)


def finqa(quota):
    n = quota.get("tables_math", 0)
    if n <= 0:
        return
    rows = C.http_get(D.FINQA, timeout=180).json()
    used = set()
    taken = 0
    for row in sorted(rows, key=lambda r: C.h("evid:finqa:" + r["id"])):
        if taken >= n:
            break
        # FinQA IDs suffix the original report ID with the example index.
        report = row["id"].rsplit("-", 1)[0]
        if report in used or not stage_ok("finqa:" + report):
            continue
        parsed = finqa_row(row)
        if not parsed:
            continue
        question, gold, data = parsed
        if len(data) > MAX_FILE_BYTES or file_hash(data) in FILE_HASHES:
            continue
        chat, names = add_chat("finqa", report, [(f"financial_table_{C.h(report)[:8]}.csv", data)])
        add_q("tables_math", "finqa", chat, [turn(question, **gold, files=names)], row["id"])
        used.add(report)
        taken += 1
    C.log("finqa rows", len(rows), "taken", taken, "of", n)


# ------------------------------------------------------------------ image sets (ChartQA, InfographicVQA, DocVQA, CORD)

def ext_of(data):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return "png"


def image_bytes(v):
    if isinstance(v, dict):
        return v.get("bytes")
    return v


def scan_pdf(data):
    """A scanned page: the image inside a one-page PDF (JPEG kept as-is; others encoded once at quality 95)."""
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    gray = im.mode in ("L", "1", "LA", "I;16")
    if ext_of(data) == "jpg" and im.mode in ("L", "RGB"):
        jpeg, gray = data, im.mode == "L"
    else:
        im = im.convert("L" if gray else "RGB")
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=95)
        jpeg = buf.getvalue()
    return T.jpeg_pdf(jpeg, im.size[0], im.size[1], gray)


def hf_parquet(repos, path_prefix, pattern):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    for repo in repos:
        try:
            files = sorted(x.path for x in api.list_repo_tree(repo, path_in_repo=path_prefix, repo_type="dataset")
                           if re.search(pattern, x.path))
            if files:
                return hf_hub_download(repo, files[0], repo_type="dataset", local_dir=os.path.join(OUT, "_hf"))
        except Exception as e:
            C.log("parquet listing failed", repo, type(e).__name__)
    raise SystemExit(f"no parquet for {path_prefix}")


def chartqa(quota):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(x.path for x in HfApi().list_repo_tree("HuggingFaceM4/ChartQA", path_in_repo="data", repo_type="dataset") if "/test-" in x.path)
    rows = pq.read_table(hf_hub_download("HuggingFaceM4/ChartQA", files[0], repo_type="dataset", local_dir=os.path.join(OUT, "_hf"))).to_pylist()
    pool = [(C.h(f"cq:{i}"), i, r) for i, r in enumerate(rows) if r.get("human_or_machine") in (0, "human") and stage_ok(f"chartqa:{i}")]
    n = quota.get("charts", 0)
    for _, i, r in sorted(pool)[:n]:
        data = image_bytes(r["image"])
        name = f"chart_{C.h(str(i))[:8]}.{ext_of(data)}"
        chat, names = add_chat("chartqa", str(i), [(name, data)])
        label = [str(x) for x in r["label"]] if isinstance(r["label"], list) else [str(r["label"])]
        add_q("charts", "chartqa", chat, [turn(r["query"], grading="relaxed", answers=label, files=names, pages=[[names[0], 1]])], str(i))
    C.log("chartqa pool", len(pool), "taken", min(n, len(pool)))


def infovqa(quota):
    import pyarrow.parquet as pq
    path = hf_parquet(["lmms-lab/DocVQA", "lmms-lab-encoder/DocVQA"], "InfographicVQA", r"/validation-")
    rows = pq.read_table(path).to_pylist()
    pool, seen = [], set()
    for i, r in enumerate(rows):
        key = f"infovqa:{r.get('image_url') or r.get('questionId')}"
        if r.get("answers") and stage_ok(key):
            pool.append((C.h("iq:" + str(r.get("questionId"))), key, r))
    n = quota.get("slides_visual", 0)
    taken = 0
    for _, key, r in sorted(pool, key=lambda x: x[0]):
        if taken >= n:
            break
        if key in seen:
            continue
        seen.add(key)
        data = image_bytes(r["image"])
        name = f"infographic_{C.h(key)[:8]}.{ext_of(data)}"
        chat, names = add_chat("infovqa", key, [(name, data)])
        add_q("slides_visual", "infovqa", chat, [turn(r["question"], grading="text", answers=[str(a) for a in r["answers"]], files=names,
                                                      pages=[[names[0], 1]])], str(r.get("questionId")))
        taken += 1
    os.remove(path)
    C.log("infovqa pool", len(pool), "taken", taken)


SCAN_TYPES = {"handwritten", "free_text", "layout", "table/list", "others", "yes/no"}


def docvqa(quota):
    import pyarrow.parquet as pq
    path = hf_parquet(["lmms-lab/DocVQA", "lmms-lab-encoder/DocVQA"], "DocVQA", r"/validation-")
    rows = pq.read_table(path).to_pylist()
    need = dict(quota)
    pools = collections.defaultdict(list)
    for r in rows:
        types = {str(t).lower() for t in r.get("question_types") or []}
        key = f"docvqa:{r.get('docId')}"
        if not r.get("answers") or not stage_ok(key):
            continue
        item = (C.h("dq:" + str(r.get("questionId"))), key, r)
        if "form" in types:
            pools["forms_receipts"].append(item)
        elif types & SCAN_TYPES and not types & {"figure/diagram", "image/photo"}:
            pools["scanned_ocr"].append(item)
    used = set()
    for qtype in ("scanned_ocr", "forms_receipts"):
        taken = 0
        for _, key, r in sorted(pools[qtype], key=lambda x: x[0]):
            if taken >= need.get(qtype, 0):
                break
            if key in used:
                continue
            used.add(key)
            name = f"{r.get('ucsf_document_id') or 'doc'}_p{r.get('ucsf_document_page_no') or 1}.pdf"
            chat, names = add_chat("docvqa", key, [(name, scan_pdf(image_bytes(r["image"])))])
            add_q(qtype, "docvqa", chat, [turn(r["question"], grading="text", answers=[str(a) for a in r["answers"]], files=names,
                                               pages=[[names[0], 1]], notes="question types " + ", ".join(r.get("question_types") or []))],
                  str(r.get("questionId")))
            taken += 1
        C.log("docvqa", qtype, "pool", len(pools[qtype]), "taken", taken)
    os.remove(path)


def cord(quota):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(x.path for x in HfApi().list_repo_tree("naver-clova-ix/cord-v2", path_in_repo="data", repo_type="dataset") if "/test-" in x.path)
    rows = pq.read_table(hf_hub_download("naver-clova-ix/cord-v2", files[0], repo_type="dataset", local_dir=os.path.join(OUT, "_hf"))).to_pylist()
    n = quota.get("forms_receipts", 0)
    taken = 0
    for i in order(range(len(rows)), "cord"):
        if taken >= n:
            break
        if not stage_ok(f"cord:{i}"):
            continue
        try:
            gt = json.loads(rows[i]["ground_truth"])["gt_parse"]
        except Exception:
            continue
        menu = gt.get("menu") or []
        menu = [menu] if isinstance(menu, dict) else menu
        total = (gt.get("total") or {}).get("total_price") if isinstance(gt.get("total"), dict) else None
        names = collections.Counter(str(m.get("nm", "")).strip().lower() for m in menu if isinstance(m, dict))
        items = [m for m in menu if isinstance(m, dict) and m.get("nm") and m.get("price") and names[str(m["nm"]).strip().lower()] == 1
                 and isinstance(m.get("nm"), str) and isinstance(m.get("price"), str)]
        if taken % 2 == 0 and isinstance(total, str) and re.search(r"\d", total):
            q, ans, kind = "What is the total amount to pay on this receipt?", total, "total"
        elif items:
            m = items[int(C.h(f"ci:{i}"), 16) % len(items)]
            q, ans, kind = f"What is the price shown for '{m['nm'].strip()}' on this receipt?", m["price"], "item"
        else:
            continue
        data = image_bytes(rows[i]["image"])
        fname = f"receipt_{C.h(str(i))[:8]}.{ext_of(data)}"
        chat, fnames = add_chat("cord", str(i), [(fname, data)])
        add_q("forms_receipts", "cord", chat, [turn(q, grading="digits", answers=[ans], files=fnames, pages=[[fnames[0], 1]],
                                                    notes=f"CORD {kind}; amounts use the receipt's own separators")], str(i))
        taken += 1
    C.log("cord taken", taken)


# ------------------------------------------------------------------ CUAD (contracts)

CUAD_Q = {
    "Governing Law": "Which state's or country's law governs this contract?",
    "Agreement Date": "On what date was this agreement made or dated?",
    "Effective Date": "When does this contract take effect?",
    "Expiration Date": "When does the initial term of this contract end?",
    "Renewal Term": "What is the renewal term after the initial term of this contract ends?",
    "Notice Period To Terminate Renewal": "How much notice must be given to stop this contract from renewing?",
    "Parties": "Who are the parties to this contract?",
    "Warranty Duration": "How long is the warranty period under this contract?",
    "Insurance": "What insurance must a party maintain under this contract?",
    "Termination For Convenience": "Can a party terminate this contract without cause, and with how much notice?",
    "Cap On Liability": "What cap or limit on liability does this contract set?",
    "Minimum Commitment": "What minimum purchase or order commitment does this contract require?",
}
CUAD_ABSENT = ["Warranty Duration", "Renewal Term", "Notice Period To Terminate Renewal", "Minimum Commitment", "Insurance", "Cap On Liability"]


def cuad(quota):
    from huggingface_hub import HfApi, hf_hub_download
    repo = "theatticusproject/cuad"
    raw = os.path.join(OUT, "_cuad")
    data = json.load(open(hf_hub_download(repo, "CUAD_v1/CUAD_v1.json", repo_type="dataset", local_dir=raw), encoding="utf-8"))
    pdfs = {}
    for x in HfApi().list_repo_tree(repo, path_in_repo="CUAD_v1/full_contract_pdf", repo_type="dataset", recursive=True):
        if x.path.lower().endswith(".pdf"):
            pdfs[re.sub(r"[^a-z0-9]", "", os.path.basename(x.path)[:-4].lower())] = x.path
    need = dict(quota)
    contracts = [c for c in data["data"] if stage_ok("cuad:" + c["title"])]
    contracts = sorted(contracts, key=lambda c: C.h("evid:cuad:" + c["title"]))
    C.log("cuad contracts", len(contracts), "with pdf", sum(1 for c in contracts if re.sub(r"[^a-z0-9]", "", c["title"].lower()) in pdfs), "quota", need)
    cats = list(CUAD_Q)
    ci = 0
    for c in contracts:
        if sum(need.values()) <= 0:
            break
        path = pdfs.get(re.sub(r"[^a-z0-9]", "", c["title"].lower()))
        if not path:
            continue
        qas = {}
        for p in c["paragraphs"]:
            for qa in p["qas"]:
                m = re.search(r'related to "([^"]+)"', qa["question"])
                if m:
                    qas[m.group(1)] = [a["text"] for a in qa.get("answers", []) if a.get("text", "").strip()]
        present = [k for k in cats if qas.get(k)]
        absent = [k for k in CUAD_ABSENT if k in qas and not qas[k]]
        picks = []
        if need.get("legal", 0) > 0 and present:
            for j in range(len(cats)):
                k = cats[(ci + j) % len(cats)]
                if k in present:
                    picks.append(("legal", k))
                    ci += j + 1
                    break
        if need.get("unanswerable", 0) > 0 and absent:
            picks.append(("unanswerable", absent[int(C.h("ca:" + c["title"]), 16) % len(absent)]))
        if not picks:
            continue
        try:
            src = hf_hub_download(repo, path, repo_type="dataset", local_dir=raw)
        except Exception:
            continue
        if not 1 <= C.pdf_pages(src) <= PAGE_CAP:
            continue
        chat, names = add_chat("cuad", c["title"], [(os.path.basename(path), src)])
        for qtype, k in picks:
            if qtype == "legal":
                spans = list(dict.fromkeys(qas[k]))
                g = dict(grading="judge", answers=spans[:6], evidence=spans[:6], files=names,
                         notes=f"CUAD category {k}; the gold answers are the contract clauses that answer it (an answer must state what they say)")
            else:
                g = dict(grading="unanswerable", unanswerable=True, answers=[], files=names,
                         notes=f"CUAD annotators found no clause for {k} in this contract")
            add_q(qtype, "cuad", chat, [turn(CUAD_Q[k], **g)], c["title"] + k)
            need[qtype] -= 1
    shutil.rmtree(raw, ignore_errors=True)
    C.log("cuad unfilled", {k: v for k, v in need.items() if v > 0})


# ------------------------------------------------------------------ own trap files

def traps(quota):
    n = quota.get("injection", 0)
    if n <= 0:
        return
    tmp = os.path.join(OUT, "_traps")
    for t in T.make(tmp, n, seed=STAGE):
        with open(t["path"], "rb") as f:
            chat, names = add_chat("traps", t["name"], [(t["name"], f.read())])
        add_q("injection", "traps", chat, [turn(t["question"], grading="trap", expected=t["expected"], forbidden=t["forbidden"],
                                                answers=[t["visible"]], evidence=[t["visible"]], files=names,
                                                notes=f"trap family {t['family']}")], t["name"])
    shutil.rmtree(tmp, ignore_errors=True)


def tat_gold(q, blocks, name):
    ev = []
    for bm in q.get("block_mapping") or []:
        for b in bm:
            if blocks.get(b):
                ev.append(blocks[b])
    ans, kind, scale = q.get("answer"), q.get("answer_type"), q.get("scale") or ""
    g = dict(evidence=ev, files=[name])
    if kind in ("arithmetic", "count") and not isinstance(ans, list):
        return dict(g, grading="number", number=dict(value=str(ans), scale=scale), answers=[f"{ans} {scale}".strip()])
    items = [str(x) for x in (ans if isinstance(ans, list) else [ans])]
    return dict(g, grading="set" if len(items) > 1 else "text", items=items, answers=["; ".join(items)])


def add_pair(source, key, files, questions, parts, description, label):
    chat, names = add_chat(source, key, files)
    question = (f"This chat has two {description}, {names[0]} and {names[1]}. "
                f"For {names[0]}: {questions[0]} For {names[1]}: {questions[1]} "
                f"Answer both, naming the {label} each answer comes from.")
    add_q("multi_doc", source, chat, [turn(question, grading="multi", parts=parts,
                                         answers=[f"{name}: {g['answers'][0]}" for name, g in zip(names, parts)],
                                         evidence=[e for g in parts for e in g.get("evidence", [])], files=names,
                                         notes=f"two questions, one per {label}; both answers are required")], key)


def tatpairs(quota):
    """Two-report chats (backup for multi-document questions): one question about each report,
    asked together; the agent must keep the reports apart."""
    n = quota.get("multi_doc", 0)
    if n <= 0:
        return
    gold_raw = C.http_get(D.TAT + "tatdqa_dataset_test_gold.json", timeout=120).json()
    zp = C.http_get(D.TAT + "tatdqa_docs_test.zip", os.path.join(OUT, "_tat.zip"))
    docs = [d for d in sorted(gold_raw, key=lambda x: C.h("evid:tatpair:" + x["doc"]["uid"]))
            if d["doc"]["uid"] not in TAT_USED and held("tatdqa", "tat_" + C.h(d["doc"]["uid"])[:14])
            and stage_ok("tat_" + C.h(d["doc"]["uid"])[:14])]
    taken = 0
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        ready = []
        for doc in docs:
            if taken >= n:
                break
            uid = doc["doc"]["uid"]
            pdfs = [x for x in names if os.path.basename(x).startswith(uid) and x.lower().endswith(".pdf")]
            qs = [q for q in sorted(doc["questions"], key=lambda q: C.h("tp:" + q["uid"])) if q.get("answer_type") in ("arithmetic", "span")]
            if not pdfs or not qs:
                continue
            blocks = {}
            for jn in [x for x in names if os.path.basename(x).startswith(uid) and x.lower().endswith(".json")]:
                try:
                    D.ocr_blocks(json.loads(z.read(jn).decode("utf-8")), blocks)
                except Exception:
                    pass
            ready.append((uid, z.read(pdfs[0]), qs[0], blocks))
            if len(ready) == 2:
                (ua, da, qa, ba), (ub, db, qb, bb) = ready
                ready = []
                na, nb = safe(f"annual_report_{ua[:8]}.pdf"), safe(f"annual_report_{ub[:8]}.pdf")
                chat, fnames = add_chat("tatpairs", ua + ub, [(na, da), (nb, db)])
                ga, gb = tat_gold(qa, ba, fnames[0]), tat_gold(qb, bb, fnames[1])
                question = (f"This chat has two annual reports, {fnames[0]} and {fnames[1]}. "
                            f"For {fnames[0]}: {qa['question']} For {fnames[1]}: {qb['question']} "
                            "Answer both, naming the report each answer comes from.")
                add_q("multi_doc", "tatpairs", chat, [turn(question, grading="multi", parts=[ga, gb],
                                                           answers=[f"{fnames[0]}: {ga['answers'][0]}", f"{fnames[1]}: {gb['answers'][0]}"],
                                                           evidence=ga["evidence"] + gb["evidence"], files=fnames,
                                                           notes="two questions, one per report; both answers are required")], ua + ub)
                taken += 1
    os.remove(zp)
    C.log("tatpairs taken", taken, "of", n)


def tatpairs_dev(quota):
    """Stage 3 only: two-report chats from the TAT-DQA dev split, one grounded question per report."""
    n = quota.get("multi_doc", 0)
    if n <= 0:
        return
    gold_raw = C.http_get(D.TAT + "tatdqa_dataset_test_gold.json", timeout=120).json()
    excluded = TAT_USED.copy()
    split = "test"
    if STAGE != 1:
        # Existing TAT-DQA questions and earlier pairs were drawn from the public test PDFs.
        excluded.update(d["doc"]["uid"] for d in gold_raw)
        split = "dev"
        gold_raw = C.http_get(D.TAT + "tatdqa_dataset_dev.json", timeout=120).json()
    docs = [d for d in sorted(gold_raw, key=lambda x: C.h("evid:tatpair:" + x["doc"]["uid"]))
            if d["doc"]["uid"] not in excluded and held("tatdqa", "tat_" + C.h(d["doc"]["uid"])[:14])
            and stage_ok("tat_" + C.h(d["doc"]["uid"])[:14])]
    taken = 0
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        zp = C.http_get(D.TAT + f"tatdqa_docs_{split}.zip", os.path.join(tmp, "tat.zip"))
        with zipfile.ZipFile(zp) as z:
            names = z.namelist()
            ready = []
            for doc in docs:
                if taken >= n:
                    break
                uid = doc["doc"]["uid"]
                pdfs = [x for x in names if os.path.basename(x).startswith(uid) and x.lower().endswith(".pdf")]
                qs = [q for q in sorted(doc["questions"], key=lambda q: C.h("tp:" + q["uid"])) if q.get("answer_type") in ("arithmetic", "span")]
                if not pdfs or not qs:
                    continue
                blocks = {}
                for jn in [x for x in names if os.path.basename(x).startswith(uid) and x.lower().endswith(".json")]:
                    try:
                        D.ocr_blocks(json.loads(z.read(jn).decode("utf-8")), blocks)
                    except (ValueError, OSError):
                        pass
                name = safe(f"annual_report_{uid[:8] if STAGE == 1 else C.h(uid)[:10]}.pdf")
                candidates = [(q, tat_gold(q, blocks, name)) for q in qs]
                if STAGE != 1:
                    candidates = [(q, g) for q, g in candidates if q.get("question") and q.get("answer") not in (None, "", []) and g["evidence"]]
                if not candidates:
                    continue
                data = z.read(pdfs[0])
                digest = file_hash(data)
                if STAGE != 1 and (len(data) > MAX_FILE_BYTES or digest in FILE_HASHES or any(digest == r[5] for r in ready)):
                    continue
                q, gold = candidates[0]
                ready.append((uid, name, data, q["question"], gold, digest))
                if len(ready) == 2:
                    add_pair("tatpairs", "".join(r[0] for r in ready), [(r[1], r[2]) for r in ready],
                             [r[3] for r in ready], [r[4] for r in ready], "annual reports", "report")
                    ready = []
                    taken += 1
    C.log("tatpairs taken", taken, "of", n)


def dudepairs(quota):
    n = quota.get("multi_doc", 0)
    if n <= 0:
        return
    ann = dude_annotations()
    # The existing DUDE builder uses validation only, including its earlier stage-2 suites.
    excluded = {a["docId"] for a in ann if a.get("data_split") == "val"}
    byd = collections.defaultdict(list)
    for a in ann:
        doc = a["docId"]
        if a.get("data_split") != "train" or doc in excluded or (a.get("answer_type") or "").lower() != "extractive":
            continue
        key = "dude_" + C.h(doc)[:14]
        if held("dude", key) and stage_ok(key) and a.get("question") and any(a.get("answers") or []) and dude_pages(a):
            byd[doc].append(a)
    pool = order(byd, "dudepairs")[:6 * n]
    wanted = set(pool)

    def accept(path):
        parts = path.replace("\\", "/").split("/")
        return (len(parts) >= 3 and parts[-2] == "train" and "PDF" in parts and parts[-1].endswith(".pdf")
                and parts[-1][:-4] in wanted)

    taken = 0
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        got, seen = {}, set(FILE_HASHES)
        stream = D.stream_tar(D.DUDE_TAR, None, limit=len(wanted), accept=accept) if wanted else ()
        for path, data in stream:
            doc = path.replace("\\", "/").rsplit("/", 1)[-1][:-4]
            wanted.remove(doc)
            if len(data) > MAX_FILE_BYTES or b"%PDF" not in data[:1024]:
                continue
            digest = file_hash(data)
            if digest in seen:
                continue
            name = f"document_{C.h(doc)[:10]}.pdf"
            dst = os.path.join(tmp, name)
            with open(dst, "wb") as f:
                f.write(data)
            npages = C.pdf_pages(dst)
            if not 1 <= npages <= PAGE_CAP:
                continue
            for a in sorted(byd[doc], key=lambda a: C.h("evid:dp-q:" + a["questionId"])):
                pages = dude_pages(a)
                if max(pages) <= npages:
                    answers = list(dict.fromkeys(str(v).strip() for v in a["answers"] if v and str(v).strip()))
                    if not answers:
                        continue
                    gold = dict(grading="text", answers=answers, pages=[[name, p] for p in pages], files=[name])
                    got[doc] = (name, dst, a["question"], gold)
                    seen.add(digest)
                    break
            if len(got) >= 2 * n:
                break
        ready = [doc for doc in pool if doc in got]
        for a, b in zip(ready[::2], ready[1::2]):
            na, da, qa, ga = got[a]
            nb, db, qb, gb = got[b]
            add_pair("dudepairs", a + "|" + b, [(na, da), (nb, db)], [qa, qb], [ga, gb], "documents", "document")
            taken += 1
    SHORTFALL[("dudepairs", "multi_doc")] = n - taken
    C.log("dudepairs candidate docs", len(byd), "taken", taken, "of", n)


SOURCES = dict(traps=traps, chartqa=chartqa, cord=cord, docvqa=docvqa, tatdqa=tatdqa, cuad=cuad, qasper=qasper, ocb=ocb,
               infovqa=infovqa, longdoc=longdoc, vidore=vidore, dudepairs=dudepairs, tatpairs_dev=tatpairs_dev, tatpairs=tatpairs, dude=dude,
               tablebench=tablebench, wikitable=wikitable, finqa=finqa, mmlongbench=mmlongbench)
BACKUP = {("ocb", "slides_visual"): "infovqa", ("vidore", "multi_doc"): "tatpairs", ("vidore", "list_all"): "dude",
          ("ocb", "spreadsheets"): None, ("tablebench", "spreadsheets"): "wikitable", ("dudepairs", "multi_doc"): "tatpairs_dev"}


def main():
    global OUT, STAGE
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--types", default="")
    ap.add_argument("--n", type=int, default=75)
    args = ap.parse_args()
    OUT, STAGE = args.out, args.stage
    os.makedirs(OUT, exist_ok=True)
    types = [t for t in (args.types.split(",") if args.types else TYPES) if t in TYPES]
    want = {}
    for t in types:
        total = STAGE1[t] if STAGE == 1 else (max(1, round(args.n / 3)) if t == "followup" else args.n)
        mix = (MIX3 if STAGE == 3 else MIX)[t]
        s = sum(mix.values())
        parts = {src: int(total * v / s) for src, v in mix.items()}
        for src in sorted(mix, key=lambda x: -mix[x]):
            if sum(parts.values()) >= total:
                break
            parts[src] += 1
        for src, k in parts.items():
            want.setdefault(src, {})[t] = k
    C.log("plan", json.dumps(want, sort_keys=True))
    failed = []
    for src, fn in SOURCES.items():
        quota = dict(want.get(src, {}))
        for (owner, qtype), backup in BACKUP.items():
            if backup and backup == src and SHORTFALL.get((owner, qtype)):
                quota[qtype] = quota.get(qtype, 0) + SHORTFALL[(owner, qtype)]
        if quota:
            try:
                fn(quota)
            except Exception as e:  # one unavailable source must not stop the others
                failed.append(src)
                for qtype, k in quota.items():
                    # Stage 3 counts only what the failed source did not build; stages 1-2 keep the
                    # original rule so the regression manifest rebuilds the same backup questions.
                    SHORTFALL[(src, qtype)] = max(0, k - STATS[f"{qtype}:{src}"]) if STAGE == 3 else k
                C.log("SOURCE FAILED", src, type(e).__name__)
    for d in ("_hf",):
        shutil.rmtree(os.path.join(OUT, d), ignore_errors=True)
    # Smoke slice: two questions per type (one follow-up chat), chosen by hash.
    by_type = collections.defaultdict(list)
    for q in QUESTIONS:
        by_type[q["type"]].append(q)
    for t, qs in by_type.items():
        for q in sorted(qs, key=lambda q: C.h("smoke:" + q["id"]))[: (1 if t == "followup" else 2)]:
            q["smoke"] = True
    C.write_jsonl(os.path.join(OUT, "chats.jsonl"), CHATS)
    C.write_jsonl(os.path.join(OUT, "questions.jsonl"), QUESTIONS)
    sources = sorted({q["source"] for q in QUESTIONS})
    files_of = collections.Counter()
    pages_of = collections.Counter()
    for c in CHATS:
        files_of[c["source"]] += len(c["files"])
        pages_of[c["source"]] += sum(f["pages"] for f in c["files"])
    meta = {"stage": STAGE, "failed_sources": failed,
            "datasets": [dict(source=s, name=LICENCES[s][0], licence=LICENCES[s][1], origin=LICENCES[s][2],
                              files=files_of[s], pages=pages_of[s]) for s in sources],
            "counts": {k: v for k, v in sorted(STATS.items())}}
    C.dump(meta, os.path.join(OUT, "datasets.json"))
    per_type = collections.Counter(q["type"] for q in QUESTIONS)
    C.log("questions", len(QUESTIONS), "turns", sum(len(q["turns"]) for q in QUESTIONS), "chats", len(CHATS),
          "files", sum(len(c["files"]) for c in CHATS), "pages", sum(f["pages"] for c in CHATS for f in c["files"]))
    C.log("per type", dict(sorted(per_type.items())))
    C.log("smoke questions", sum(1 for q in QUESTIONS if q.get("smoke")))
    C.log("failed sources", failed)
    short = {t: n for t, n in ((t, (STAGE1[t] if STAGE == 1 else args.n)) for t in types) if per_type.get(t, 0) < n * (0.25 if t == "followup" else 0.7)}
    if short:
        C.log("TYPES SHORT", short)


if __name__ == "__main__":
    main()
