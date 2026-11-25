"""OmniDocBench end to end with the official evaluator (opendatalab/OmniDocBench @ 7ddb8df, quick_match):
text edit distance, table TEDS / TEDS-structure, display-formula edit distance (CDM needs TeX Live and
is not run), reading-order edit distance.

usage: python eval_odb.py run ARM SYSTEM PARSED_DIR ODB_REPO OUT_DIR   (ARM img|pdf, SYSTEM harness|docling)
       python eval_odb.py report OUT_DIR
`run` writes OUT_DIR/<arm>-<system>/ with the evaluator's metric and per-page files (they hold
ground-truth text: research licence, encrypted by the workflow). `report` prints aggregates per page
type and language with paired page bootstrap CIs. A page whose parse failed gets an empty Markdown
file, so failures count against the system."""
import collections
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import docs as D

CFG = """end2end_eval:
  metrics:
    text_block:
      metric: [Edit_dist]
    display_formula:
      metric: [Edit_dist]
    table:
      metric: [TEDS, Edit_dist]
      teds_workers: 3
    reading_order:
      metric: [Edit_dist]
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: {gt}
    prediction:
      data_path: {pred}
    match_method: quick_match
    match_workers: 3
    quick_match_truncated_timeout_sec: 300
    match_timeout_sec: 420
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
"""
TYPES = {"academic_literature": "paper", "book": "book", "exam_paper": "exam", "PPT2PDF": "slides", "newspaper": "newspaper",
         "magazine": "magazine", "research_report": "financial report", "colorful_textbook": "textbook", "note": "notes",
         "historical_document": "historical"}
ELEMENTS = ("text_block", "display_formula", "reading_order")


def run(arm, system, parsed, repo, out):
    man = [m for m in C.jsonl(os.path.join(C.set_dir("odb"), "manifest.jsonl")) if m["arm"] == arm]
    gt = C.load(os.path.join(C.set_dir("odb"), "gt.json"))
    work = os.path.abspath(os.path.join(out, "%s-%s" % (arm, system)))
    pred = os.path.join(work, "md")
    os.makedirs(pred, exist_ok=True)
    ok = 0
    for m in man:
        p = os.path.join(parsed, system, m["id"] + ".json")
        md = ""
        if os.path.exists(p):
            try:
                md = D.markdown(D.open_doc(p, system))
                ok += 1
            except Exception as e:
                C.log("export error", type(e).__name__)
        with open(os.path.join(pred, os.path.splitext(m["img"])[0] + ".md"), "w", encoding="utf-8") as f:
            f.write(md)
    keep = {m["img"] for m in man}
    sub = [p for p in gt if p["page_info"]["image_path"] in keep]
    gtp = os.path.join(work, "gt.json")
    C.dump(sub, gtp)
    C.log("odb", arm, system, "pages", len(sub), "markdown from parse", ok)
    cfg = os.path.join(work, "cfg.yaml")
    with open(cfg, "w") as f:
        f.write(CFG.format(gt=gtp, pred=pred))
    with open(os.path.join(work, "eval.log"), "w") as log:
        rc = subprocess.call([sys.executable, "pdf_validation.py", "--config", cfg], cwd=repo, stdout=log, stderr=subprocess.STDOUT)
    C.log("evaluator exit", rc)
    save = os.path.basename(pred) + "_quick_match"
    res = os.path.join(repo, "result")
    for f in os.listdir(res) if os.path.isdir(res) else []:
        if f.startswith(save) and (f.endswith("_metric_result.json") or f.endswith("_per_page_edit.json") or f.endswith("_per_table_TEDS.json")):
            shutil.copy(os.path.join(res, f), os.path.join(work, f[len(save) + 1:]))
    shutil.rmtree(res, ignore_errors=True)
    shutil.rmtree(pred, ignore_errors=True)
    C.dump(dict(rc=rc, pages=len(sub), parsed=ok), os.path.join(work, "status.json"))


def per_page(work):
    out = {}
    for el in ELEMENTS:
        p = os.path.join(work, el + "_per_page_edit.json")
        out[el] = C.load(p) if os.path.exists(p) else {}
    p = os.path.join(work, "table_per_table_TEDS.json")
    out["table"] = C.load(p) if os.path.exists(p) else {}
    return out


def report(out):
    gt = C.load(os.path.join(C.set_dir("odb"), "gt.json"))
    attr = {p["page_info"]["image_path"]: p["page_info"]["page_attribute"] for p in gt}
    lines = ["## OmniDocBench end to end (official evaluator, quick_match; lower is better for edit distances)", ""]
    summ = {}
    for arm in ("img", "pdf"):
        res = {}
        for system in ("harness", "docling"):
            w = os.path.join(out, "%s-%s" % (arm, system))
            if os.path.isdir(w):
                res[system] = per_page(w)
                st = os.path.join(w, "status.json")
                res[system]["status"] = C.load(st) if os.path.exists(st) else {}
        if len(res) < 2:
            continue
        lines.append("### Input: %s (%s pages; parsed harness %s, docling %s)" % (
            "page images (official protocol)" if arm == "img" else "original single-page PDFs (OmniDocBench v1.0 ori_pdfs)",
            res["harness"]["status"].get("pages"), res["harness"]["status"].get("parsed"), res["docling"]["status"].get("parsed")))
        lines.append("")

        def group(page_name):
            name = page_name
            for _ in range(4):
                for cand in (name, name + ".jpg", name + ".png"):
                    if cand in attr:
                        return attr[cand]
                if "_" not in name:
                    break
                name = name.rsplit("_", 1)[0]
            return {}

        def table_page(k):
            return k
        groups = [("all", lambda a: True)]
        for src, label in TYPES.items():
            groups.append((label, lambda a, s=src: a.get("data_source") == s))
        for lang in ("english", "simplified_chinese", "en_ch_mixed"):
            groups.append(("lang:" + lang, lambda a, l=lang: a.get("language") == l))
        lines.append("| pages | n | text edit (H / D, diff [95% CI]) | reading-order edit (H / D, diff) | formula edit (H / D, diff) | tables n | TEDS (H / D, diff) | TEDS-S (H / D, diff) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for gname, pred in groups:
            row = [gname]
            cells = {}
            npages = None
            for el in ELEMENTS:
                a = {k: v for k, v in res["docling"][el].items() if pred(group(k))}
                b = {k: v for k, v in res["harness"][el].items() if pred(group(k))}
                pr = C.paired(a, b)
                cells[el] = pr
                if el == "text_block":
                    npages = pr["n"] if pr else 0
            ta, tb, sa, sb = {}, {}, {}, {}
            for k, v in res["docling"]["table"].items():
                if pred(group(table_page(k))):
                    ta[k], sa[k] = v.get("TEDS"), v.get("TEDS_structure_only")
            for k, v in res["harness"]["table"].items():
                if pred(group(table_page(k))):
                    tb[k], sb[k] = v.get("TEDS"), v.get("TEDS_structure_only")
            pt, ps = C.paired(ta, tb), C.paired(sa, sb)
            if not npages:
                continue

            def cell(pr):
                if not pr:
                    return "–"
                return "%s / %s, %s" % (C.fmt(pr["b"]), C.fmt(pr["a"]), C.ci(pr["diff"], pr["lo"], pr["hi"]))
            lines.append("| %s | %d | %s | %s | %s | %d | %s | %s |" % (gname, npages, cell(cells["text_block"]), cell(cells["reading_order"]),
                                                                    cell(cells["display_formula"]), pt["n"] if pt else 0, cell(pt), cell(ps)))
            summ["%s|%s" % (arm, gname)] = dict(text=cells["text_block"], order=cells["reading_order"], formula=cells["display_formula"], teds=pt, teds_s=ps)
        lines.append("")
        for system in ("harness", "docling"):
            mr = os.path.join(out, "%s-%s" % (arm, system), "metric_result.json")
            if os.path.exists(mr):
                m = C.load(mr)
                o = {el: (m.get(el, {}).get("all") or {}) for el in ("text_block", "display_formula", "table", "reading_order")}
                lines.append("- official overall %s %s: text %s, formula %s, table TEDS %s / TEDS-S %s / edit %s, reading order %s" % (
                    arm, system, C.fmt((o["text_block"].get("Edit_dist") or {}).get("ALL_page_avg")),
                    C.fmt((o["display_formula"].get("Edit_dist") or {}).get("ALL_page_avg")),
                    C.fmt((o["table"].get("TEDS") or {}).get("all")), C.fmt((o["table"].get("TEDS_structure_only") or {}).get("all")),
                    C.fmt((o["table"].get("Edit_dist") or {}).get("ALL_page_avg")), C.fmt((o["reading_order"].get("Edit_dist") or {}).get("ALL_page_avg"))))
        lines.append("")
    lines.append("Diff = harness minus docling, paired over pages (tables: over gold tables) present in both; for edit distances negative is better, for TEDS positive is better.")
    C.dump(summ, os.path.join(out, "odb-summary.json"))
    C.summary_out("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:7])
    else:
        report(sys.argv[2])
