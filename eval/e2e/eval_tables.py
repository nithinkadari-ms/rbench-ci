"""Tables end to end on government PDFs with cell-level gold (KDD bundle: ICDAR-2013 corrected, US/EU
government documents, full PDFs; Table-BRGM, French geological survey reports, the gold pages).
Every gold table is looked up among the tables each system produced on that page (best word overlap);
a gold table with no predicted table on its page scores 0. TEDS and TEDS-structure from OmniDocBench's
evaluator code (table_metric.TEDS).

usage: python eval_tables.py PARSED_DIR ODB_REPO OUT_DIR"""
import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import docs as D


def dims(html):
    from lxml import html as LH
    t = LH.fromstring(html)
    rows = t.findall(".//tr")
    grid = collections.defaultdict(int)
    nr = 0
    for r, tr in enumerate(rows):
        c = 0
        for cell in tr:
            if cell.tag not in ("td", "th"):
                continue
            while grid[(r, c)]:
                c += 1
            rs, cs = int(cell.get("rowspan", 1) or 1), int(cell.get("colspan", 1) or 1)
            for a in range(rs):
                for b in range(cs):
                    grid[(r + a, c + b)] = 1
            c += cs
        nr = max(nr, r + 1)
    nc = 1 + max((k[1] for k, v in grid.items() if v), default=-1)
    return nr, nc


def main():
    parsed, repo, out = sys.argv[1:4]
    import importlib.util
    spec = importlib.util.spec_from_file_location("odb_table_metric", os.path.join(repo, "src", "metrics", "table_metric.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    TEDS = mod.TEDS
    full, struct = TEDS(structure_only=False), TEDS(structure_only=True)
    gold = C.jsonl(os.path.join(C.set_dir("tables"), "gold.jsonl"))
    rows = []
    cache = {}
    for g in gold:
        gt_html = "<html><body>%s</body></html>" % g["html"]
        gt_tokens = set(C.tokens(" ".join(re.findall(r">([^<]*)<", g["html"]))))
        try:
            gr, gc = dims(g["html"])
        except Exception:
            gr, gc = None, None
        rec = dict(id=g["id"], set=g["set"], page=g["page"], k=g["k"], gold_rows=gr, gold_cols=gc)
        for system in ("harness", "docling"):
            key = (system, g["id"])
            if key not in cache:
                p = os.path.join(parsed, system, g["id"] + ".json")
                try:
                    cache[key] = D.tables(D.open_doc(p, system)) if os.path.exists(p) else None
                except Exception:
                    cache[key] = None
            tabs = cache[key]
            if tabs is None:
                rec[system] = dict(parsed=False, teds=0.0, teds_s=0.0, found=False, shape=False)
                continue
            best = None
            for t in tabs:
                if g["page"] not in t["pages"]:
                    continue
                tt = set(C.tokens(t["text"]))
                ov = len(tt & gt_tokens) / max(1, len(tt | gt_tokens))
                if best is None or ov > best[0]:
                    best = (ov, t)
            if best is None or best[0] < 0.1:
                rec[system] = dict(parsed=True, teds=0.0, teds_s=0.0, found=False, shape=False)
                continue
            t = best[1]
            pred = "<html><body>%s</body></html>" % t["html"]
            try:
                s1 = full.evaluate(pred, gt_html)
                s2 = struct.evaluate(pred, gt_html)
            except Exception:
                s1 = s2 = 0.0
            rec[system] = dict(parsed=True, found=True, overlap=round(best[0], 3), teds=s1, teds_s=s2, rows=t["rows"], cols=t["cols"],
                               shape=(t["rows"], t["cols"]) == (gr, gc))
        rows.append(rec)
    C.write_jsonl(os.path.join(out, "tables-items.jsonl"), rows)
    lines = ["## Tables end to end (whole parse, gold tables looked up on their page)", "",
             "| set | gold tables | found on page (H / D) | TEDS H | TEDS D | TEDS diff [95% CI] | TEDS-S H | TEDS-S D | TEDS-S diff [95% CI] | exact shape (H / D) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for sname in ("all", "icdar2013", "brgm"):
        rs = [r for r in rows if sname == "all" or r["set"] == sname]
        if not rs:
            continue
        key = lambda r: "%s|%s|%s" % (r["id"], r["page"], r["k"])
        a = {key(r): r["docling"]["teds"] for r in rs}
        b = {key(r): r["harness"]["teds"] for r in rs}
        a2 = {key(r): r["docling"]["teds_s"] for r in rs}
        b2 = {key(r): r["harness"]["teds_s"] for r in rs}
        p1, p2 = C.paired(a, b), C.paired(a2, b2)
        fh = sum(1 for r in rs if r["harness"]["found"])
        fd = sum(1 for r in rs if r["docling"]["found"])
        sh = sum(1 for r in rs if r["harness"].get("shape"))
        sd = sum(1 for r in rs if r["docling"].get("shape"))
        lines.append("| %s | %d | %d / %d | %s | %s | %s | %s | %s | %s | %.3f / %.3f |" % (
            sname, len(rs), fh, fd, C.fmt(p1["b"]), C.fmt(p1["a"]), C.ci(p1["diff"], p1["lo"], p1["hi"]), C.fmt(p2["b"]), C.fmt(p2["a"]),
            C.ci(p2["diff"], p2["lo"], p2["hi"]), sh / len(rs), sd / len(rs)))
        summ[sname] = dict(n=len(rs), found_h=fh, found_d=fd, teds=p1, teds_s=p2, shape_h=sh / len(rs), shape_d=sd / len(rs))
    lines.append("")
    lines.append("Financial statements with table gold and source PDFs were not available (FinTabNet ships no page PDFs); TAT-DQA's table questions in the retrieval section cover financial reports indirectly.")
    C.dump(summ, os.path.join(out, "tables-summary.json"))
    C.summary_out("\n".join(lines))


if __name__ == "__main__":
    main()
