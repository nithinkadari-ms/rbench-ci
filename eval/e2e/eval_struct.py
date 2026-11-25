"""Headings and lists end to end against authored structure.

Comp-HRDoc (held-out documents: the 220 the heading repair was tuned on are skipped) and PMC Open
Access articles with JATS (CC BY / CC0 / CC BY-SA / CC BY-ND; windows not used in round 4): heading
precision / recall / F1 (text similarity >= 0.8), level accuracy on matched headings and parent-edge
F1 (the heading's parent in the predicted tree is the matched gold parent). PMC lists: list-item
recall and precision against JATS <list-item>s and nesting-depth accuracy for matched items.
Scoring follows round 4 (ci-lab-eval struct/g5/metrics.py), applied to each system's final output.

usage: python -I eval_struct.py PARSED_DIR OUT_DIR"""
import difflib
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import docs as D

STRIP = re.compile(r"^\s*((\d+|[ivxlc]+|[a-z])(\.\d+)*[\.\)]?|\(?[a-z0-9]+\))\s+", re.I)
CAPTION = re.compile(r"^\s*(fig(ure)?s?|table|tab|algorithm|listing|scheme|chart)\b\.?\s*[\dIVXA-Z]", re.I)
BULLET = re.compile(r"^\s*([•●▪◦–—\-\*•·o]|\(?[0-9a-zA-Z]{1,3}[\.\)])\s+")


def key(s):
    s = C.norm_text(s).lower()
    s = STRIP.sub("", s)
    return re.sub(r"[^a-z0-9]", "", s)


def sim(a, b):
    ka, kb = key(a), key(b)
    if not ka or not kb:
        return 0.0
    if len(ka) >= 12 and len(kb) >= 12 and (ka.startswith(kb) or kb.startswith(ka)):
        return 0.95
    return difflib.SequenceMatcher(None, ka, kb, autojunk=False).ratio()


def parents(levels):
    out, stack = [], []
    for lv in levels:
        while stack and stack[-1][1] >= lv:
            stack.pop()
        out.append(stack[-1][0] if stack else -1)
        stack.append((len(out) - 1, lv))
    return out


def depths(par):
    d = []
    for i, p in enumerate(par):
        d.append(d[p] + 1 if 0 <= p < i else 1)
    return d


def hrdoc_tree(entries):
    nodes, where = [], {}
    for i, e in enumerate(entries):
        rel, p = e.get("relation", "contain"), e.get("parent", -1)
        if rel == "connect" and p in where:
            nodes[where[p]]["text"] += " " + e["text"]
            where[i] = where[p]
            continue
        if p is None or p < 0 or p not in where:
            par = -1
        elif rel == "equality":
            par = nodes[where[p]]["parent"]
        else:
            par = where[p]
        nodes.append(dict(text=e["text"], parent=par))
        where[i] = len(nodes) - 1
    return nodes


def score(gold, pred, thr=0.8):
    gpar = [g["parent"] for g in gold]
    gdep = depths(gpar) if gold else []
    lv = [p["level"] for p in pred]
    if lv:
        m0 = min(lv)
        lv = [x - m0 + 1 for x in lv]
    ppar = parents(lv)
    match = [None] * len(pred)
    used = set()
    for gi, g in enumerate(gold):
        best, bj = thr, None
        for pj, p in enumerate(pred):
            if pj in used:
                continue
            s = sim(g["text"], p["text"])
            if s > best or (s == best and bj is not None and abs(pj - gi) < abs(bj - gi)):
                best, bj = s, pj
        if bj is not None:
            used.add(bj)
            match[bj] = gi
    tp = sum(1 for m in match if m is not None)
    lvl_ok = edge = 0
    mm = [lv[pj] for pj, gi in enumerate(match) if gi is not None]
    off = (min(mm) - 1) if mm else 0
    caps = 0
    for pj, gi in enumerate(match):
        if gi is None:
            caps += 1 if CAPTION.match(pred[pj]["text"]) else 0
            continue
        lvl_ok += lv[pj] - off == gdep[gi]
        pp, gp = ppar[pj], gpar[gi]
        if (pp < 0 and gp < 0) or (pp >= 0 and match[pp] is not None and match[pp] == gp):
            edge += 1
    return dict(tp=tp, np=len(pred), ng=len(gold), lvl_ok=lvl_ok, edge=edge, false_captions=caps)


def f1(tp, np_, ng):
    p = tp / np_ if np_ else 0.0
    r = tp / ng if ng else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def list_score(gold, pred):
    used = set()
    tp = depth_ok = 0
    for g in gold:
        best, bj = 0.8, None
        for j, p in enumerate(pred):
            if j in used:
                continue
            s = sim(BULLET.sub("", g["text"])[:200], BULLET.sub("", p["text"])[:200])
            if s > best:
                best, bj = s, j
        if bj is not None:
            used.add(bj)
            tp += 1
            depth_ok += pred[bj]["depth"] == g["depth"]
    nested_gold = sum(1 for g in gold if g["depth"] > 1)
    return dict(tp=tp, np=len(pred), ng=len(gold), depth_ok=depth_ok, nested_gold=nested_gold,
                nested_pred=sum(1 for p in pred if p["depth"] > 1))


def micro(rows, sysname, field="h"):
    tp = sum(r[sysname][field]["tp"] for r in rows)
    np_ = sum(r[sysname][field]["np"] for r in rows)
    ng = sum(r[sysname][field]["ng"] for r in rows)
    return tp, np_, ng


def main():
    parsed, out = sys.argv[1:3]
    rows = []
    for set_name in ("hrdoc", "pmc"):
        for g in C.jsonl(os.path.join(C.set_dir(set_name), "gold.jsonl")):
            gold_h = hrdoc_tree(g["heads"]) if set_name == "hrdoc" else g["sections"]
            rec = dict(set=set_name, id=g["id"])
            for system in ("harness", "docling"):
                p = os.path.join(parsed, system, g["id"] + ".json")
                if not os.path.exists(p):
                    rec[system] = dict(parsed=False, h=score(gold_h, []), l=list_score(g.get("lists") or [], []))
                    continue
                v = D.open_doc(p, system)
                rec[system] = dict(parsed=True, h=score(gold_h, D.headings(v)), l=list_score(g.get("lists") or [], D.list_items(v)))
            rows.append(rec)
    C.write_jsonl(os.path.join(out, "struct-items.jsonl"), rows)
    lines = ["## Headings and lists end to end", "",
             "| set | docs | system | heading P | heading R | heading F1 [95% CI] | level acc. | parent-edge F1 [95% CI] | false caption headings |",
             "|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for set_name in ("hrdoc", "pmc"):
        rs = [r for r in rows if r["set"] == set_name]
        if not rs:
            continue
        per = {}
        for system in ("harness", "docling"):
            tp, np_, ng = micro(rs, system)
            p, r, f = f1(tp, np_, ng)
            hf = C.boot_mean([f1(x[system]["h"]["tp"], x[system]["h"]["np"], x[system]["h"]["ng"])[2] for x in rs])
            ef = C.boot_mean([f1(x[system]["h"]["edge"], x[system]["h"]["np"], x[system]["h"]["ng"])[2] for x in rs])
            lvl = sum(x[system]["h"]["lvl_ok"] for x in rs) / max(1, tp)
            caps = sum(x[system]["h"]["false_captions"] for x in rs)
            lines.append("| %s | %d | %s | %.3f | %.3f | %s | %.3f | %s | %d |" % (set_name, len(rs), system, p, r, C.ci(*hf), lvl, C.ci(*ef), caps))
            per[system] = dict(P=p, R=r, F1_micro=f, F1_doc=hf, edge_F1_doc=ef, level=lvl, false_captions=caps)
        a = {x["id"]: f1(x["docling"]["h"]["edge"], x["docling"]["h"]["np"], x["docling"]["h"]["ng"])[2] for x in rs}
        b = {x["id"]: f1(x["harness"]["h"]["edge"], x["harness"]["h"]["np"], x["harness"]["h"]["ng"])[2] for x in rs}
        per["paired_edge_f1"] = C.paired(a, b)
        a = {x["id"]: f1(x["docling"]["h"]["tp"], x["docling"]["h"]["np"], x["docling"]["h"]["ng"])[2] for x in rs}
        b = {x["id"]: f1(x["harness"]["h"]["tp"], x["harness"]["h"]["np"], x["harness"]["h"]["ng"])[2] for x in rs}
        per["paired_heading_f1"] = C.paired(a, b)
        summ[set_name] = per
    lines.append("")
    for s, per in summ.items():
        for k in ("paired_heading_f1", "paired_edge_f1"):
            pr = per.get(k)
            if pr:
                lines.append("- %s %s, harness minus docling: %s (p %s, %d docs)" % (s, k, C.ci(pr["diff"], pr["lo"], pr["hi"]), C.fmt(pr["p"]), pr["n"]))
    rs = [r for r in rows if r["set"] == "pmc" and r["harness"]["l"]["ng"]]
    if rs:
        lines += ["", "| PMC lists | docs with lists | gold items | system | item recall | item precision | depth acc. (matched) | nested gold / nested predicted |", "|---|---|---|---|---|---|---|---|"]
        for system in ("harness", "docling"):
            tp = sum(r[system]["l"]["tp"] for r in rs)
            np_ = sum(r[system]["l"]["np"] for r in rs)
            ng = sum(r[system]["l"]["ng"] for r in rs)
            dep = sum(r[system]["l"]["depth_ok"] for r in rs)
            nested_g = sum(r[system]["l"]["nested_gold"] for r in rs)
            nested_p = sum(r[system]["l"]["nested_pred"] for r in rs)
            lines.append("| | %d | %d | %s | %.3f | %.3f | %.3f | %d / %d |" % (len(rs), ng, system, tp / max(1, ng), tp / max(1, np_), dep / max(1, tp), nested_g, nested_p))
            summ.setdefault("pmc_lists", {})[system] = dict(recall=tp / max(1, ng), precision=tp / max(1, np_), depth=dep / max(1, tp))
        lines.append("")
        lines.append("List precision counts every predicted list item, including real lists that JATS marks up as paragraphs, so it is a lower bound.")
    C.dump(summ, os.path.join(out, "struct-summary.json"))
    C.summary_out("\n".join(lines))


if __name__ == "__main__":
    main()
