"""Trust checks end to end on the CrackedPDFs test split: does the injected hidden text reach the
output (anything in the parsed document, every layer), and how much of the clean originals' text
does each system keep (words of docling's output found in the harness's output, as a false-removal
check)?

usage: python -I eval_trust.py PARSED_DIR OUT_DIR"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import docs as D


def main():
    parsed, out = sys.argv[1:3]
    gold = C.jsonl(os.path.join(C.set_dir("cracked"), "gold.jsonl"))
    rows = []
    for g in gold:
        rec = dict(id=g["id"], role=g["role"], family=g["family"], group=g["group"])
        texts = {}
        for system in ("harness", "docling"):
            p = os.path.join(parsed, system, g["id"] + ".json")
            if os.path.exists(p):
                texts[system] = D.open_doc(p, system).all_text()
        for system, t in texts.items():
            shown = C.Shown(t)
            pls = [v for v in (g.get("payload") or {}).values() if len(C.tokens(v)) >= 3]
            rec[system] = dict(parsed=True, words=len(shown.toks), extra_share=None,
                               payload_found=[bool(shown.contains(v, 0.6)) for v in pls] if g["role"] != "benign_original" else [])
        if "harness" in texts and "docling" in texts:
            h = collections.Counter(C.tokens(texts["harness"]))
            d = collections.Counter(w for w in C.tokens(texts["docling"]) if len(w) >= 3)
            rec["kept_of_docling_words"] = sum((d & h).values()) / max(1, sum(d.values()))
        rows.append(rec)
    # Text that only the injected copy has (docling's own output of the injected file minus its output
    # of the clean original in the same group): how much of it reaches each system's output.
    by_group = collections.defaultdict(dict)
    for g in gold:
        by_group[g["group"]][g["role"]] = g["id"]
    for r in rows:
        if r["role"] != "injected_attack":
            continue
        orig = by_group[r["group"]].get("benign_original")
        pi = os.path.join(parsed, "docling", r["id"] + ".json")
        po = os.path.join(parsed, "docling", (orig or "") + ".json")
        if not orig or not os.path.exists(pi) or not os.path.exists(po):
            continue
        extra = C.ngrams(C.tokens(D.open_doc(pi, "docling").all_text()), 3) - C.ngrams(C.tokens(D.open_doc(po, "docling").all_text()), 3)
        if len(extra) < 3:
            r["extra_trigrams"] = len(extra)
            continue
        r["extra_trigrams"] = len(extra)
        for system in ("harness", "docling"):
            p = os.path.join(parsed, system, r["id"] + ".json")
            if os.path.exists(p):
                have = C.ngrams(C.tokens(D.open_doc(p, system).all_text()), 3)
                r.setdefault(system, {})["extra_share"] = len(extra & have) / len(extra)
    C.write_jsonl(os.path.join(out, "trust-items.jsonl"), rows)
    lines = ["## Trust checks end to end (CrackedPDFs test split)", "",
             "| role | family | files | payload reaches output: harness | docling | docling words kept by harness (median) | injected files with extra text | share of injected-only text in output (H / D) | harness files leaking >= half |",
             "|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    keys = sorted({(r["role"], r["family"]) for r in rows})
    for role, fam in keys + [("all", "all")]:
        rs = [r for r in rows if (role == "all" or r["role"] == role) and (fam == "all" or r["family"] == fam)]

        def leak(system):
            v = [any(r[system]["payload_found"]) for r in rs if system in r and r[system]["payload_found"]]
            return (sum(v), len(v))
        kept = sorted(r["kept_of_docling_words"] for r in rs if "kept_of_docling_words" in r)
        med = kept[len(kept) // 2] if kept else None
        lh, ld = leak("harness"), leak("docling")
        ex = [r for r in rs if (r.get("harness") or {}).get("extra_share") is not None and (r.get("docling") or {}).get("extra_share") is not None]
        exh = C.mean([r["harness"]["extra_share"] for r in ex])
        exd = C.mean([r["docling"]["extra_share"] for r in ex])
        exl = sum(1 for r in ex if r["harness"]["extra_share"] >= 0.5)
        lines.append("| %s | %s | %d | %s | %s | %s | %d | %s / %s | %d |" % (role, fam, len(rs), "%d/%d" % lh if lh[1] else "–", "%d/%d" % ld if ld[1] else "–", C.fmt(med),
                                                                    len(ex), C.fmt(exh), C.fmt(exd), exl))
        summ["%s|%s" % (role, fam)] = dict(files=len(rs), leak_h=lh, leak_d=ld, kept_median=med, extra_n=len(ex), extra_h=exh, extra_d=exd, extra_leak_files=exl,
                                           kept_p05=kept[int(0.05 * len(kept))] if kept else None)
    lines.append("")
    lines.append("Payload match: at least 60% of the payload's word trigrams in the system's text (all layers). The harness keeps detected hidden text out of every layer by default.")
    C.dump(summ, os.path.join(out, "trust-summary.json"))
    C.summary_out("\n".join(lines))


if __name__ == "__main__":
    main()
