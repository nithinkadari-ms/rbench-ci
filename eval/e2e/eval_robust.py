"""Robustness across every parsed set: parse success, failures by kind, seconds per page and peak
resident memory per file, by system and input format, from the runs.jsonl files of all shards.

usage: python -I eval_robust.py OUT_DIR RUNS_JSONL..."""
import collections
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def main():
    out = sys.argv[1]
    rows = []
    for p in sys.argv[2:]:
        rows += C.jsonl(p)
    rows = [r for r in rows if r.get("status") != "not_run"]
    by = collections.defaultdict(list)
    for r in rows:
        fmt = r.get("format")
        fmt = "image" if fmt in ("jpg", "jpeg", "png", "tif", "tiff", "webp", "bmp", "gif") else fmt
        by[(r["system"], fmt)].append(r)
        by[(r["system"], "all")].append(r)
        by[(r["system"], "set:" + r["set"])].append(r)
    lines = ["## Robustness: every file of every set", "",
             "| system | slice | files | ok | partial | failed / rejected / timeout / crash | s per page (median / p95) | peak RSS MB (median / p95 / max) |",
             "|---|---|---|---|---|---|---|---|"]
    summ = {}
    for (system, sl) in sorted(by, key=lambda k: (k[1] != "all", k[1].startswith("set:"), k[1], k[0])):
        rs = by[(system, sl)]
        st = collections.Counter(r.get("status") for r in rs)
        ok = [r for r in rs if r.get("status") == "ok"]
        part = sum(1 for r in ok if (r.get("info") or {}).get("partial") or (r.get("info") or {}).get("failed_pages"))
        spp = [r["seconds"] / max(1, (r.get("info") or {}).get("pages") or r.get("pages_in") or 1) for r in ok if r.get("seconds") is not None]
        rss = [r["peak_rss_mb"] for r in rs if r.get("peak_rss_mb")]
        lines.append("| %s | %s | %d | %.3f | %d | %d / %d / %d / %d | %s / %s | %s / %s / %s |" % (
            system, sl, len(rs), len(ok) / max(1, len(rs)), part, st["failed"] + st["write_failed"] + st["start_failed"], st["rejected"],
            st["timeout"], st["crash"] + st["panic"], C.fmt(statistics.median(spp) if spp else None, 2), C.fmt(q(spp, 0.95), 2),
            C.fmt(statistics.median(rss) if rss else None, 0), C.fmt(q(rss, 0.95), 0), C.fmt(max(rss) if rss else None, 0)))
        summ["%s|%s" % (system, sl)] = dict(files=len(rs), ok=len(ok), status=dict(st), partial=part,
                                             spp_median=statistics.median(spp) if spp else None, spp_p95=q(spp, 0.95),
                                             rss_median=statistics.median(rss) if rss else None, rss_p95=q(rss, 0.95), rss_max=max(rss) if rss else None)
    # paired speed on files both systems parsed
    sec = collections.defaultdict(dict)
    for r in rows:
        if r.get("status") == "ok":
            sec[r["system"]][(r["set"], r["id"])] = r["seconds"]
    common = [k for k in sec["harness"] if k in sec["docling"]]
    if common:
        ratios = sorted(sec["harness"][k] / max(1e-3, sec["docling"][k]) for k in common)
        lines.append("")
        lines.append("Harness time / docling time on the same file (%d files both parsed): median %.2f, p90 %.2f; total %.0f s vs %.0f s." % (
            len(common), ratios[len(ratios) // 2], ratios[int(0.9 * len(ratios))], sum(sec["harness"][k] for k in common), sum(sec["docling"][k] for k in common)))
        summ["speed_ratio"] = dict(n=len(common), median=ratios[len(ratios) // 2], p90=ratios[int(0.9 * len(ratios))])
    only = collections.Counter()
    okset = {s: {k for k in sec[s]} for s in ("harness", "docling")}
    for r in rows:
        k = (r["set"], r["id"])
        if r["system"] == "harness" and k in okset["docling"] and k not in okset["harness"]:
            only["docling ok, harness not: " + str(r.get("status"))] += 1
        if r["system"] == "docling" and k in okset["harness"] and k not in okset["docling"]:
            only["harness ok, docling not: " + str(r.get("status"))] += 1
    lines.append("")
    lines.append("Files one system parsed and the other did not: %s" % (dict(only) or "none"))
    summ["one_sided"] = dict(only)
    C.dump(summ, os.path.join(out, "robust-summary.json"))
    C.summary_out("\n".join(lines))


if __name__ == "__main__":
    main()
