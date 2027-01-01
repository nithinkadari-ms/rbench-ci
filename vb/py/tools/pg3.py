"""pg3.py LOG..: three databases, one column a machine; factors against Postgres 17 with pgvector 0.8.0."""
import json, sys, statistics as st
D = []; V = ["17, pgvector 0.8.0", "17, pgvector 1.0.0", "19, pgvector 1.0.0"]
for p in sys.argv[1:]:
    S = {}; C = {}; A = {}; T = {}; U = {}; cpu = ""; P = {}; tag = ""
    for l in open(p, encoding="utf-8"):
        if not l.startswith("{"): continue
        x = json.loads(l); s = x.get("step")
        if "machine" in x: cpu = x["machine"]
        if s == "settings": print("  ", {k: x[k] for k in x if k != "step"}); tag = x["version"]
        if s == "plan": P.setdefault(tag, set()).add(x["last"] + ": " + x["steps"][0][:40])
        if s in ("speed", "cold", "accuracy"):
            n = x["name"]; k = (n["tag"], x["sets"], n["k"])
            if s == "speed": S.setdefault((k, x["callers"]), []).append((x["ms"]["p50"], x["ms"]["p95"], x["per_second"]))
            elif s == "cold": C.setdefault(k, []).append((x["first_50"]["p50"], x["first_50"]["p95"]))
            else: A[k[0]] = [(round(a["share"] * 100, 3), a["judged_lost"]) for a in x["at"]]
        if s == "vacuum": T.setdefault((x["tag"], x["table"]), []).append(x["seconds"])
        if s in ("life", "life accuracy"):
            w = x.get("what") or x.get("after"); t = x["name"]["tag"]
            if s == "life": U.setdefault(w, {})[t] = (x["search_meanwhile_ms"]["p50"], x["search_meanwhile_ms"]["p95"], ((x["work"] or {}).get("ms_per_file") or (x["work"] or {}).get("ms_one_file") or {}).get("p50"), x["deleted_came_back"])
            else: U.setdefault("found " + w, {})[t] = (x["share"], x["not_alive_returned"])
        if x.get("exit"): print("FAILED", x["ran"])
    D.append((S, C)); print(cpu, "| found:", A, "\n   plans", P); print("   vacuum s, full_in after 10% and 30%:", {v: T.get((v, "full_in")) for v in V})
    for w, r in U.items(): print(f"   {w[:38]:38}", " | ".join(str(r.get(v)) for v in V))
m = lambda v, i: st.median(a[i] for a in v); g = lambda v: f"{v:.3g}" if v < 1000 else f"{v:.0f}"
for s in (1, 5):
    for k in (1000, 3000):
        for what, c, i in (("1 caller ms", 1, 0), ("10 callers ms", 10, 0), ("25 callers p95", 25, 1), ("25 callers /s", 25, 2), ("cold ms", 0, 0), ("cold p95", 0, 1)):
            if c == 0 and k == 3000: continue
            get = lambda v: [m(C[(v, s, k)], i) if c == 0 else m(S[(v, s, k), c], i) for S, C in D]; b = get(V[0]); print(f"[{s} set, {k}] {what:14}", "   ".join(f"{v[:2]}/{v[-5:]} {' | '.join(g(x) for x in get(v))} x{'/'.join(f'{(x / y if c == 25 and i == 2 else y / x):.2f}' for x, y in zip(get(v), b))}" for v in V))
        print("      spread of rounds, 1 caller:", ["%.2f" % max(max(a[0] for a in S[(v, s, k), 1]) / min(a[0] for a in S[(v, s, k), 1]) for v in V) for S, C in D], "25 callers:", ["%.2f" % max(max(a[2] for a in S[(v, s, k), 25]) / min(a[2] for a in S[(v, s, k), 25]) for v in V) for S, C in D])
