"""Rounds of bin/flow: the median of the rounds, in brackets the lowest and highest; the same for the cold runs."""
import json, sys, statistics as st
R = {}; C = {}; order = []; mem = {}; acc = {}; plans = {}
for l in open(sys.argv[1], encoding="utf-8"):
    if not l.startswith("{"): continue
    x = json.loads(l); s = x.get("step")
    if s in ("speed", "cold", "memory", "accuracy"):
        n = x["name"]; k = (x["sets"], n.get("tag", ""), n["lib"], n["k"], n["four_bits_for"], n["last"])
        if k not in order: order.append(k)
        if s == "speed": R.setdefault((k, x["callers"]), []).append((x["ms"]["p50"], x["ms"]["p95"], x["per_second"]))
        elif s == "cold": C.setdefault(k, []).append((x["first_50"]["p50"], x["first_50"]["p95"], x["open_ms"], x["first_search_ms"]))
        elif s == "memory": mem[k] = (x["after_open"]["own_mb"], x["after_searches"]["own_mb"], x["after_searches"]["files_mb"], x["after_searches"]["peak_mb"])
        else: acc[k] = [(a["share"], a["judged_lost"]) for a in x["at"]]
    elif s == "plan": plans.setdefault((x["last"], x["candidates"]), (x["steps"], x["pages"]))
    elif x.get("exit"): print("FAILED", x["ran"], x["exit"])
    elif s in ("spoiled", "settings") or "machine" in x: print(l.strip()[:260])
for k, v in sorted(plans.items()): print("plan", *k, " | ".join(v[0])[:330], v[1])
f = lambda v: f"{st.median(v):.4g}[{min(v):.4g}-{max(v):.4g}]"
for k in sorted(order, key=lambda k: (-k[0], order.index(k))):
    print("*", *k)
    if (k, 1) in R: print("   ", " | ".join(f"{c}: {f([a[0] for a in R[k, c]])} p95 {st.median([a[1] for a in R[k, c]]):.4g} {f([a[2] for a in R[k, c]])}/s" for c in (1, 10, 25) if (k, c) in R))
    if k in C: print(f"    cold x{len(C[k])}: p50 {f([a[0] for a in C[k]])} p95 {f([a[1] for a in C[k]])} open {f([a[2] for a in C[k]])}")
    if k in mem or k in acc: print("    own rest/after/files/peak", mem.get(k), "found", acc.get(k, ""))
