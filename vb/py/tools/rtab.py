"""rounds: median of the rounds, and in brackets lowest-highest."""
import json, sys, statistics as st
R = {}; order = []; cold = {}; mem = {}; acc = {}
for l in open(sys.argv[1], encoding="utf-8"):
    if not l.startswith("{"): continue
    x = json.loads(l); s = x.get("step")
    if s in ("speed", "cold", "memory", "accuracy"):
        n = x["name"]; k = (x["sets"], n.get("tag", ""), n["lib"], n["k"], n["four_bits_for"], n["last"])
        if k not in order: order.append(k)
        if s == "speed": R.setdefault((k, x["callers"]), []).append((x["ms"]["p50"], x["ms"]["p95"], x["per_second"]))
        elif s == "cold": cold[k] = (x["open_ms"], x["first_50"]["p50"], x["first_50"]["p95"])
        elif s == "memory": mem[k] = (x["after_open"]["own_mb"], x["after_open"]["files_mb"], x["after_searches"]["own_mb"], x["after_searches"]["files_mb"], x["after_searches"]["peak_mb"], x["open_ms"])
        else: acc[k] = [(a["share"], a["judged_lost"]) for a in x["at"]]
    elif x.get("exit"): print("FAILED", x["ran"], x["exit"])
    elif s in ("stored", "plan", "codes made and stored", "database") or "machine" in x: print(l.strip()[:230]) if s != "database" else 0
f = lambda v: f"{st.median(v):.4g}[{min(v):.4g}-{max(v):.4g}]"
for k in sorted(order, key=lambda k: (-k[0], order.index(k))):
    print("*", *k); 
    if (k, 1) in R: print("   ", " | ".join(f"{c}: {f([a[0] for a in R[k, c]])} p95 {st.median([a[1] for a in R[k, c]]):.4g} {f([a[2] for a in R[k, c]])}/s" for c in (1, 10, 25) if (k, c) in R))
    if k in mem or k in cold or k in acc: print("    mem", mem.get(k), "cold open/p50/p95", cold.get(k), "acc", acc.get(k, ""))
