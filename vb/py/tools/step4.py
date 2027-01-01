"""step4.py LOG..: the middle step in its homes, on top of both pieces; one column a machine. Factors count against "none"."""
import json, sys, statistics as st
D = []
for p in sys.argv[1:]:
    S = {}; C = {}; M = {}; A = {}; cpu = ""; plan = set()
    for l in open(p, encoding="utf-8"):
        if not l.startswith("{"): continue
        x = json.loads(l); s = x.get("step")
        if "machine" in x: cpu = x["machine"]
        if s == "plan": plan.add((x["last"], " / ".join(x["steps"])[:90]))
        if s in ("speed", "cold", "memory", "accuracy"):
            n = x["name"]; k = (n.get("tag", ""), x["sets"], n["last"])
            if s == "speed": S.setdefault((k, x["callers"]), []).append((x["ms"]["p50"], x["ms"]["p95"], x["per_second"]))
            elif s == "cold": C.setdefault(k, []).append((x["first_50"]["p50"], x["first_50"]["p95"], x["open_ms"]))
            elif s == "memory": M[k] = (x["after_open"]["own_mb"], x["after_searches"]["own_mb"], x["after_searches"]["files_mb"])
            else: A[k] = [(round(a["share"] * 100, 2), a["judged_lost"]) for a in x["at"]]
        if x.get("exit"): print("FAILED", x["ran"])
    D.append((S, C)); print(cpu, "| found, lost:", {f"{k[1]} {k[2]}": v for k, v in A.items()}); print("   memory", {f"{k[0]} {k[1]} {k[2]}": v for k, v in M.items() if k[0] == ""}); print("  ", plan)
m = lambda v, i: st.median(a[i] for a in v); g = lambda v: f"{v:.3g}" if v < 1000 else f"{v:.0f}"
for tag in ("", "4 GB"):
    for s in (1, 5):
        for what, c, i in (("1 caller ms", 1, 0), ("10 callers ms", 10, 0), ("25 callers p95", 25, 1), ("25 callers /s", 25, 2), ("cold ms", 0, 0), ("cold p95", 0, 1)):
            get = lambda h: [m(C[(tag, s, h)], i) if c == 0 else m(S[(tag, s, h), c], i) for S, C in D]; base = get("none"); print(f"[{tag or '16 GB'}, {s}] {what:14}", "  ".join(f"{h} {' | '.join(g(x) for x in get(h))} x{'/'.join(f'{(x / b if c == 25 and i == 2 else b / x):.2f}' for x, b in zip(get(h), base))}" for h in ("none", "mapped", "read", "table")))
        print("     spread of rounds, 25 callers /s:", ["%.2f" % max(max(a[2] for a in S[(tag, s, h), 25]) / min(a[2] for a in S[(tag, s, h), 25]) for h in ("none", "mapped", "read", "table")) for S, C in D])
