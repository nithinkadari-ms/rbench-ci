"""split.py LOG..: what each piece gives alone and both together, one column a machine. Factors count against the faster of "today" and
"today.loop" (the same statement kept from reading the whole table), chosen for each machine and each measure."""
import json, sys, statistics as st
K = [("today 3000", ("signs", 3000, 0, "today")), ("today.loop 3000", ("signs", 3000, 0, "today.loop")), ("today 1500", ("signs", 1500, 0, "today")), ("(a) copies alone", ("codes", 1000, 0, "today")), ("(b) table alone 3000", ("signs", 3000, 0, "full_in.bitmap")), ("(b) table alone 1500", ("signs", 1500, 0, "full_in.bitmap")), ("(c) both", ("codes", 1000, 0, "full_in.bitmap")), ("both, half precision", ("codes", 1000, 0, "half_in.bitmap")), ("both + 4 bits", ("codes", 150, 1000, "full_in.bitmap"))]
D = []
for p in sys.argv[1:]:
    S = {}; C = {}; cpu = ""
    for l in open(p, encoding="utf-8"):
        if not l.startswith("{"): continue
        x = json.loads(l)
        if "machine" in x: cpu = x["machine"]
        if x.get("step") in ("speed", "cold"):
            n = x["name"]; k = (x["sets"], (n["lib"], n["k"], n["four_bits_for"], n["last"]))
            if x["step"] == "speed": S.setdefault((k, x["callers"]), []).append((x["ms"]["p50"], x["ms"]["p95"], x["per_second"]))
            else: C.setdefault(k, []).append((x["first_50"]["p50"], x["first_50"]["p95"]))
    D.append((cpu, S, C)); print(cpu)
m = lambda v, i: st.median(a[i] for a in v); g = lambda v: f"{v:.3g}" if v < 1000 else f"{v:.0f}"
for s in (1, 5):
    for what, f in (("1 caller ms", lambda S, C, k: m(S[k, 1], 0)), ("10 callers ms", lambda S, C, k: m(S[k, 10], 0)), ("25 callers p95", lambda S, C, k: m(S[k, 25], 1)), ("25 callers /s", lambda S, C, k: m(S[k, 25], 2)), ("cold ms", lambda S, C, k: m(C[k], 0))):
        print(f"[{s}] {what}"); base = [(max if "/s" in what else min)(f(S, C, (s, K[i][1])) for i in (0, 1)) for _, S, C in D]
        for name, k in K: v = [f(S, C, (s, k)) for _, S, C in D]; print(f"   {name:22}", " | ".join(g(x) for x in v), "   x", " ".join(f"{(x / b if '/s' in what else b / x):.2f}" for x, b in zip(v, base)))
    print(f"[{s}] widest spread of rounds, 25 callers /s:", max(round(max(a[2] for a in v) / min(a[2] for a in v), 2) for _, S, _ in D for (k, c), v in S.items() if c == 25 and k[0] == s), " 1 caller ms:", max(round(max(a[0] for a in v) / min(a[0] for a in v), 2) for _, S, _ in D for (k, c), v in S.items() if c == 1 and k[0] == s))
