"""Short lines of a log of bin/lab: shares and losses per group (choosing / reporting / never used)."""
import json, sys
last = None
for l in open(sys.argv[1], encoding="utf-8"):
    if not l.startswith("{"): continue
    x = json.loads(l); s = x.get("step")
    if s == "found":
        if x["data"] != last: last = x["data"]; print("##", last, "judged", x["judged"], "in ten", x["judged_ten"])
        print(f"{x['way'].replace(', 16-bit last look',' half')} {x['k']}: " + "/".join(f"{v*100:.2f}" for v in x["share"]) + f" w{min(x['worst']):.2f} ten" + "/".join(f"{v*100:.2f}" for v in x["ten"]) + f" L{x['lost']} T{x['lost_that_3000_finds']}o{sum(x['of_these_outside_the_exact_100'])} 10L{x['lost_from_ten']}")
    elif s == "second exact answer (numpy)": print("numpy", x["what"], x["different"], x.get("ties"))
    elif s == "fault": print("fault", x.get("path", ""), x["fault"], x["caught"], x.get("lost", ""), x.get("lost_from_ten", ""), x.get("ranks", ""))
    elif s == "evidence": c = x["compared"]; print("EV", x["sets"], x["questions"], x["list"], x["pool"], x["ten"], "poolL", c.get("pool_lost_against_exact"), "won", c.get("pool_won_against_exact"), "today", c.get("pool_lost_against_today"), "10L", c.get("ten_lost_against_exact"), "won", c.get("ten_won_against_exact"), "today", c.get("ten_lost_against_today"))
    elif s == "questions": print(l.strip())
    elif x.get("exit"): print("FAILED", x["ran"])
