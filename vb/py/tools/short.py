import json, sys
last = None
for l in open(sys.argv[1], encoding="utf-8"):
    if not l.startswith("{"): continue
    x = json.loads(l); s = x.get("step")
    if s == "found":
        if x["data"] != last: last = x["data"]; print("##", last, sum(x["judged"]))
        print(f"{x['way'].replace(', 16-bit last look',' half')} {x['k']}: {x['share'][0]*100:.2f}/{x['share'][1]*100:.2f} w{min(x['worst']):.2f} ten{x['ten'][1]*100:.2f} L{x['lost']} T{x['lost_that_3000_finds']}o{sum(x['of_these_outside_the_exact_100'])} 10L{x['lost_from_ten']}")
    elif s == "second exact answer (numpy)": print("numpy", x["what"], x["different"], x.get("ties"))
    elif s == "fault": print("fault", x["fault"], x["caught"])
    elif s == "evidence": c = x["compared"]; print("EV", x["sets"], x["list"][8:], x["pool"], x["ten"], "poolL", c.get("pool_lost_against_exact"), "today", c.get("pool_lost_against_today"), "10L", c.get("ten_lost_against_exact"), "today", c.get("ten_lost_against_today"))
    elif x.get("exit"): print("FAILED", x["ran"])
