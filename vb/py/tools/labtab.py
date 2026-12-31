import json, sys
last = None
for l in open(sys.argv[1], encoding="utf-8"):
    if not l.startswith("{"): continue
    x = json.loads(l); s = x.get("step")
    if "ran" in x:
        if x["exit"]: print("FAILED", x["ran"], x["exit"])
    elif s == "found":
        if x["data"] != last: last = x["data"]; print("##", last, "questions", x["questions"], "judged", x["judged"])
        f = lambda v: "/".join(f"{y*100:.2f}" for y in v)
        print(f"  {x['way'][:42]:42} {x['k']:5} share {f(x['share'])} all {x['share_of_all']*100:.2f} home {x['share_where_judged']*100:.2f} worst {x['worst'][0]:.2f}/{x['worst'][1]:.2f} ten {f(x['ten'])} lost {x['lost']} vs3000 {x['lost_that_3000_finds']} (outside {x['of_these_outside_the_exact_100']}) ten-lost {x['lost_from_ten']}")
    elif s == "evidence": c = x['compared']; g = lambda k: c.get(k, '-'); print(f"  EV {x['sets']} {x['list'][8:]:24} pool {x['pool']} ten {x['ten']} | pool lost: exact {g('pool_lost_against_exact')} won {g('pool_won_against_exact')}, today {g('pool_lost_against_today')} | ten lost: exact {g('ten_lost_against_exact')} won {g('ten_won_against_exact')}, today {g('ten_lost_against_today')}")
    else: print(l.strip()[:330])
