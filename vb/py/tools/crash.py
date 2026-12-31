"""Short lines of a log of plans/crash.py."""
import json, sys
for l in open(sys.argv[1], encoding="utf-8"):
    if not l.startswith("{"): continue
    x = json.loads(l); s = x.get("step")
    if s == "accuracy": a = x["at"][0]; n = x["name"]; print(f"  {n.get('tag',''):40} {n['last']:7} found {a['share']*100:.2f} lost {a['judged_lost']} of {a['judged_exact']}")
    elif s == "unseen": print(f"       {x['home']} candidates without a record {x['candidates_without_a_record']}") if x["candidates_without_a_record"] else None
    elif s == "file against database": print(f"  check: rows {x['rows']} bad {x['bad']} look {x['look_s']}s repair {x['repair_s']}s unwritten {x['unwritten']}")
    elif s == "after a kill": print("  kill:", {k: v for k, v in x.items() if k != "step"})
    elif s == "life": print(" ", x["name"].get("tag"), "|", x["what"], "| p50/95/max", x["search_meanwhile_ms"]["p50"], x["search_meanwhile_ms"]["p95"], x["search_meanwhile_ms"]["max"], "back", x["deleted_came_back"], json.dumps(x["work"]))
    elif s == "life accuracy": print("     ", x["name"].get("tag"), x["after"], x["share"], "worst", x["worst"], "dead", x["not_alive_returned"], "ms", x["ms_4_callers"]["p50"], x["ms_4_callers"]["p95"])
    elif s in ("cut short while running", "vacuum", "spoiled", "loaded", "plan", "memory held", "settings", "seed", "disk") or "machine" in x: print(l.strip()[:260])
    elif x.get("exit"): print("FAILED", x["ran"], x["exit"])
