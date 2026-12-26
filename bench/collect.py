"""usage: collect.py LOG OUT.json. Gathers the RESULT lines."""
import json, sys
out = {}
for l in open(sys.argv[1], errors="replace"):
    if l.startswith("RESULT "):
        _, n, v = l.split(" ", 2); v = json.loads(v)
        if n in out: out[n] = (out[n] if isinstance(out[n], list) else [out[n]]) + [v]
        else: out[n] = v
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=1))
