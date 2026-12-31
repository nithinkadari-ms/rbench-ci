"""usage: why.py FOLDER   What differs between the replies `base` and `new` of the generated files: the fields, and of each warning only
the settings, numbers and a few fixed words."""
import collections, glob, json, os, re, sys
WORDS = {"budget", "time", "limit", "page", "pages", "lines", "line", "not", "read", "compared", "checked", "ran", "out", "reached", "was", "were", "stopped", "early", "kept", "text", "layer", "hidden", "tables", "formulas", "only", "of", "the", "first", "more"}
def short(w): return " ".join(t for t in re.findall(r"[a-z]+\.[a-z_]+|[0-9][0-9, -]*|[A-Za-z]+", w) if re.match(r"[0-9]|[a-z]+\.", t) or t.lower() in WORDS)[:400]
def walk(a, b, at, out):
    if type(a) is not type(b): out[at + " type"] += 1
    elif isinstance(a, dict):
        for k in a.keys() | b.keys():
            if k not in a or k not in b: out[f"{at}.{k} only in {'base' if k in a else 'new'}"] += 1
            else: walk(a[k], b[k], f"{at}.{k}", out)
    elif isinstance(a, list):
        if len(a) != len(b): out[f"{at}[] length {len(a)} -> {len(b)}"] += 1
        else: [walk(x, y, at + "[]", out) for x, y in zip(a, b)]
    elif a != b: out[at] += 1
for p in sorted(glob.glob(sys.argv[1] + "/base-*")):
    name = os.path.basename(p)[5:-5]; a, b = (json.load(open(os.path.join(sys.argv[1], f"{l}-{name}.json")))["output"]["result"] for l in ("base", "new")); out = collections.Counter(); print("WHY", name, "same" if a == b else "differs")
    if a == b: continue
    for l, d in (("base", a), ("new", b)):
        print(f"  {l} warnings={len(d['warnings'])}"); [print(f"    {'also in the other' if w in (b if d is a else a)['warnings'] else 'only here'}: {short(w)}") for w in d["warnings"]]
    walk(a, b, "", out); [print("  FIELD", k, n) for k, n in out.most_common(25)]
