"""check.py DIMS SETS QUESTIONS: the exact best 101 computed once more with numpy, from the files, without any code of the Rust programs.
Compared with lists/scores<set> and with the lists over 1 and SETS sets. Products closer than 2e-6 to the 101st are ties."""
import json, sys, os
import numpy as np
D, S, q = int(sys.argv[1]), int(sys.argv[2]), np.fromfile(sys.argv[3], np.float32).reshape(-1, int(sys.argv[1])); T = 2e-6; N = 600000
def say(**x): l = json.dumps(x); print(l, flush=True); open("out/results.jsonl", "a").write(l + "\n")
allp = np.empty((len(q), 0), np.float32); alli = np.empty((len(q), 0), np.int64)
def compare(name, p, i, own):
    miss = tie = 0; far = 0.0
    for a in range(len(q)):
        mine = dict(zip(i[a].tolist(), p[a].tolist())); his = dict(zip(own[a]["i"].tolist(), own[a]["p"].tolist())); least = p[a].min()
        for x in set(mine) ^ set(his): v = mine.get(x, his.get(x)); tie += abs(v - least) <= T; miss += abs(v - least) > T
        far = max([far] + [abs(mine[x] - his[x]) for x in set(mine) & set(his)])
    say(step="second exact answer (numpy)", what=name, questions=len(q), places=len(q) * 101, different=int(miss), ties=int(tie), largest_difference_of_products=float(far))
kind = np.dtype([("p", "<f4"), ("i", "<u4")])
for s in range(S):
    v = np.memmap(f"set{s}/v.f32", np.float32, "r").reshape(-1, D); P = np.full((len(q), 101), -9, np.float32); I = np.zeros((len(q), 101), np.int64)
    for a in range(0, len(v), 25000):
        d = q @ np.ascontiguousarray(v[a:a + 25000]).T; top = np.argpartition(-d, 101, axis=1)[:, :101]; p2 = np.concatenate([P, np.take_along_axis(d, top, 1)], 1); i2 = np.concatenate([I, top + a], 1); o = np.argsort(-p2, axis=1, kind="stable")[:, :101]; P = np.take_along_axis(p2, o, 1); I = np.take_along_axis(i2, o, 1)
    compare(f"set {s}", P, I, np.fromfile(f"lists/scores{s}", kind).reshape(-1, 101)); allp = np.concatenate([allp, P], 1); alli = np.concatenate([alli, I + s * N], 1); o = np.argsort(-allp, axis=1, kind="stable")[:, :101]; allp = np.take_along_axis(allp, o, 1); alli = np.take_along_axis(alli, o, 1)
    if s == 0 or s == S - 1: compare(f"{s + 1} set(s) together", allp, alli, np.fromfile(f"lists/{s + 1} exact scores", kind).reshape(-1, 101))
    del v
if os.path.exists("give/truth.jsonl") and D == 1536 and S == 5:
    old = [json.loads(l)["best_100"] for l in open("give/truth.jsonl")]; miss = 0
    for a, l in enumerate(old): miss += sum(abs(z - allp[a, 99]) > T for x, y, z in l if x * N + y not in set(alli[a, :100].tolist()))
    say(step="second exact answer (numpy)", what="against the answers of 29 December, five sets", different=int(miss))
