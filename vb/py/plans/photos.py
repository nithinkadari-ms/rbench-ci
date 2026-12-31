# fetch([]) : no passages here. 118,287 real photos seen by a joint model, and one caption each as its description
import numpy as np
machine(); [subprocess.run(f"openssl enc -d -aes-256-cbc -pbkdf2 -pass env:ARTIFACT_KEY -in parts/p{i}/p.enc | tar xf -", shell=True, check=True) for i in range(5)]
t = json.load(open("p/texts.json", encoding="utf-8")); n = len(t["photos"]); place = {p: i for i, p in enumerate(t["photos"])}; v = np.zeros((n, 768), np.float32)
for i in range(4): ids = np.fromfile(f"p/i{i}.u32", np.uint32); v[[place[int(x)] for x in ids]] = np.fromfile(f"p/i{i}.f32", np.float32).reshape(-1, 768)
assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-3), "a photo without a vector"
open("facts.jsonl", "w").writelines(json.dumps({"id": f"photo-{i}", "home": 0, "judged": [[0, i]]}) + "\n" for i in t["ask"])
for k, what, dims in (("img", "photos seen", 768), ("text", "photos described", 384)):
    os.makedirs("set0", exist_ok=True); shutil.rmtree("lists", ignore_errors=True)
    if k == "img": v.tofile("set0/v.f32"); shutil.copy("p/tq.f32", "q.f32")
    else: shutil.copy("p/ev.f32", "set0/v.f32"); shutil.copy("p/eq.f32", "q.f32")
    lab("whole", what, dims, "q.f32", "facts.jsonl", 1, must=True); step([py, f"{here}/check.py", str(dims), "1", "q.f32"]); lab("cross", what, dims, "q.f32", "facts.jsonl")
    os.makedirs("photos", exist_ok=True); np.zeros((len(t["ask"]), 1536), np.float32).tofile("photos/q.f32")
    open("photos/passages.jsonl", "w", encoding="utf-8").writelines(json.dumps({"pid": i, "text": x}) + "\n" for i, x in enumerate(t["about"])); open("photos/questions.jsonl", "w", encoding="utf-8").writelines(json.dumps({"id": f"photo-{i}", "text": q, "gold": [i]}) + "\n" for i, q in zip(t["ask"], t["question"]))
    evidence(1, WAYS, ["photos"], {"KBM_PER_FILE": "1"})
