# fetch([]) : no passages here
import numpy as np
machine(); subprocess.run("pip install -q torch --index-url https://download.pytorch.org/whl/cpu && pip install -q sentence-transformers", shell=True, check=True)
step([py, "src/eval/kbm/py/prep_photos.py", "photos", "10000"], must=True); os.makedirs("set0", exist_ok=True)
for a, b in (("v.f32", "set0/v.f32"), ("q.f32", "q.f32")): np.fromfile(f"photos/{a}", np.float32).reshape(-1, 1536)[:, :384].tofile(b)
open("facts.jsonl", "w").writelines(json.dumps({"id": f"photo-{i}", "home": 0, "judged": [[0, i]]}) + "\n" for i in range(10000))
F = ("q.f32", "facts.jsonl"); lab("whole", "photos", 384, *F, 1, must=True); step([py, f"{here}/check.py", "384", "1", "q.f32"]); evidence(1, WAYS, ["photos"], {"KBM_PER_FILE": "1"})
