"""usage: prep_images.py PART OUT. Real photos: the 118,287 of COCO train2017 (captions only are kept; the pictures are looked at and dropped).
PART 0-3: a quarter of the photos, seen by SigLIP base (Apache-2.0, a joint model of pictures and texts, 768 numbers).
PART 4: texts. For 10,000 photos one human caption is the question, by SigLIP; and by multilingual-e5-small another caption of
every photo stands for its description (as in mark A7, with twelve times the photos)."""
import io, json, os, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
part, out = int(sys.argv[1]), sys.argv[2]; os.makedirs(out, exist_ok=True); torch.set_num_threads(4)
z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen("http://images.cocodataset.org/annotations/annotations_trainval2017.zip").read())); own = {}
for a in json.load(z.open("annotations/captions_train2017.json"))["annotations"]: own.setdefault(a["image_id"], []).append((a["id"], " ".join(a["caption"].split())))
photos = sorted(own); limit = int(os.environ.get("PHOTOS", len(photos))); photos = photos[:limit]; M = "google/siglip-base-patch16-224"
from transformers import AutoModel, AutoProcessor
model = AutoModel.from_pretrained(M).eval(); proc = AutoProcessor.from_pretrained(M); t = time.time()
def tensor(x): return x if isinstance(x, torch.Tensor) else x.pooler_output
def unit(v): return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)
if part < 4:
    from PIL import Image
    mine = photos[part::4]
    def fetch(i):
        for k in range(6):
            try: return Image.open(io.BytesIO(urllib.request.urlopen(f"http://images.cocodataset.org/train2017/{i:012d}.jpg", timeout=30).read())).convert("RGB").resize((224, 224), Image.BICUBIC)
            except Exception: time.sleep(2 * k + 1)
        raise SystemExit("a photo could not be fetched")
    done = 0
    with ThreadPoolExecutor(24) as ex, open(f"{out}/i{part}.f32", "wb") as f, torch.inference_mode():
        for a in range(0, len(mine), 512):
            pics = list(ex.map(fetch, mine[a:a + 512]))
            for b in range(0, len(pics), 32): f.write(unit(tensor(model.get_image_features(**proc(images=pics[b:b + 32], return_tensors="pt"))).numpy()).tobytes())
            done += len(pics)
    np.array(mine, np.uint32).tofile(f"{out}/i{part}.u32"); print(json.dumps({"part": part, "photos": done, "seconds": round(time.time() - t)}))
else:
    from sentence_transformers import SentenceTransformer
    two = [i for i, p in enumerate(photos) if len(own[p]) >= 2 and sorted(own[p])[0][1] != sorted(own[p])[1][1]]; ask = sorted(np.random.default_rng(3).permutation(len(two))[:min(10000, len(two))]); ask = [two[i] for i in ask]
    question = [sorted(own[photos[i]])[1][1] for i in ask]; about = [sorted(own[p])[0][1] for p in photos]
    with open(f"{out}/tq.f32", "wb") as f, torch.inference_mode():
        for b in range(0, len(question), 64): f.write(unit(tensor(model.get_text_features(**proc(text=question[b:b + 64], padding="max_length", truncation=True, return_tensors="pt"))).numpy()).tobytes())
    e = SentenceTransformer("intfloat/multilingual-e5-small")
    for name, texts, pre in (("ev", about, "passage: "), ("eq", question, "query: ")): e.encode([pre + x for x in texts], batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32).tofile(f"{out}/{name}.f32")
    json.dump({"photos": photos, "ask": [int(i) for i in ask], "about": about, "question": question}, open(f"{out}/texts.json", "w", encoding="utf-8")); print(json.dumps({"photos": len(photos), "questions": len(ask), "seconds": round(time.time() - t)}))
