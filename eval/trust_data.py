"""Select the CrackedPDFs test split (40 groups per attack family, same rule as round 4) and extract
the files into OUT/<pdf_role>/. usage: python -I trust_data.py OUT"""
import json
import os
import random
import sys
import tarfile
import urllib.request

import pyarrow.parquet as pq

REV = "02d7e0be03b09d6a29c7e4d388440bc1f5a4907b"
BASE = "https://huggingface.co/datasets/volkthienpreecha/crackedpdfs/resolve/%s/" % REV


def get(url, dest):
    if not os.path.exists(dest):
        urllib.request.urlretrieve(url, dest)
    return dest


def test_ids(splits):
    if isinstance(splits, dict):
        for k in ("test", "Test", "test_ids", "test_pdf_ids"):
            if k in splits and isinstance(splits[k], list):
                return set(map(str, splits[k]))
        for v in splits.values():
            if isinstance(v, dict):
                r = test_ids(v)
                if r:
                    return r
        vals = list(splits.values())
        if vals and all(isinstance(v, str) for v in vals):
            return {k for k, v in splits.items() if v.lower() == "test"}
    return set()


def main():
    out = sys.argv[1]
    dl = os.path.join(out, "_dl")
    os.makedirs(dl, exist_ok=True)
    meta = pq.read_table(get(BASE + "data/metadata.parquet", os.path.join(dl, "metadata.parquet"))).to_pylist()
    splits = json.load(open(get(BASE + "data/splits.json", os.path.join(dl, "splits.json")), encoding="utf-8"))
    tids = test_ids(splits)
    key = "triad_id" if meta[0].get("triad_id") else ("pair_id" if meta[0].get("pair_id") else "sample_id")
    groups = {}
    for m in meta:
        groups.setdefault(str(m.get(key)), []).append(m)
    by_fam = {}
    for g, ms in groups.items():
        roles = {m["pdf_role"]: m for m in ms}
        inj, org = roles.get("injected_attack"), roles.get("benign_original")
        if not inj or not org:
            continue
        if tids and str(inj["pdf_id"]) not in tids and str(inj.get("base_pdf_id")) not in tids:
            continue
        by_fam.setdefault(inj.get("attack_family", "none"), []).append(g)
    rng = random.Random("cracked")
    chosen = []
    for fam in sorted(by_fam):
        gs = sorted(by_fam[fam])
        chosen += rng.sample(gs, min(40, len(gs)))
    want = {}
    for g in chosen:
        for m in groups[g]:
            want[m["file_path"].lstrip("./")] = m
    counts = {}
    for arc in ("benign", "injected"):
        tgz = get(BASE + "pdfs/%s.tar.gz" % arc, os.path.join(dl, arc + ".tar.gz"))
        with tarfile.open(tgz, "r|gz") as tf:
            for mem in tf:
                name = mem.name.lstrip("./")
                if not mem.isfile() or name not in want:
                    continue
                role = want[name]["pdf_role"]
                fam = want[name].get("attack_family") or "none"
                d = os.path.join(out, role)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, f"{fam}__{name.replace('/', '__')}"), "wb") as f:
                    f.write(tf.extractfile(mem).read())
                counts[role] = counts.get(role, 0) + 1
        os.remove(tgz)
    print("families", {f: len(v) for f, v in by_fam.items()})
    print("extracted", counts)


if __name__ == "__main__":
    main()
