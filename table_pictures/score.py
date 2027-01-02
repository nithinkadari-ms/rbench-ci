"""What `[tables] pictures` does to the pictures of sets.py.

python score.py <results dir> <out dir>   results: one folder a job with labels.jsonl, off.jsonl and images/.
The bounds are chosen on one half of the pictures (no false table at all, then the most tables found)
and judged on the other. Prints counts alone; <out> gets report.json and the pictures to look at.
"""
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

CONFIDENCE = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995]
COVERS = [0.4, 0.5, 0.6, 0.7, 0.8]
HOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]


def lines(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def plain(text):
    return re.sub(r"\s+", "", str(text)).casefold()


def pairs(cells):
    """Each cell with its next cell to the right, and with the next below, by their texts."""
    at = {}
    for r, c, down, across, text in cells:
        if plain(text):
            for y in range(r, r + down):
                for x in range(c, c + across):
                    at[(y, x)] = (plain(text), (r, c))
    if not at:
        return Counter(), Counter()
    rows, cols = max(y for y, _ in at) + 1, max(x for _, x in at) + 1
    right, below = set(), set()
    for (y, x), (text, own) in at.items():
        for found, steps in ((right, ((y, n) for n in range(x + 1, cols))), (below, ((n, x) for n in range(y + 1, rows)))):
            other = next((at[s] for s in steps if s in at and at[s][1] != own), None)
            if other:
                found.add((text, other[0], own, other[1]))
    return Counter((a, b) for a, b, *_ in right), Counter((a, b) for a, b, *_ in below)


def share(gold, found):
    same = sum((gold & found).values())
    return same, sum(gold.values()), sum(found.values())


def table_cells(found):
    return [[c["start_row_offset_idx"], c["start_col_offset_idx"], c["row_span"], c["col_span"], c["text"]] for c in found["data"]["table_cells"]]


def taken(line, bounds):
    found = line.get("found")
    if line.get("class") != "table" or not found or "data" not in found:
        return False
    confidence, covers, holds = bounds
    grid = found["data"]["num_rows"] >= 2 and found["data"]["num_cols"] >= 2
    return grid and line["confidence"] >= confidence and found["covers"] >= covers and found["holds"] >= holds


def quality(rows):
    sums = defaultdict(lambda: [0, 0, 0])
    exact = 0
    for gold, cells in rows:
        for name, (a, b) in zip(("right", "below"), zip(pairs(gold), pairs(cells))):
            for at, n in enumerate(share(a, b)):
                sums[name][at] += n
        size = lambda all_: (max(c[0] + c[2] for c in all_), max(c[1] + c[3] for c in all_))
        exact += bool(cells) and size(gold) == size(cells)
    out = {"tables": len(rows), "same shape": round(exact / max(len(rows), 1), 3)}
    for name, (same, gold, found) in sums.items():
        out[name] = {"found of the true": round(same / max(gold, 1), 3), "true of the found": round(same / max(found, 1), 3)}
    return out


def text_alone(rows):
    """Of two cells beside each other, how often the text OCR reads has them beside each other."""
    hits = all_ = 0
    for gold, text in rows:
        read = [plain(line) for line in (text or "").splitlines()]
        for (a, b), n in pairs(gold)[0].items():
            all_ += n
            hits += n * any(a + b in line for line in read)
    return round(hits / max(all_, 1), 3)


def main():
    results, out = Path(sys.argv[1]), Path(sys.argv[2])
    (out / "look").mkdir(parents=True, exist_ok=True)
    pictures, uploads, images = [], {}, {}
    for folder in sorted(p for p in results.iterdir() if p.is_dir()):
        labels = {row["id"]: row for row in lines(folder / "labels.jsonl")}
        for line in lines(folder / "off.jsonl"):
            name, at = line["id"].rsplit(":", 1)
            id_, kind = name.rsplit(".", 1)
            if kind == "png":
                uploads[id_] = line
            elif at == "0" and id_ in labels:
                pictures.append({**line, **{"label": labels[id_], "as": kind, "picture": id_}})
                images[id_] = folder / "images" / f"{id_}.png"
    word = [p for p in pictures if p["as"] == "docx"]
    of = lambda kind, half=None: [p for p in word if p["label"]["kind"] == kind and half in (None, p["label"]["half"])]
    found = lambda rows, bounds: sum(taken(p, bounds) for p in rows)
    best = None
    for confidence in CONFIDENCE:
        for covers in COVERS:
            for holds in HOLDS:
                bounds = (confidence, covers, holds)
                if found(of("other", "choose"), bounds) == 0:
                    score = (found(of("table", "choose"), bounds), -confidence, -covers, -holds)
                    best = max(best or (score, bounds), (score, bounds))
    report = {"pictures": len(word), "no tables": len(of("other")), "tables": len(of("table"))}
    report["classes of no tables"] = Counter(p.get("class") for p in of("other")).most_common(12)
    bounds_now = (0.8, 0.5, 0.6)
    for name, bounds in (("as built", bounds_now), ("chosen", best and best[1])):
        if not bounds:
            continue
        one = {"bounds (confidence, covers, holds)": bounds}
        for half in ("choose", "judge"):
            one[f"false tables, {half}"] = [found(of("other", half), bounds), len(of("other", half))]
            one[f"tables found, {half}"] = [found(of("table", half), bounds), len(of("table", half))]
        one["receipts taken"] = [found(of("receipt"), bounds), len(of("receipt"))]
        sets = defaultdict(lambda: [0, 0])
        for p in word:
            sets[p["label"]["set"]][0] += taken(p, bounds)
            sets[p["label"]["set"]][1] += 1
        one["taken by set"] = dict(sets)
        good = [p for p in of("table") if taken(p, bounds)]
        one["cells of those found"] = quality([(p["label"]["cells"], table_cells(p["found"])) for p in good])
        both = [p for p in good if (uploads.get(p["picture"]) or {}).get("table")]
        one["the same, in Word"] = quality([(p["label"]["cells"], table_cells(p["found"])) for p in both])
        one["the same, uploaded as images"] = quality([(p["label"]["cells"], uploads[p["picture"]]["table"]["cells"]) for p in both])
        one["beside each other in the text alone"] = text_alone([(p["label"]["cells"], p["text"]) for p in good])
        for kind in ("pptx", "html"):
            others = [p for p in pictures if p["as"] == kind]
            one[f"found in {kind}"] = [found(others, bounds), len(others)]
        report[name] = one
    look = [p for p in of("other") + of("receipt") if taken(p, (0.5, 0.4, 0.5))]
    for p in look[:400]:
        shutil.copy(images[p["picture"]], out / "look" / f"{p['picture']}.png")
    keep = ("picture", "class", "confidence", "found", "text")
    (out / "look.json").write_text(json.dumps([{k: p.get(k) for k in keep} | {"half": p["label"]["half"]} for p in look]), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
