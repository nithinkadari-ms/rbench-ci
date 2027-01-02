"""The pictures of one job, taken from public sets or drawn here, as documents with one picture each.

python sets.py <job> <out dir>   writes <out>/<id>.docx (and .html, .pptx, .png for some), images/<id>.png,
and labels.jsonl: {"id", "set", "table": bool, "half", "cells": [[row, col, row span, col span, text]]}.
Sets and licences: README.md. Nothing leaves the runner but encrypted.
"""
import hashlib
import io
import json
import random
import sys
from pathlib import Path

from PIL import Image

JOBS = {
    # name: (kind, set, how many)
    "pubtabnet": ("table", "pubtabnet", 400),
    "fintabnet": ("table", "fintabnet", 400),
    "drawn": ("table", "drawn", 400),
    "photos": ("table", "photos", 100),
    "chartqa": ("other", "chartqa", 600),
    "plotqa": ("other", "plotqa", 400),
    "charxiv": ("other", "charxiv", 400),
    "doclaynet-1": ("other", "doclaynet", 500),
    "doclaynet-2": ("other", "doclaynet", 500),
    "doclaynet-3": ("other", "doclaynet", 500),
    "screens": ("other", "screens", 300),
    "forms": ("other", "forms", 199),
    "photographs": ("other", "photographs", 400),
    "diagrams": ("other", "diagrams", 300),
    "flowcharts": ("other", "flowcharts", 300),
    "infographics": ("other", "infographics", 250),
    "lookalikes": ("other", "lookalikes", 420),
    "receipts": ("receipt", "receipts", 100),
}
MOST_SIDE = 2400


def half(name):
    return "choose" if hashlib.sha256(name.encode()).digest()[0] % 2 == 0 else "judge"


def stream(name, config, split):
    from datasets import load_dataset

    args = [name] + ([config] if config else [])
    return load_dataset(*args, split=split, streaming=True)


def picture(value):
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict) and value.get("bytes"):
        return Image.open(io.BytesIO(value["bytes"]))
    if isinstance(value, list):
        return Image.open(io.BytesIO(bytes(value)))
    return Image.open(io.BytesIO(value))


def distinct(rows, key, count):
    """The first `count` rows with pictures of their own."""
    seen = set()
    for row in rows:
        image = picture(row[key]).convert("RGB")
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if digest in seen or min(image.size) < 48:
            continue
        seen.add(digest)
        yield row, image
        if len(seen) == count:
            return


def html_cells(html):
    """The cells of the first table of a page: row, column, spans, text."""
    from bs4 import BeautifulSoup

    table = BeautifulSoup(html, "html.parser").find("table")
    cells, taken = [], set()
    for r, line in enumerate(table.find_all("tr")):
        c = 0
        for cell in line.find_all(["td", "th"]):
            while (r, c) in taken:
                c += 1
            down, across = int(cell.get("rowspan") or 1), int(cell.get("colspan") or 1)
            for y in range(r, r + down):
                for x in range(c, c + across):
                    taken.add((y, x))
            cells.append([r, c, down, across, " ".join(cell.get_text(" ").split())])
            c += across
    return cells


def tables(name, count):
    if name == "drawn":
        import drawn

        yield from drawn.tables(count)
        return
    source = {
        "pubtabnet": ("apoidea/pubtabnet-html", None, "validation", "html_table"),
        "fintabnet": ("apoidea/fintabnet-html", "en", "validation", "html_table"),
        "photos": ("SWHL/table_rec_test_dataset", None, "test", "html"),
    }[name]
    rows = stream(*source[:3])
    for at, (row, image) in enumerate(distinct(rows, "image", count)):
        cells = html_cells(row[source[3]])
        rows_, cols = {c[0] for c in cells}, {c[1] for c in cells}
        if len(rows_) >= 2 and len(cols) >= 2:
            yield f"{name}-{at}", image, cells


def doclaynet(part, count):
    """Pictures of pages, cut from the pages drawn at twice their size."""
    import pypdfium2

    found = 0
    for at, row in enumerate(stream("docling-project/DocLayNet-v1.2", None, "test")):
        if at % 3 != part:
            continue
        width, height = row["metadata"]["coco_width"], row["metadata"]["coco_height"]
        boxes = [b for b, c in zip(row["bboxes"], row["category_id"]) if c == 7]
        if not boxes:
            continue
        page = pypdfium2.PdfDocument(bytes(row["pdf"]))[0].render(scale=2).to_pil().convert("RGB")
        for n, (x, y, w, h) in enumerate(boxes):
            crop = page.crop((
                int(x / width * page.width), int(y / height * page.height),
                int((x + w) / width * page.width), int((y + h) / height * page.height),
            ))
            if min(crop.size) < 64:
                continue
            yield f"doclaynet-{at}-{n}", crop, None
            found += 1
            if found == count:
                return


def others(job, name, count):
    if name == "doclaynet":
        yield from doclaynet(int(job.rsplit("-", 1)[1]) - 1, count)
        return
    if name == "lookalikes":
        import drawn

        yield from drawn.lookalikes(count)
        return
    sources = {
        "chartqa": [("ahmed-masry/ChartQA", None, "test")],
        "plotqa": [("achang/plot_qa", None, "test")],
        "charxiv": [("princeton-nlp/CharXiv", None, "validation")],
        "screens": [("rootsautomation/ScreenSpot", None, "test")],
        "forms": [("nielsr/funsd", "funsd", "test"), ("nielsr/funsd", "funsd", "train")],
        "photographs": [("detection-datasets/coco", None, "val")],
        "diagrams": [("lmms-lab/ai2d", None, "test")],
        "flowcharts": [("Kamizuru00/diagram_image_to_text", None, "train")],
        "infographics": [("lmms-lab/DocVQA", "InfographicVQA", "validation")],
        "receipts": [("naver-clova-ix/cord-v2", None, "test")],
    }[name]
    at = 0
    for source in sources:
        for _, image in distinct(stream(*source), "image", count - at):
            yield f"{name}-{at}", image, None
            at += 1
        if at >= count:
            return


def fitted(image):
    image = image.convert("RGB")
    if max(image.size) > MOST_SIDE:
        image.thumbnail((MOST_SIDE, MOST_SIDE))
    return image


def write(out, name, png, kinds):
    if "docx" in kinds:
        import docx

        document = docx.Document()
        document.add_paragraph("The picture of this page.")
        document.add_picture(io.BytesIO(png), width=docx.shared.Inches(6))
        document.save(out / f"{name}.docx")
    if "pptx" in kinds:
        import pptx

        deck = pptx.Presentation()
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.shapes.add_picture(io.BytesIO(png), 0, 0, width=deck.slide_width)
        deck.save(out / f"{name}.pptx")
    if "html" in kinds:
        import base64

        data = base64.b64encode(png).decode()
        text = f'<html><body><p>The picture of this page.</p><img src="data:image/png;base64,{data}"></body></html>'
        (out / f"{name}.html").write_text(text, encoding="utf-8")
    if "png" in kinds:
        (out / f"{name}.png").write_bytes(png)


def main():
    job, out = sys.argv[1], Path(sys.argv[2])
    kind, name, count = JOBS[job]
    random.seed(7)
    (out / "images").mkdir(parents=True, exist_ok=True)
    made = tables(name, count) if kind == "table" else others(job, name, count)
    done = 0
    with open(out / "labels.jsonl", "w", encoding="utf-8") as labels:
        for at, (id_, image, cells) in enumerate(made):
            buffer = io.BytesIO()
            fitted(image).save(buffer, "PNG")
            kinds = ["docx"]
            if kind == "table":
                kinds.append("png")
                if at % 4 == 0:
                    kinds += ["pptx", "html"]
            write(out, id_, buffer.getvalue(), kinds)
            (out / "images" / f"{id_}.png").write_bytes(buffer.getvalue())
            labels.write(json.dumps({"id": id_, "set": name, "kind": kind, "half": half(id_), "cells": cells}) + "\n")
            done += 1
    print(f"{job}: {done} pictures")
    if done < count * 0.5:
        raise SystemExit(f"{job}: only {done} of {count}")


if __name__ == "__main__":
    main()
