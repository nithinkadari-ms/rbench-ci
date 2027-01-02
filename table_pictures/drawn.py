"""Tables with known cells, and things that look like tables and are none, drawn by a browser."""
import calendar
import html
import io
import random

from PIL import Image

WORDS = ("Revenue Costs Margin Region Quarter Depth Flow Valve Pump Status Owner Team Budget Actual Forecast Plan "
         "North South East West Total Average Price Units Rate Share Level Grade Class Type Phase Site").split()


def shots(pages):
    """Each page's picture of its element #it: (html, scale)."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as run:
        browser = run.chromium.launch()
        for body, scale in pages:
            context = browser.new_context(device_scale_factor=scale, viewport={"width": 1100, "height": 900})
            page = context.new_page()
            page.set_content(f"<html><body style='margin:12px;background:#fff'>{body}</body></html>")
            yield Image.open(io.BytesIO(page.locator("#it").screenshot())).convert("RGB")
            context.close()
        browser.close()


def value(rng):
    kind = rng.randrange(6)
    if kind == 0:
        return f"{rng.randrange(1, 99999):,}"
    if kind == 1:
        return f"{rng.uniform(0, 100):.1f}%"
    if kind == 2:
        return f"${rng.uniform(1, 9999):,.2f}"
    if kind == 3:
        return f"({rng.randrange(1, 999)})"
    if kind == 4:
        return f"2024-{rng.randrange(1, 13):02}-{rng.randrange(1, 29):02}"
    return " ".join(rng.sample(WORDS, rng.randrange(1, 4)))


STYLES = {
    "lines": ("border-collapse:collapse", "border:1px solid #333;padding:4px 8px"),
    "bare": ("border-collapse:collapse", "padding:5px 16px"),
    "under": ("border-collapse:collapse;border-top:2px solid #000;border-bottom:2px solid #000", "padding:4px 12px"),
    "striped": ("border-collapse:collapse", "padding:6px 10px;border-bottom:1px solid #ddd"),
    "dark": ("border-collapse:collapse;background:#1f2937;color:#f9fafb", "padding:6px 12px;border:1px solid #374151"),
    "small": ("border-collapse:collapse;font-size:9px", "padding:2px 5px;border:1px solid #999"),
}


def table(rng):
    rows, cols = rng.randrange(3, 13), rng.randrange(2, 8)
    style = rng.choice(list(STYLES))
    outer, inner = STYLES[style]
    font = rng.choice(["Arial", "Georgia", "Verdana", "Courier New"])
    cells, lines = [], []
    top = 0
    if cols >= 4 and rng.random() < 0.4:
        # A head that spans columns over the heads of these.
        cut = rng.randrange(1, cols - 1)
        texts = [(0, cut, rng.choice(WORDS)), (cut, cols - cut, " ".join(rng.sample(WORDS, 2)))]
        lines.append("".join(f"<th colspan={w} style='{inner}'>{t}</th>" for _, w, t in texts))
        cells += [[0, c, 1, w, t] for c, w, t in texts]
        top = 1
    for r in range(top, rows):
        line = []
        for c in range(cols):
            head = r == top
            text = rng.choice(WORDS) + (f" {c}" if head else "") if head or c == 0 else value(rng)
            shade = ""
            if head and style in ("lines", "striped"):
                shade = f";background:{rng.choice(['#dbeafe', '#fde68a', '#e5e7eb'])}"
            elif style == "striped" and r % 2:
                shade = ";background:#f3f4f6"
            tag = "th" if head else "td"
            line.append(f"<{tag} style='{inner}{shade};text-align:{'left' if c == 0 else 'right'}'>{html.escape(text)}</{tag}>")
            cells.append([r, c, 1, 1, text])
        lines.append("".join(line))
    body = "".join(f"<tr>{line}</tr>" for line in lines)
    return f"<table id=it style='{outer};font-family:{font}'>{body}</table>", cells


def tables(count):
    rng = random.Random(11)
    made = [table(rng) for _ in range(count)]
    pages = [(body, 1 + at % 2) for at, (body, _) in enumerate(made)]
    for at, (image, (_, cells)) in enumerate(zip(shots(pages), made)):
        yield f"drawn-{at}", image, cells


def box(text, style=""):
    return f"<div style='border:1px solid #444;padding:6px 10px;display:inline-block;margin:6px;{style}'>{text}</div>"


def month(rng):
    year, number = rng.randrange(1990, 2035), rng.randrange(1, 13)
    weeks = calendar.Calendar().monthdayscalendar(year, number)
    line = rng.choice(["border:1px solid #bbb;", ""])
    head = "".join(f"<td style='{line}padding:6px'>{d}</td>" for d in "Mo Tu We Th Fr Sa Su".split())
    days = "".join("<tr>" + "".join(f"<td style='{line}padding:8px'>{d or ''}</td>" for d in w) + "</tr>" for w in weeks)
    return f"<div id=it style='display:inline-block;font-family:Arial'><h3>{calendar.month_name[number]} {year}</h3><table style='border-collapse:collapse'><tr>{head}</tr>{days}</table></div>"


def chess(rng):
    pieces = list("♜♞♝♛♚♟♙♖♘♗♕♔") + [""] * 14
    rows = ""
    for r in range(8):
        rows += "<tr>" + "".join(
            f"<td style='width:42px;height:42px;text-align:center;font-size:30px;background:{'#f0d9b5' if (r + c) % 2 == 0 else '#b58863'}'>{rng.choice(pieces)}</td>"
            for c in range(8)) + "</tr>"
    return f"<table id=it style='border-collapse:collapse;border:2px solid #333'>{rows}</table>"


def crossword(rng):
    rows, number = "", 1
    for _ in range(11):
        rows += "<tr>"
        for _ in range(11):
            black, text = rng.random() < 0.28, ""
            if not black and rng.random() < 0.3:
                text, number = f"<sup style='font-size:8px'>{number}</sup>", number + 1
            if not black and rng.random() < 0.4:
                text += rng.choice("ABCDEFGHIJKLMNOPRSTUVW")
            rows += f"<td style='width:28px;height:28px;border:1px solid #000;background:{'#000' if black else '#fff'}'>{text}</td>"
        rows += "</tr>"
    return f"<table id=it style='border-collapse:collapse'>{rows}</table>"


def keyboard(rng):
    colour = rng.choice(["#222", "#eee"])
    ink = "#eee" if colour == "#222" else "#111"
    rows = ""
    for keys in ("1234567890", "QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM"):
        keys = "".join(f"<span style='display:inline-block;width:38px;height:38px;line-height:38px;text-align:center;margin:3px;border-radius:5px;border:1px solid #888;background:{colour};color:{ink}'>{k}</span>" for k in keys)
        rows += f"<div>{keys}</div>"
    return f"<div id=it style='display:inline-block;background:#777;padding:8px;font-family:Arial'>{rows}</div>"


def code(rng):
    lines = []
    for n in range(1, rng.randrange(10, 26)):
        name, other = rng.choice(WORDS).lower(), rng.choice(WORDS).lower()
        text = rng.choice([
            f"def {name}({other}):", f"    return {name} + {rng.randrange(99)}", f"    {name} = [{other} for {other} in {name}s]",
            f"    if {name} is None:", f"# {name} of the {other}", "", f"    print(f\"{{{name}}}\")",
        ])
        lines.append(f"<span style='color:#888'>{n:>3}  </span>{html.escape(text)}")
    dark = rng.random() < 0.6
    return f"<pre id=it style='display:inline-block;padding:14px;font-size:14px;background:{'#1e1e1e' if dark else '#fafafa'};color:{'#ddd' if dark else '#222'}'>" + "\n".join(lines) + "</pre>"


def chart_of_people(rng):
    people = [f"{rng.choice(WORDS)} {rng.choice(WORDS)}<br><small>{rng.choice(WORDS)}</small>" for _ in range(9)]
    row = lambda part: "<div style='text-align:center'>" + "".join(box(p, "background:#eef") for p in part) + "</div>"
    return f"<div id=it style='display:inline-block;width:760px;font-family:Arial'>{row(people[:1])}<div style='text-align:center'>│</div>{row(people[1:4])}<div style='text-align:center'>│　　　　│　　　　│</div>{row(people[4:])}</div>"


def menu(rng):
    items = "".join(f"<div style='padding:8px 14px;border-bottom:1px solid #eee'>{rng.choice('★☆●▸✓')} {' '.join(rng.sample(WORDS, 2))}</div>" for _ in range(rng.randrange(5, 12)))
    return f"<div id=it style='display:inline-block;width:{rng.randrange(220, 420)}px;border:1px solid #ccc;font-family:Arial'><div style='background:#2563eb;color:#fff;padding:10px'>{rng.choice(WORDS)}</div>{items}</div>"


def poster(rng):
    lines = "".join(f"<div style='font-size:{rng.randrange(14, 60)}px'>{' '.join(rng.sample(WORDS, rng.randrange(1, 5)))}</div>" for _ in range(7))
    return f"<div id=it style='display:inline-block;width:520px;padding:30px;text-align:center;font-family:Georgia;background:{rng.choice(['#fef3c7', '#dcfce7', '#fee2e2'])}'>{lines}</div>"


KINDS = {"calendar": month, "chess": chess, "crossword": crossword, "keyboard": keyboard, "code": code,
         "people": chart_of_people, "menu": menu, "poster": poster}


def lookalikes(count):
    rng = random.Random(13)
    names = list(KINDS)
    picked = [names[at % len(names)] for at in range(count)]
    pages = [(KINDS[name](rng), 1 + at % 2) for at, name in enumerate(picked)]
    for at, (image, name) in enumerate(zip(shots(pages), picked)):
        yield f"{name}-{at}", image, None
