"""Read a saved harness document (ParsedDocument JSON) or plain docling.rs JSON into the views the
evaluations need: Markdown in the form OmniDocBench's evaluator expects, headings, list items,
tables as HTML, all text, text per page and plain chunks for the docling baseline retriever.

Markdown export (both systems the same way): headings as `#` lines (harness: section level; docling:
title level 1, section_header level+1), paragraphs, captions and footnotes as plain blocks, list
items as `- ` lines indented two spaces per nesting level, tables as HTML with rowspan, colspan and
<th> for header cells, formulas as `$$ ... $$` (harness: the LaTeX it stores; docling: its text),
code in fences. Pictures are left out except their captions; furniture (page headers, footers,
page numbers) is left out, and so are the harness's synthetic "Page headers and footers" and
"Hidden content" sections and its chart-value tables, which have no counterpart in docling."""
import html
import json


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cells_html(cells, header_flag):
    rows = {}
    for c in cells:
        rows.setdefault(c["r"], []).append(c)
    out = ["<table>"]
    for r in sorted(rows):
        out.append("<tr>")
        for c in sorted(rows[r], key=lambda c: c["c"]):
            tag = "th" if c.get(header_flag) else "td"
            a = (' rowspan="%d"' % c["rs"] if c["rs"] > 1 else "") + (' colspan="%d"' % c["cs"] if c["cs"] > 1 else "")
            out.append("<%s%s>%s</%s>" % (tag, a, html.escape(c.get("text") or ""), tag))
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)


def cells_text(cells):
    rows = {}
    for c in cells:
        rows.setdefault(c["r"], []).append(c)
    return "\n".join(" | ".join((c.get("text") or "").strip() for c in sorted(rows[r], key=lambda c: c["c"])) for r in sorted(rows))


# ------------------------------------------------------------------------- harness

class Harness:
    kind = "harness"

    def __init__(self, doc):
        self.doc = doc
        self.nodes = {n["id"]: n for n in doc["tree"]["nodes"]}
        self.tables = {t["node"]: t for t in doc.get("tables", [])}
        self.root = 0

    def pages(self):
        return len(self.doc.get("pages") or [])

    def page_of(self, n):
        p = n.get("pages")
        return p["start"] if p else None

    def skip_section(self, n):
        t = n.get("text") or ""
        return n["kind"] == "section" and (n.get("flags") or {}).get("synthetic_section") and (
            t == "Page headers and footers" or t.startswith("Hidden content"))

    def table_cells(self, t):
        return [dict(r=c["row"], c=c["col"], rs=c.get("row_span", 1), cs=c.get("col_span", 1), text=c.get("text"), h=c.get("is_header"))
                for c in t.get("cells") or []]

    def blocks(self):
        """(kind, text, depth or level, page, node) in reading order, body layer only."""
        out = []

        def walk(nid, list_depth, in_picture):
            n = self.nodes.get(nid)
            if n is None or n.get("layer", "body") != "body":
                return
            k = n["kind"]
            if self.skip_section(n):
                return
            kids = n.get("children") or []
            if in_picture and k not in ("caption", "footnote"):
                for c in kids:
                    walk(c, list_depth, True)
                return
            if k == "section":
                if not (n.get("flags") or {}).get("synthetic_section"):
                    out.append(("heading", n.get("text") or "", n.get("level") or 1, self.page_of(n), n))
            elif k == "heading":
                out.append(("heading", n.get("text") or "", n.get("level") or 1, self.page_of(n), n))
            elif k == "table":
                t = self.tables.get(nid)
                if t and not t.get("chart") and t.get("cells"):
                    out.append(("table", t, 0, self.page_of(n), n))
                for c in kids:
                    cn = self.nodes.get(c)
                    if cn and cn["kind"] in ("caption", "footnote"):
                        walk(c, list_depth, False)
                return
            elif k == "picture":
                for c in kids:
                    walk(c, list_depth, True)
                return
            elif k == "list":
                for c in kids:
                    walk(c, list_depth + 1, False)
                return
            elif k == "list_item":
                out.append(("list_item", n.get("text") or "", max(1, list_depth), self.page_of(n), n))
            elif k == "formula":
                f = n.get("formula") or {}
                out.append(("formula", f.get("latex") or n.get("text") or "", 0, self.page_of(n), n))
            elif k == "code":
                out.append(("code", n.get("text") or "", 0, self.page_of(n), n))
            elif k in ("paragraph", "caption", "footnote"):
                out.append((k, n.get("text") or "", 0, self.page_of(n), n))
            elif k == "table_row_group":
                return
            for c in kids:
                walk(c, list_depth, False)
        for c in self.nodes[self.root].get("children") or []:
            walk(c, 0, False)
        return out

    def table_html(self, t):
        return cells_html(self.table_cells(t), "h")

    def table_text(self, t):
        return cells_text(self.table_cells(t))

    def table_pages(self, t, n):
        ps = {p["page"] for p in t.get("parts") or [] if p.get("page")}
        if not ps and n.get("pages"):
            ps = set(range(n["pages"]["start"], n["pages"]["end"] + 1))
        return ps

    def all_text(self):
        parts = [n.get("text") or "" for n in self.nodes.values()]
        for t in self.tables.values():
            parts += [c.get("text") or "" for c in t.get("cells") or []]
        return "\n".join(parts)

    def page_texts(self):
        out = {}
        for n in self.nodes.values():
            if n.get("layer", "body") != "body" or not n.get("pages") or n["kind"] in ("section", "document", "list", "table", "page"):
                continue
            out.setdefault(n["pages"]["start"], []).append(n.get("text") or "")
        for nid, t in self.tables.items():
            n = self.nodes.get(nid)
            if n and n.get("pages"):
                for row in self.table_text(t).split("\n"):
                    out.setdefault(n["pages"]["start"], []).append(row)
        return out

    def body_tokens(self):
        return sum(n.get("token_count") or 0 for n in self.nodes.values() if n.get("layer", "body") == "body")


# ------------------------------------------------------------------------- docling

PIC = ("picture", "chart")


class Docling:
    kind = "docling"

    def __init__(self, doc):
        self.doc = doc

    def res(self, ref):
        _, kind, idx = ref.split("/")
        return self.doc[kind][int(idx)]

    def pages(self):
        return len(self.doc.get("pages") or {})

    @staticmethod
    def page_of(it):
        pr = it.get("prov") or []
        return pr[0].get("page_no") if pr else None

    def table_cells(self, t):
        out = []
        for c in (t.get("data") or {}).get("table_cells") or []:
            r = c.get("start_row_offset_idx", 0)
            cc = c.get("start_col_offset_idx", 0)
            out.append(dict(r=r, c=cc, rs=max(1, c.get("end_row_offset_idx", r + 1) - r), cs=max(1, c.get("end_col_offset_idx", cc + 1) - cc),
                            text=c.get("text"), h=c.get("column_header")))
        return out

    def blocks(self):
        out = []

        def walk(node, list_depth, inside):
            for ch in node.get("children", []):
                it = self.res(ch["$ref"])
                lab = it.get("label")
                ref = it.get("self_ref", "")
                if inside and lab not in ("caption", "footnote"):
                    walk(it, list_depth, inside)
                    continue
                t = (it.get("text") or "").strip()
                pg = self.page_of(it)
                if ref.startswith("#/groups"):
                    walk(it, list_depth + (1 if lab in ("list", "ordered_list") else 0), inside)
                    continue
                if lab == "title":
                    out.append(("heading", t, 1, pg, it))
                elif lab == "section_header":
                    out.append(("heading", t, int(it.get("level") or 1) + 1, pg, it))
                elif lab == "table":
                    if self.table_cells(it):
                        out.append(("table", it, 0, pg, it))
                    walk(it, list_depth, "table")
                    continue
                elif lab in PIC:
                    walk(it, list_depth, "picture")
                    continue
                elif lab == "list_item":
                    out.append(("list_item", t, max(1, list_depth), pg, it))
                elif lab == "formula":
                    out.append(("formula", t, 0, pg, it))
                elif lab == "code":
                    out.append(("code", t, 0, pg, it))
                elif lab in ("caption", "footnote"):
                    out.append((lab, t, 0, pg, it))
                elif lab in ("page_header", "page_footer"):
                    pass
                elif t:
                    out.append(("paragraph", t, 0, pg, it))
                walk(it, list_depth, inside)
        walk(self.doc["body"], 0, None)
        return out

    def table_html(self, t):
        return cells_html(self.table_cells(t), "h")

    def table_text(self, t):
        return cells_text(self.table_cells(t))

    def table_pages(self, t, it):
        return {p.get("page_no") for p in it.get("prov") or [] if p.get("page_no")}

    def all_text(self):
        parts = [t.get("text") or "" for t in self.doc.get("texts", [])]
        for t in self.doc.get("tables", []):
            parts += [c.get("text") or "" for c in (t.get("data") or {}).get("table_cells") or []]
        return "\n".join(parts)

    def page_texts(self):
        out = {}
        for kind, payload, _, pg, _ in self.blocks():
            if pg is None:
                continue
            if kind == "table":
                out.setdefault(pg, []).extend(self.table_text(payload).split("\n"))
            else:
                out.setdefault(pg, []).append(payload)
        return out


def open_doc(path, system):
    d = load(path)
    return Harness(d) if system == "harness" else Docling(d)


def markdown(view):
    parts = []
    for kind, payload, lv, _, _ in view.blocks():
        if kind == "heading":
            if payload.strip():
                parts.append("#" * min(6, max(1, lv)) + " " + payload.strip())
        elif kind == "table":
            parts.append(view.table_html(payload))
        elif kind == "formula":
            if payload.strip():
                parts.append("$$\n" + payload.strip() + "\n$$")
        elif kind == "code":
            if payload.strip():
                parts.append("```\n" + payload.rstrip() + "\n```")
        elif kind == "list_item":
            if payload.strip():
                parts.append("  " * (lv - 1) + "- " + payload.strip())
        elif payload.strip():
            parts.append(payload.strip())
    return "\n\n".join(parts) + "\n"


def headings(view):
    return [dict(text=p, level=lv) for kind, p, lv, _, _ in view.blocks() if kind == "heading" and p.strip()]


def list_items(view):
    return [dict(text=p, depth=lv) for kind, p, lv, _, _ in view.blocks() if kind == "list_item" and p.strip()]


def tables(view):
    out = []
    for kind, payload, _, pg, node in view.blocks():
        if kind == "table":
            cells = view.table_cells(payload)
            out.append(dict(pages=sorted(view.table_pages(payload, node)) or ([pg] if pg else []), html=view.table_html(payload),
                            text=" ".join(c.get("text") or "" for c in cells),
                            rows=1 + max((c["r"] + c["rs"] - 1 for c in cells), default=-1),
                            cols=1 + max((c["c"] + c["cs"] - 1 for c in cells), default=-1)))
    return out


def chunks(view, enc, target=320, maximum=512):
    """Plain chunking for the docling baseline: blocks in reading order packed under their nearest
    heading into chunks of about `target` tokens (a block over `maximum` is split by words)."""
    out, cur, cur_tok, cur_pages, heading = [], [], 0, set(), ""

    def flush():
        nonlocal cur, cur_tok, cur_pages
        if cur:
            text = ((heading + "\n") if heading else "") + "\n".join(cur)
            out.append(dict(text=text, pages=sorted(p for p in cur_pages if p)))
        cur, cur_tok, cur_pages = [], 0, set()
    for kind, payload, _, pg, _ in view.blocks():
        if kind == "heading":
            flush()
            heading = payload.strip()
            continue
        text = view.table_text(payload) if kind == "table" else payload
        if not text.strip():
            continue
        tok = len(enc.encode(text, disallowed_special=()))
        if tok > maximum:
            flush()
            words = text.split()
            step = max(50, int(len(words) * target / tok))
            for i in range(0, len(words), step):
                cur, cur_tok, cur_pages = [" ".join(words[i:i + step])], target, {pg}
                flush()
            continue
        if cur and cur_tok + tok > target:
            flush()
        cur.append(text)
        cur_tok += tok
        cur_pages.add(pg)
    flush()
    return out
