"""Reduces a harness ParsedDocument (tree JSON) to the parts compared across platforms.

Random parts (file UUID, node IDs) are dropped. What stays: nodes in document order (kind,
level, layer, normalised text, first box), headings, tables (shape, header rows, structure
model, cells), pictures (class, confidence, kept), page count, warnings and partial state.
"""

import json
import re

SPACE = re.compile(r"\s+")
DIGITS = re.compile(r"\d+")
PATHISH = re.compile(r"([A-Za-z]:)?[\\/][^\s\"'()]+")


def norm(text):
    return SPACE.sub(" ", text or "").strip()


def _order(nodes):
    by_id = {node.get("id"): node for node in nodes}
    root = by_id.get(0) or (nodes[0] if nodes else None)
    if root is None:
        return []
    ordered, stack, seen = [], [root], set()
    while stack:
        node = stack.pop()
        key = node.get("id")
        if key in seen:
            continue
        seen.add(key)
        ordered.append(node)
        children = [by_id[c] for c in node.get("children") or [] if c in by_id]
        stack.extend(reversed(children))
    # Nodes unreachable from the root (should not happen) keep their array order at the end.
    ordered.extend(n for n in nodes if n.get("id") not in seen)
    return ordered


def _box(node):
    boxes = node.get("bboxes") or []
    if not boxes:
        return None
    b = boxes[0]
    try:
        return [b.get("page"), round(float(b["left"]), 2), round(float(b["top"]), 2),
                round(float(b["right"]), 2), round(float(b["bottom"]), 2)]
    except (KeyError, TypeError, ValueError):
        return None


def _warning_key(text):
    return DIGITS.sub("#", PATHISH.sub("<path>", norm(text)))[:300]


def summarize(document):
    tree = document.get("tree") or {}
    nodes = tree.get("nodes") or []
    ordered = _order(nodes)
    out_nodes, boxes, headings = [], [], []
    for node in ordered:
        kind = node.get("kind")
        if kind == "document":
            continue
        text = norm(node.get("text"))
        level = node.get("level")
        layer = node.get("layer") or "body"
        out_nodes.append([kind, level, layer, text])
        boxes.append(_box(node))
        if kind in ("section", "heading") and not (node.get("flags") or {}).get("synthetic_section"):
            headings.append([level, text])
    tables = []
    for table in document.get("tables") or []:
        cells = sorted(
            [c.get("row"), c.get("col"), c.get("row_span"), c.get("col_span"), norm(c.get("text"))]
            for c in table.get("cells") or []
        )
        tables.append({
            "rows": table.get("n_rows"),
            "cols": table.get("n_cols"),
            "header_rows": table.get("header_rows"),
            "model": table.get("structure_model"),
            "chart": bool(table.get("chart")),
            "cells": cells,
        })
    pictures = []
    for picture in document.get("pictures") or []:
        cls = picture.get("class") or {}
        pictures.append([
            cls.get("label"),
            round(float(cls["confidence"]), 4) if cls.get("confidence") is not None else None,
            bool(picture.get("kept")),
        ])
    warnings = document.get("warnings") or []
    return {
        "format": document.get("format"),
        "pages": len(document.get("pages") or []),
        "partial": bool(document.get("partial")),
        "failed_pages": len(document.get("failed_pages") or []),
        "warnings": len(warnings),
        "warning_keys": sorted({_warning_key(w) for w in warnings}),
        "links": len(tree.get("links") or []),
        "nodes": out_nodes,
        "boxes": boxes,
        "headings": headings,
        "tables": tables,
        "pictures": pictures,
    }


def summarize_file(path):
    with open(path, "r", encoding="utf-8") as handle:
        return summarize(json.load(handle))
