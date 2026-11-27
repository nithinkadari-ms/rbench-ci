"""The fixed sample of real files every platform parses.

The sample is defined by rules, not by a committed list, so this public repository names no
private fixture: every file with a listed extension directly inside each listed folder, in
sorted order. The source commit and the docling.rs tag fix the content; each platform records
the SHA-256 of every input, so the comparison sees when two platforms did not read the same
bytes (a Windows checkout with core.autocrlf=true, for example).
"""

import hashlib
import os

DOCUMENTS = {".pdf", ".docx", ".pptx", ".xlsx"}

REPO_RULES = [
    ("eval/docx/files", {".docx"}),
    ("eval/pptx/files", {".pptx"}),
    ("eval/xlsx/files", {".xlsx"}),
    ("crates/contextual-worker/tests/fixtures/edge", DOCUMENTS),
    ("crates/contextual-worker/tests/fixtures/trust", DOCUMENTS),
    ("crates/contextual-worker/tests/fixtures/tables", DOCUMENTS),
    ("crates/contextual-worker/tests/fixtures/forms", DOCUMENTS),
    ("crates/contextual-worker/tests/fixtures/formulas", DOCUMENTS),
    ("crates/contextual-worker/tests/fixtures/charts", DOCUMENTS),
]

# docling.rs v2.84.0 tests/data/<format>/sources, every regular file directly inside.
DOCLING_FORMATS = [
    "pdf", "scanned", "docx", "pptx", "xlsx", "html", "md", "csv", "rtf", "odf", "doc", "xls",
    "ppt", "epub", "tiff", "webp", "email", "asciidoc", "jats", "mhtml", "pages", "numbers",
    "keynote",
]
# LaTeX sources are folders of several files; only the single-file examples are parsed.
DOCLING_EXTRA = [("latex", {".tex"})]


def file_id(origin, relative):
    return origin + "__" + relative.replace("\\", "/").replace("/", "__")


def _listed(root, relative, extensions):
    folder = os.path.join(root, *relative.split("/"))
    if not os.path.isdir(folder):
        return []
    found = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        if extensions is not None and os.path.splitext(name)[1].lower() not in extensions:
            continue
        found.append((relative + "/" + name, path))
    return found


def select(repo_root, docling_data, only_ext=None):
    """Returns [(id, absolute path)] sorted by id. `docling_data` is docling.rs's tests/data."""
    chosen = []
    if repo_root:
        for relative, extensions in REPO_RULES:
            for rel, path in _listed(repo_root, relative, extensions):
                chosen.append((file_id("repo", rel), path))
    if docling_data:
        for fmt in DOCLING_FORMATS:
            for rel, path in _listed(docling_data, fmt + "/sources", None):
                chosen.append((file_id("docling", rel), path))
        for fmt, extensions in DOCLING_EXTRA:
            for rel, path in _listed(docling_data, fmt + "/sources", extensions):
                chosen.append((file_id("docling", rel), path))
    if only_ext:
        wanted = {e.lower() if e.startswith(".") else "." + e.lower() for e in only_ext}
        chosen = [(i, p) for i, p in chosen if os.path.splitext(p)[1].lower() in wanted]
    chosen.sort()
    return chosen


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def extension_of(file_id_value):
    name = file_id_value.rsplit("__", 1)[-1]
    ext = os.path.splitext(name)[1].lower()
    return ext.lstrip(".") or "none"


def group_of(file_id_value):
    """A coarse group for reports: the origin and the folder (docling format or fixture set)."""
    parts = file_id_value.split("__")
    if parts[0] == "docling" and len(parts) > 1:
        return "docling/" + parts[1]
    if parts[0] == "repo" and len(parts) > 3 and parts[1] == "eval":
        return "repo/eval-" + parts[2]
    if parts[0] == "repo" and len(parts) > 2:
        return "repo/" + parts[-2]
    return parts[0]
