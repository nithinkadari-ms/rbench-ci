"""Draws a few fixed pages the way the harness does, for a cross-platform image comparison.

PDF pages through `contextual-worker --render-page` (docling.rs's renderer), Word and
PowerPoint pages through wordcraft-cli / deckcraft-cli, each started like
contextual-parse/src/render.rs starts them: a cleared environment with only the pass-through
variables and the per-side pixel cap. Writes <out>/<name>.png and <out>/renders.json.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

PASS_THROUGH = ["PATH", "SYSTEMROOT", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL"]
SIDE_CAP = "10000"  # isqrt(limits.max_image_pixels default 100_000_000)


def png_size(data):
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True)
    parser.add_argument("--docx-renderer")
    parser.add_argument("--pptx-renderer")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--docling", required=True, help="docling.rs tests/data")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    repo, data = args.repo, args.docling
    jobs = [
        ("pdf_2206_p1", args.worker, lambda src, out: ["--render-page", src, "1", "1.000", out],
         os.path.join(data, "pdf", "sources", "2206.01062.pdf")),
        ("pdf_base14_p1", args.worker, lambda src, out: ["--render-page", src, "1", "1.000", out],
         os.path.join(data, "pdf", "sources", "base14_fonts.pdf")),
        ("pdf_redp5110_p2", args.worker, lambda src, out: ["--render-page", src, "2", "1.000", out],
         os.path.join(data, "pdf", "sources", "redp5110_sampled.pdf")),
        ("docx_t01_p1", args.docx_renderer, lambda src, out: ["render", src, out, "--page", "1", "--scale", "1.000"],
         os.path.join(repo, "eval", "docx", "files", "t01_headings.docx")),
        ("docx_t03_p1", args.docx_renderer, lambda src, out: ["render", src, out, "--page", "1", "--scale", "1.000"],
         os.path.join(repo, "eval", "docx", "files", "t03_tables.docx")),
        ("pptx_p01_s0", args.pptx_renderer, lambda src, out: ["render", src, "--slide", "0", "--scale", "1.000", out],
         os.path.join(repo, "eval", "pptx", "files", "p01_titles.pptx")),
        ("pptx_p03_s0", args.pptx_renderer, lambda src, out: ["render", src, "--slide", "0", "--scale", "1.000", out],
         os.path.join(repo, "eval", "pptx", "files", "p03_table.pptx")),
    ]
    env = {key: os.environ[key] for key in PASS_THROUGH if key in os.environ}
    env["DOCLING_RS_MAX_RENDER_PIXELS"] = SIDE_CAP
    results, failures = {}, 0
    for name, tool, arguments, source in jobs:
        if not tool or not os.path.exists(tool) and not os.path.exists(tool + ".exe"):
            results[name] = {"status": "no_tool"}
            continue
        target = os.path.join(args.out, name + ".png")
        scratch = tempfile.mkdtemp(prefix="portability-render-")
        temporary = os.path.join(scratch, "page.png")
        started = time.monotonic()
        try:
            done = subprocess.run([tool, *arguments(source, temporary)], env=env, capture_output=True, timeout=300)
            status = "ok" if done.returncode == 0 and os.path.exists(temporary) else f"exit {done.returncode}"
        except subprocess.TimeoutExpired:
            status = "timeout"
        seconds = round(time.monotonic() - started, 2)
        record = {"status": status, "seconds": seconds}
        if status == "ok":
            with open(temporary, "rb") as handle:
                png = handle.read()
            with open(target, "wb") as handle:
                handle.write(png)
            record.update({"bytes": len(png), "size": png_size(png), "sha256": hashlib.sha256(png).hexdigest()})
        else:
            failures += 1
        results[name] = record
        for remove, leftover in ((os.remove, temporary), (os.rmdir, scratch)):
            try:
                remove(leftover)
            except OSError:
                pass
    with open(os.path.join(args.out, "renders.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=1, sort_keys=True)
    line = "renders: " + ", ".join(f"{k} {v['status']}" for k, v in sorted(results.items()))
    print(line)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(line + "\n\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
