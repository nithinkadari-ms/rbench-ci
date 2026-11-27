"""Line-ending hazard: which checked-in files a clone with core.autocrlf=true would rewrite.

Git rewrites LF to CRLF on checkout for every file it takes for text: no `-text`/`binary`
attribute and no NUL byte in its first 8000 bytes. A PDF written with plain ASCII content
streams is such a file, and CRLF breaks its xref offsets and stream lengths. This counts those
files by extension (from `git ls-files --eol`, which reads the index, so the answer does not
depend on how this runner checked out). With --materialize DIR it writes CRLF copies of the
sample's affected documents, as a default Windows clone would have them, and a file list for
parse_sample.py --files, so the effect can be measured. Prints counts only.
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sample  # noqa: E402

BINARY_LIKE = {"pdf", "png", "jpg", "jpeg", "gif", "tif", "tiff", "webp", "docx", "pptx", "xlsx",
               "doc", "xls", "ppt", "odt", "odp", "ods", "zip", "onnx", "bin", "msg", "epub"}


def affected(repo, pathspecs=()):
    # Only paths present in the checkout: in a partial clone, reading other blobs would fetch them.
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1")
    command = ["git", "-C", repo, "ls-files", "--eol"]
    if pathspecs:
        command += ["--", *pathspecs]
    out = subprocess.run(command, capture_output=True, check=True, env=env)
    hits = []
    for raw in out.stdout.decode("utf-8", "replace").splitlines():
        try:
            meta, path = raw.split("\t", 1)
        except ValueError:
            continue
        fields = meta.split()
        index_eol = fields[0] if fields else ""
        attr = " ".join(fields[2:])
        # autocrlf converts only blobs with LF and no CR (a blob already holding CRLF is left).
        if index_eol != "i/lf":
            continue
        if "-text" in attr or "binary" in attr or "eol=lf" in attr:
            continue
        hits.append(path)
    return hits


def crlf(data):
    out = bytearray()
    previous = None
    for byte in data:
        if byte == 0x0A and previous != 0x0D:
            out += b"\r\n"
        else:
            out.append(byte)
        previous = byte
    return bytes(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", action="append", default=[], help="NAME=PATH of a git checkout")
    parser.add_argument("--only", action="append", default=[], help="NAME=PATHSPEC to limit a repository to")
    parser.add_argument("--out", required=True)
    parser.add_argument("--materialize", help="folder for CRLF copies of affected sample documents")
    parser.add_argument("--sample-repo")
    parser.add_argument("--sample-docling")
    args = parser.parse_args()
    report = {}
    affected_paths = set()
    for item in args.repo:
        name, path = item.split("=", 1)
        pathspecs = [spec.split("=", 1)[1] for spec in args.only if spec.split("=", 1)[0] == name]
        try:
            hits = affected(path, pathspecs)
        except (OSError, subprocess.CalledProcessError) as error:
            report[name] = {"error": type(error).__name__}
            continue
        by_ext = {}
        for hit in hits:
            ext = os.path.splitext(hit)[1].lower().lstrip(".") or "none"
            by_ext[ext] = by_ext.get(ext, 0) + 1
            affected_paths.add(os.path.normcase(os.path.abspath(os.path.join(path, hit))))
        binary = {k: v for k, v in by_ext.items() if k in BINARY_LIKE}
        report[name] = {"text_files_rewritten": len(hits), "binary_like_rewritten": binary,
                        "by_extension": by_ext}
        print(f"{name}: a core.autocrlf=true checkout rewrites {len(hits)} files; binary formats among them: "
              + (", ".join(f"{k} {v}" for k, v in sorted(binary.items())) or "none"))
    if args.materialize:
        os.makedirs(args.materialize, exist_ok=True)
        chosen = []
        for file_id, path in sample.select(args.sample_repo, args.sample_docling):
            if os.path.normcase(os.path.abspath(path)) not in affected_paths:
                continue
            if sample.extension_of(file_id) not in BINARY_LIKE:
                continue
            with open(path, "rb") as handle:
                data = handle.read()
            target = os.path.join(args.materialize, file_id)
            with open(target, "wb") as handle:
                handle.write(crlf(data))
            chosen.append([file_id, target])
        with open(os.path.join(args.materialize, "files.json"), "w", encoding="utf-8") as handle:
            json.dump(chosen, handle)
        report["materialized"] = len(chosen)
        print(f"CRLF copies of {len(chosen)} affected sample documents written for parsing")
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
