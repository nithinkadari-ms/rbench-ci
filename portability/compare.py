"""Compares the parse outputs, renders, tests and stages of every platform.

Reads the decrypted artifacts under --root (any depth): summary.json + inputs.json of each
parse run (platform name inside summary.json), meta.json, tests.json, stages.json and
renders/renders.json of each job, docker-tools.json of the Docker job. Every platform is
compared with --baseline file by file:

  status      parse status differs (ok on one, failed / rejected / crash on the other)
  text        node texts in document order: share of words changed (difflib over nodes, then
              over the words of the changed nodes)
  structure   node kinds, heading levels and layers where the text is the same
  headings    the (level, text) list of sections and headings
  tables      count, shape (rows x cols), header rows, cell texts, the structure model chosen
  pictures    count, class label, kept; largest confidence change
  boxes       for nodes matched with equal content: coordinate drift in points
  pages / warnings  counts

report.md holds aggregates only (counts, shares, by format group); details.json holds the
per-file numbers and stays in the encrypted artifact.
"""

import argparse
import difflib
import itertools
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sample  # noqa: E402

try:
    from PIL import Image, ImageChops
except ImportError:  # image comparison is skipped without Pillow
    Image = None

BUCKETS = [(0.0, "0"), (0.001, "<=0.1%"), (0.01, "<=1%"), (0.05, "<=5%"), (float("inf"), ">5%")]


def load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def discover(root):
    parses, jobs = {}, {}
    for folder, _, names in os.walk(root):
        if "summary.json" in names:
            data = load(os.path.join(folder, "summary.json"))
            inputs = load(os.path.join(folder, "inputs.json")) if "inputs.json" in names else {}
            parses[data["platform"]] = {"summary": data, "inputs": inputs}
        if "meta.json" in names:
            meta = load(os.path.join(folder, "meta.json"))
            job = jobs.setdefault(meta.get("platform", folder), {})
            job["meta"] = meta
            for extra in ("tests.json", "stages.json", "docker-tools.json", "postgres.json", "eol.json"):
                if extra in names:
                    job[extra.split(".")[0]] = load(os.path.join(folder, extra))
            renders = os.path.join(folder, "renders", "renders.json")
            if os.path.exists(renders):
                job["renders"] = load(renders)
                job["renders_dir"] = os.path.join(folder, "renders")
    return parses, jobs


def words(texts):
    return " ".join(texts).split()


def node_diff(a, b):
    keys_a = [tuple(n) for n in a]
    keys_b = [tuple(n) for n in b]
    full = difflib.SequenceMatcher(None, keys_a, keys_b, autojunk=False)
    texts_a = [n[3] for n in a]
    texts_b = [n[3] for n in b]
    changed_words = 0
    pairs = []
    for tag, i1, i2, j1, j2 in full.get_opcodes():
        if tag == "equal":
            pairs.extend(zip(range(i1, i2), range(j1, j2)))
            continue
        wa, wb = words(texts_a[i1:i2]), words(texts_b[j1:j2])
        matched = sum(m.size for m in difflib.SequenceMatcher(None, wa, wb, autojunk=False).get_matching_blocks())
        changed_words += max(len(wa), len(wb)) - matched
    text_only = difflib.SequenceMatcher(None, texts_a, texts_b, autojunk=False)
    text_equal = sum(m.size for m in text_only.get_matching_blocks())
    full_equal = sum(m.size for m in full.get_matching_blocks())
    total_words = max(len(words(texts_a)), 1)
    return {
        "nodes": [len(a), len(b)],
        "text_identical": texts_a == texts_b,
        "structure_identical": keys_a == keys_b,
        "words_changed": changed_words,
        "words_changed_share": changed_words / total_words,
        "structure_changes": max(text_equal - full_equal, 0),
    }, pairs


def box_drift(boxes_a, boxes_b, pairs):
    drifts = []
    for i, j in pairs:
        x, y = boxes_a[i], boxes_b[j]
        if not x or not y or x[0] != y[0]:
            continue
        drifts.append(max(abs(p - q) for p, q in zip(x[1:], y[1:])))
    return drifts


def seq_changes(a, b):
    a, b = [json.dumps(x) for x in a], [json.dumps(x) for x in b]
    matched = sum(m.size for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return max(len(a), len(b)) - matched


def table_diff(a, b):
    shape = abs(len(a) - len(b))
    cells_changed, model_flips, header_changes = 0, 0, 0
    for x, y in zip(a, b):
        if (x["rows"], x["cols"]) != (y["rows"], y["cols"]):
            shape += 1
            continue
        if x["header_rows"] != y["header_rows"]:
            header_changes += 1
        if x["model"] != y["model"]:
            model_flips += 1
        cx = {(c[0], c[1]): c for c in x["cells"]}
        cy = {(c[0], c[1]): c for c in y["cells"]}
        for key in set(cx) | set(cy):
            if cx.get(key) != cy.get(key):
                cells_changed += 1
    return {"tables": [len(a), len(b)], "shape_changes": shape, "cells_changed": cells_changed,
            "model_flips": model_flips, "header_changes": header_changes}


def picture_diff(a, b):
    labels = sum(1 for x, y in zip(a, b) if x[0] != y[0]) + abs(len(a) - len(b))
    kept = sum(1 for x, y in zip(a, b) if x[2] != y[2])
    deltas = [abs(x[1] - y[1]) for x, y in zip(a, b) if x[1] is not None and y[1] is not None]
    return {"pictures": [len(a), len(b)], "label_changes": labels, "kept_changes": kept,
            "max_confidence_delta": max(deltas) if deltas else 0.0}


def compare_file(a, b):
    nodes, pairs = node_diff(a["nodes"], b["nodes"])
    drifts = box_drift(a["boxes"], b["boxes"], pairs)
    result = {
        "nodes": nodes,
        "headings_changed": seq_changes(a["headings"], b["headings"]),
        "tables": table_diff(a["tables"], b["tables"]),
        "pictures": picture_diff(a["pictures"], b["pictures"]),
        "pages": [a["pages"], b["pages"]],
        "warnings": [a["warnings"], b["warnings"]],
        "warning_keys_equal": a.get("warning_keys") == b.get("warning_keys"),
        "partial": [a["partial"], b["partial"]],
        "drift_max_pt": max(drifts) if drifts else 0.0,
        "drift_over_half_pt": sum(1 for d in drifts if d > 0.5),
        "drift_pairs": len(drifts),
    }
    t, p = result["tables"], result["pictures"]
    result["identical"] = (
        nodes["structure_identical"] and result["headings_changed"] == 0 and t["shape_changes"] == 0
        and t["cells_changed"] == 0 and t["model_flips"] == 0 and t["header_changes"] == 0
        and p["label_changes"] == 0 and p["kept_changes"] == 0 and a["pages"] == b["pages"]
        and a["warnings"] == b["warnings"] and a["partial"] == b["partial"]
    )
    return result


def bucket(share):
    for limit, name in BUCKETS:
        if share <= limit:
            return name
    return BUCKETS[-1][1]


def compare_platform(base, other):
    sa, sb = base["summary"], other["summary"]
    ids = sorted(set(sa["results"]) & set(sb["results"]))
    details, agg = {}, {
        "common": len(ids), "input_mismatch": 0, "status_diff": {}, "both_ok": 0, "identical": 0,
        "text_diff": 0, "structure_diff": 0, "heading_diff": 0, "table_shape_files": 0, "table_shape_tables": 0,
        "table_cell_files": 0, "table_cells": 0, "model_flip_tables": 0, "picture_label_files": 0,
        "picture_labels": 0, "picture_kept": 0, "page_diff": 0, "warning_diff": 0, "partial_diff": 0,
        "drift_pairs": 0, "drift_over_half_pt": 0, "drift_max_pt": 0.0, "buckets": {n: 0 for _, n in BUCKETS},
        "word_shares": [], "groups": {}, "seconds": [0.0, 0.0], "max_conf_delta": 0.0,
    }
    for file_id in ids:
        group = agg["groups"].setdefault(sample.group_of(file_id), {"files": 0, "differ": 0, "status": 0})
        group["files"] += 1
        ia, ib = base["inputs"].get(file_id, {}), other["inputs"].get(file_id, {})
        if ia.get("sha256") and ib.get("sha256") and ia["sha256"] != ib["sha256"]:
            agg["input_mismatch"] += 1
        ra, rb = sa["results"][file_id], sb["results"][file_id]
        if ra.get("status") != rb.get("status"):
            key = f"{ra.get('status')} -> {rb.get('status')}"
            agg["status_diff"][key] = agg["status_diff"].get(key, 0) + 1
            group["status"] += 1
            details[file_id] = {"status": [ra.get("status"), rb.get("status")]}
            continue
        if ra.get("status") != "ok" or file_id not in sa["files"] or file_id not in sb["files"]:
            continue
        agg["both_ok"] += 1
        agg["seconds"][0] += ra.get("seconds") or 0
        agg["seconds"][1] += rb.get("seconds") or 0
        result = compare_file(sa["files"][file_id], sb["files"][file_id])
        details[file_id] = result
        nodes, tables, pictures = result["nodes"], result["tables"], result["pictures"]
        if result["identical"]:
            agg["identical"] += 1
        else:
            group["differ"] += 1
        share = nodes["words_changed_share"]
        if not nodes["text_identical"]:
            agg["text_diff"] += 1
            agg["word_shares"].append(share)
        agg["buckets"][bucket(share)] += 1
        agg["structure_diff"] += 1 if nodes["structure_changes"] else 0
        agg["heading_diff"] += 1 if result["headings_changed"] else 0
        if tables["shape_changes"]:
            agg["table_shape_files"] += 1
            agg["table_shape_tables"] += tables["shape_changes"]
        if tables["cells_changed"]:
            agg["table_cell_files"] += 1
            agg["table_cells"] += tables["cells_changed"]
        agg["model_flip_tables"] += tables["model_flips"]
        if pictures["label_changes"]:
            agg["picture_label_files"] += 1
            agg["picture_labels"] += pictures["label_changes"]
        agg["picture_kept"] += pictures["kept_changes"]
        agg["max_conf_delta"] = max(agg["max_conf_delta"], pictures["max_confidence_delta"])
        agg["page_diff"] += 1 if result["pages"][0] != result["pages"][1] else 0
        agg["warning_diff"] += 1 if result["warnings"][0] != result["warnings"][1] else 0
        agg["partial_diff"] += 1 if result["partial"][0] != result["partial"][1] else 0
        agg["drift_pairs"] += result["drift_pairs"]
        agg["drift_over_half_pt"] += result["drift_over_half_pt"]
        agg["drift_max_pt"] = max(agg["drift_max_pt"], result["drift_max_pt"])
    return agg, details


def differs(base, other):
    sa, sb = base["summary"], other["summary"]
    count = total = 0
    for file_id in set(sa["files"]) & set(sb["files"]):
        total += 1
        if not compare_file(sa["files"][file_id], sb["files"][file_id])["identical"]:
            count += 1
    status = sum(1 for i in set(sa["results"]) & set(sb["results"])
                 if sa["results"][i].get("status") != sb["results"][i].get("status"))
    return count, total, status


def image_diff(path_a, path_b):
    if Image is None:
        return None
    a, b = Image.open(path_a).convert("RGB"), Image.open(path_b).convert("RGB")
    if a.size != b.size:
        return {"size": [list(a.size), list(b.size)]}
    diff = ImageChops.difference(a, b)
    data = list(diff.getdata())
    channel_sum = sum(sum(px) for px in data)
    over = sum(1 for px in data if max(px) > 16)
    return {"mean_abs": round(channel_sum / (len(data) * 3), 3), "pixels_over_16": round(over / len(data), 5)}


def pct(x):
    return f"{100 * x:.2f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--baseline", default="linux-x64")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    parses, jobs = discover(args.root)
    lines = ["# Portability comparison", ""]

    lines += ["## Platforms", "", "| platform | OS | CPU | threads | memory MiB | ISA | fonts | max GLIBC (worker) |",
              "|---|---|---|---|---|---|---|---|"]
    for name, job in sorted(jobs.items()):
        meta = job.get("meta", {})
        cpu = meta.get("cpu", {})
        worker = next((v for k, v in (meta.get("binaries") or {}).items() if k.startswith("contextual-worker")), {})
        lines.append(f"| {name} | {meta.get('os', {}).get('platform', '?')} | {cpu.get('model') or cpu.get('arm_part') or '?'} "
                     f"| {cpu.get('logical_cpus')} | {cpu.get('memory_mib')} | {' '.join(cpu.get('isa') or [])} "
                     f"| {meta.get('fonts', {}).get('font_files')} | {worker.get('max_glibc', '-')} |")
    lines.append("")

    stage_names = sorted({s for job in jobs.values() for s in (job.get("stages") or {})})
    if stage_names:
        lines += ["## Stages", "", "| platform | " + " | ".join(stage_names) + " |",
                  "|---|" + "---|" * len(stage_names)]
        for name, job in sorted(jobs.items()):
            stages = job.get("stages") or {}
            lines.append(f"| {name} | " + " | ".join(stages.get(s, "-") for s in stage_names) + " |")
        lines.append("")

    lines += ["## Tests", "", "| platform | run | exit | passed | failed | ignored | self-skipped | failed tests |",
              "|---|---|---|---|---|---|---|---|"]
    for name, job in sorted(jobs.items()):
        for run in job.get("tests") or []:
            t = run["tests"]
            failed = ", ".join(run["failed_tests"][:12]) + (" ..." if len(run["failed_tests"]) > 12 else "")
            lines.append(f"| {name} | {run['name']} | {run['status']} | {t['passed']} | {t['failed']} | {t['ignored']} "
                         f"| {run['self_skipped']} | {failed or '-'} |")
    lines.append("")

    details = {}
    if args.baseline not in parses:
        lines += [f"Baseline {args.baseline} has no parse output; parse comparison skipped.", ""]
    else:
        base = parses[args.baseline]
        lines += [f"## Parse outputs against {args.baseline}", "",
                  "Files: parsed on both; identical = same node kinds, levels, layers and texts, headings, "
                  "table shapes, cells and structure models, picture classes, page and warning counts "
                  "(boxes and confidences are measured separately).", "",
                  "| platform | common | inputs differ | status differs | both ok | identical | text differs | "
                  "words changed mean / max | structure | headings | table shapes (files/tables) | "
                  "cells (files/cells) | model flips | picture classes (files/pics) | pages | warnings | "
                  "boxes >0.5pt / max | time vs baseline |",
                  "|" + "---|" * 18]
        group_tables = []
        for name in sorted(parses):
            if name == args.baseline:
                continue
            agg, per_file = compare_platform(base, parses[name])
            details[name] = {"aggregate": {k: v for k, v in agg.items() if k != "word_shares"}, "files": per_file}
            shares = agg["word_shares"]
            mean_max = f"{pct(statistics.mean(shares))} / {pct(max(shares))}" if shares else "-"
            status = ", ".join(f"{k} {v}" for k, v in sorted(agg["status_diff"].items())) or "0"
            ratio = (f"{agg['seconds'][1] / agg['seconds'][0]:.2f}x" if agg["seconds"][0] else "-")
            drift = (f"{pct(agg['drift_over_half_pt'] / agg['drift_pairs'])} / {agg['drift_max_pt']:.1f}"
                     if agg["drift_pairs"] else "-")
            lines.append(
                f"| {name} | {agg['common']} | {agg['input_mismatch']} | {status} | {agg['both_ok']} | {agg['identical']} "
                f"| {agg['text_diff']} | {mean_max} | {agg['structure_diff']} | {agg['heading_diff']} "
                f"| {agg['table_shape_files']}/{agg['table_shape_tables']} | {agg['table_cell_files']}/{agg['table_cells']} "
                f"| {agg['model_flip_tables']} | {agg['picture_label_files']}/{agg['picture_labels']} "
                f"| {agg['page_diff']} | {agg['warning_diff']} | {drift} | {ratio} |")
            buckets = ", ".join(f"{k}: {v}" for k, v in agg["buckets"].items())
            differing = {g: v for g, v in agg["groups"].items() if v["differ"] or v["status"]}
            group_tables.append((name, buckets, differing, agg["max_conf_delta"]))
        lines.append("")
        lines += ["### Words changed per file (both ok)", ""]
        for name, buckets, differing, conf in group_tables:
            groups = "; ".join(f"{g} {v['differ']}+{v['status']} of {v['files']}" for g, v in sorted(differing.items()))
            lines.append(f"- {name}: {buckets}; largest picture-confidence change {conf:.4f}; "
                         f"groups with differences (content+status of files): {groups or 'none'}")
        lines.append("")

        names = sorted(parses)
        lines += ["### Files that differ, every pair", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        matrix = {}
        for x, y in itertools.combinations(names, 2):
            matrix[(x, y)] = matrix[(y, x)] = differs(parses[x], parses[y])
        for x in names:
            cells = []
            for y in names:
                if x == y:
                    cells.append("-")
                else:
                    count, total, status = matrix[(x, y)]
                    cells.append(f"{count}/{total}" + (f" (+{status} status)" if status else ""))
            lines.append(f"| {x} | " + " | ".join(cells) + " |")
        lines.append("")

    base_job = jobs.get(args.baseline, {})
    if base_job.get("renders"):
        lines += [f"## Page images against {args.baseline}", "", "| platform | render | result |", "|---|---|---|"]
        for name, job in sorted(jobs.items()):
            if name == args.baseline or not job.get("renders"):
                continue
            for render, record in sorted(job["renders"].items()):
                base_record = base_job["renders"].get(render, {})
                if record.get("status") != "ok" or base_record.get("status") != "ok":
                    result = f"{base_record.get('status', '-')} / {record.get('status')}"
                elif record.get("sha256") == base_record.get("sha256"):
                    result = "identical bytes"
                else:
                    diff = image_diff(os.path.join(base_job["renders_dir"], render + ".png"),
                                      os.path.join(job["renders_dir"], render + ".png"))
                    result = json.dumps(diff) if diff else "bytes differ"
                lines.append(f"| {name} | {render} | {result} |")
        lines.append("")

    for name, job in sorted(jobs.items()):
        tools = job.get("docker-tools")
        if not tools:
            continue
        lines += [f"## Container run ({name})", "",
                  f"- ingest: {tools.get('ingest_status')} in {tools.get('ingest_wall_seconds')} s",
                  f"- cgroup: {tools.get('cgroup')}",
                  f"- hardening: {tools.get('hardening')}",
                  f"- deleted {tools.get('deleted')}, blob folders left {tools.get('blob_leftovers')}",
                  "- tools: " + "; ".join(
                      f"{t} " + ", ".join(f"{k} {v}" for k, v in c.items() if k != "seconds")
                      for t, c in sorted((tools.get("tools") or {}).items())), ""]
    for name, job in sorted(jobs.items()):
        if job.get("postgres"):
            lines.append(f"- Postgres on {name}: {job['postgres']}")
        if job.get("eol"):
            eol = {k: v.get("binary_like_rewritten") if isinstance(v, dict) else v for k, v in job["eol"].items()}
            lines.append(f"- core.autocrlf=true would rewrite on {name}: {eol}")
    lines.append("")

    report = "\n".join(lines)
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as handle:
        handle.write(report)
    with open(os.path.join(args.out, "details.json"), "w", encoding="utf-8") as handle:
        json.dump(details, handle)
    print(report)


if __name__ == "__main__":
    main()
