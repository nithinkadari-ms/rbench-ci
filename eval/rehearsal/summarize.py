"""Aggregates of a rehearsal run for the job log and step summary (counts, metrics, pass/fail
per check and per question; never file text, answers or error bodies). Exits 1 when a check of
the client path fails; wrong answers of the small stand-in model never fail the run.

usage: python -I summarize.py cohere OUT_DIR
       python -I summarize.py agent OUT_DIR
       python -I summarize.py local-standin STATS_JSON [LABEL]   (one line of counts, never fails)"""
import json
import os
import re
import sys

# Since branch `providers` run_agent.py sends max_tokens and null instead of an empty text next to
# tool calls, so those findings fail the check; only a tool without a description is advisory.
ADVISORY = ("tool without description",)
LOG_PATTERNS = {
    "Cohere request failed": r"Cohere request failed",
    "Cohere answer did not match the API": r"Cohere answer did not match",
    "gave up after N attempts": r"gave up after \d+ attempts",
    "HTTP 401": r"HTTP 401",
    "Cohere is not configured": r"Cohere is not configured",
    "panics": r"panicked at",
    "test result ok": r"test result: ok",
    "test result FAILED": r"test result: FAILED",
}


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def status(out, name):
    try:
        with open(os.path.join(out, "status-" + name), encoding="utf-8") as f:
            return int(f.read().strip() or "1")
    except (OSError, ValueError):
        return None


def log_counts(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    return {k: len(re.findall(p, text)) for k, p in LOG_PATTERNS.items()}


def crash_class(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()[-8:]
    except OSError:
        return None
    for line in reversed(lines):
        m = re.match(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Timeout|Interrupt)\w*)\b", line.strip())
        if m:
            return m.group(1)
    return None


class Report:
    def __init__(self):
        self.lines = []
        self.failed = []

    def add(self, text=""):
        self.lines.append(text)

    def check(self, name, ok, detail=""):
        self.add("| %s | %s | %s |" % (name, "pass" if ok else "FAIL", detail))
        if not ok:
            self.failed.append(name)

    def done(self):
        if self.failed:
            self.add("")
            self.add("**Failed checks:** " + ", ".join(self.failed))
        print("\n".join(self.lines))
        return 1 if self.failed else 0


def cohere(out):
    r = Report()
    r.add("## Rehearsal: retrieval evaluation through the Cohere clients (stand-in)")
    r.add("")
    stand = (load(os.path.join(out, "cohere-standin.json")) or {})
    main = stand.get("main") or {}
    report = load(os.path.join(out, "cohere", "retrieval-report.json")) or {}
    summary = report.get("summary") or {}
    r.add("| check | result | detail |")
    r.add("|---|---|---|")
    for name in ("retrieval_eval", "corpus"):
        code = status(out, name)
        counts = log_counts(os.path.join(out, name + ".log")) or {}
        r.check("cargo test --test %s" % name, code == 0,
                "exit %s; panics %s; Cohere errors %s" % (code, counts.get("panics"), counts.get("Cohere request failed", 0) + counts.get("Cohere answer did not match the API", 0)))
    r.check("report says providers = cohere", summary.get("providers") == "cohere", str(summary.get("providers")))
    parse = (load(os.path.join(out, "cohere", "parse-report.json")) or {}).get("summary") or {}
    errors = [summary.get("provider_errors"), (parse.get("retrieval") or {}).get("provider_errors")]
    r.check("no provider errors in either report (failed embed/search/rerank, rerank fallback)", errors == [0, 0],
            "retrieval_eval %s, corpus %s (None = report missing or written by an older source)" % tuple(errors))
    embed = main.get("embed") or {}
    rerank = main.get("rerank") or {}
    r.check("real client reached the stand-in (embed and rerank)", embed.get("requests", 0) > 0 and rerank.get("requests", 0) > 0,
            "embed %s requests, rerank %s requests" % (embed.get("requests", 0), rerank.get("requests", 0)))
    rejected = main.get("rejected") or {}
    r.check("no request the Cohere API would reject", not rejected, json.dumps(rejected) if rejected else "none")
    auth = main.get("auth") or {}
    r.check("Authorization: Bearer on every request", auth.get("missing", 0) == 0, json.dumps(auth))
    dims = embed.get("output_dimension") or {}
    r.check("embed-v4 output_dimension sent (1536)", set(dims) <= {"1536"} and bool(dims), json.dumps(dims))
    r.check("batches within limits (<=96 texts, <=1000 documents)", embed.get("max_texts", 0) <= 96 and rerank.get("max_documents", 0) <= 1000,
            "max texts %s, max documents %s" % (embed.get("max_texts"), rerank.get("max_documents")))
    faults = sum((main.get("faults_injected") or {}).values())
    if faults:
        r.check("injected 429/503 recovered by retries", main.get("faulted_then_ok", 0) == faults,
                "injected %s (%s), recovered %s, most attempts for one body %s" % (faults, json.dumps(main.get("faults_injected")), main.get("faulted_then_ok"), main.get("max_attempts_per_body")))
    for phase, key, want in (("probe_revoked", "rehearsal-revoked", "401, no retry"), ("probe_overloaded", "rehearsal-overloaded", "503 retried after Retry-After, then given up")):
        st = stand.get(phase)
        code = status(out, phase)
        if st is None and code is None:
            continue
        st = st or {}
        counts = log_counts(os.path.join(out, phase + ".log")) or {}
        if phase == "probe_revoked":
            gaps = st.get("retry_gaps_s") or []
            backoff_like = [g for g in gaps if 0.9 <= g <= 1.3]
            probe = (load(os.path.join(out, phase, "retrieval-report.json")) or {}).get("summary") or {}
            ok = ((st.get("status") or {}).get("401", 0) > 0 and len(backoff_like) * 2 < max(len(gaps), 1)
                  and (probe.get("provider_errors") or 0) > 0)
            detail = "requests %s, 401s %s, repeated bodies %s, test exit %s, report written with %s provider errors" % (
                st.get("requests"), (st.get("status") or {}).get("401"), st.get("repeated_bodies"), code, probe.get("provider_errors"))
        else:
            gaps = st.get("retry_gaps_s") or []
            rounded = sorted({round(g) for g in gaps})
            requests = st.get("requests") or 0
            probe = (load(os.path.join(out, phase, "retrieval-report.json")) or {}).get("summary") or {}
            honoured = [g for g in gaps if 1.8 <= g <= 3.0]
            ok = (requests > 0 and requests % 3 == 0 and (st.get("status") or {}).get("503", 0) == requests
                  and len(honoured) >= len(gaps) * 2 // 3 and bool(gaps) and (probe.get("provider_errors") or 0) > 0)
            detail = "requests %s (expect a multiple of 3 = max_retries 2 + 1), most attempts per body %s, retry gaps of about 2 s (Retry-After) %s of %s, rounded gaps %s, test exit %s, report written with %s provider errors" % (
                requests, st.get("max_attempts_per_body"), len(honoured), len(gaps), rounded[:8], code, probe.get("provider_errors"))
        r.check("error path: key %s (%s)" % (key, want), ok, detail)
    r.add("")
    r.add("Stand-in counts (main run): embed %s requests / %s texts (input types %s, truncate %s, longest text ~%s tokens); rerank %s requests / %s documents (max_tokens_per_doc %s, documents over the limit ~%s, longest ~%s tokens); warnings %s; billed %s." % (
        embed.get("requests"), embed.get("texts"), json.dumps(embed.get("input_types")), json.dumps(embed.get("truncate")), embed.get("max_text_tokens_est"),
        rerank.get("requests"), rerank.get("documents"), json.dumps(rerank.get("max_tokens_per_doc")), rerank.get("truncated_documents_est"), rerank.get("max_document_tokens_est"),
        json.dumps(main.get("warnings") or {}), json.dumps(main.get("billed"))))
    if summary:
        r.add("")
        r.add("Client usage counters: " + json.dumps(summary.get("cohere_usage")))
        r.add("Questions skipped without corpus: %d" % len(summary.get("skipped_without_corpus") or []))
        variants = summary.get("variants") or {}
        metrics = ["all_evidence_at_budget", "ranked_recall_at_150", "ndcg_at_10", "false_complete_rate", "mean_tokens", "rerank_documents", "rerank_truncated_candidates", "rerank_max_document_tokens", "table_find_at_1"]
        names = [n for n in ("baseline", "m13", "m13-prefix") if n in variants]
        if names:
            r.add("")
            r.add("| metric (open stand-in models, not Cohere quality) | " + " | ".join(names) + " |")
            r.add("|---|" + "---|" * len(names))
            for m in metrics:
                r.add("| %s | %s |" % (m, " | ".join(str((variants[n] or {}).get(m)) for n in names)))
    return r.done()


def error_class(text):
    m = re.search(r"HTTP (?:Error )?(\d+)", text)
    if m:
        return "http-" + m.group(1)
    low = text.lower()
    if "timed out" in low or "timeout" in low or "no answer within" in low:
        return "timeout"
    if "urlopen error" in low or "connection" in low:
        return "connection"
    if "expecting" in low or "json" in low:
        return "bad-json"
    if re.fullmatch(r"'[^']*'", text.strip()):
        return "missing-field " + text.strip()[:40]
    return "other"


def agent(out):
    r = Report()
    r.add("## Rehearsal: agent evaluation through run_agent.py's OpenAI-compatible client (llama.cpp stand-in)")
    r.add("")
    r.add("| check | result | detail |")
    r.add("|---|---|---|")
    scripted = load(os.path.join(out, "agent-scripted", "agent-report.json")) or {}
    ss = scripted.get("summary") or {}
    r.check("scripted tool plans (harness path, no model) at 100%", status(out, "agent-scripted") == 0 and ss.get("accuracy") == 1.0,
            "exit %s, %s/%s" % (status(out, "agent-scripted"), ss.get("passed"), ss.get("questions")))
    proxy = load(os.path.join(out, "agent-proxy.json")) or {}
    llm = load(os.path.join(out, "agent-llm", "agent-report.json"))
    code = status(out, "agent-llm")
    r.check("run_agent.py --mode llm finished with a report", llm is not None,
            "exit %s%s" % (code, "" if llm is not None else ", crashed with " + str(crash_class(os.path.join(out, "agent-llm.log")))))
    r.check("client reached the stand-in", proxy.get("requests", 0) > 0, "%s requests" % proxy.get("requests", 0))
    compat = proxy.get("compat") or {}
    hard = {k: v for k, v in compat.items() if not k.startswith(ADVISORY)}
    soft = {k: v for k, v in compat.items() if k.startswith(ADVISORY)}
    r.check("no request the Claude API's OpenAI-compatible endpoint would reject", not hard, json.dumps(hard) if hard else "none")
    injected = proxy.get("faults_injected") or {}
    rows = (llm or {}).get("questions") or []
    outcomes, errors, limits, injected_errors = {}, {}, {}, {}
    table = []
    for row in rows:
        steps = row.get("steps") or []
        bad_args = sum(1 for s in steps if isinstance(s.get("arguments"), str))
        if row.get("passed"):
            outcome = "pass"
        elif row.get("error"):
            cls = error_class(row["error"])
            if cls in ("http-429", "http-529", "http-503") and injected:
                outcome = "injected fault (" + cls + ")"
                injected_errors[cls] = injected_errors.get(cls, 0) + 1
            elif cls == "timeout" or (cls == "http-400" and proxy.get("context_overflow")) or cls == "http-502":
                outcome = "stand-in limit (" + cls + ")"
                limits[cls] = limits.get(cls, 0) + 1
            else:
                outcome = "CLIENT/PROTOCOL ERROR (" + cls + ")"
                errors[cls] = errors.get(cls, 0) + 1
        elif not (row.get("answer") or "").strip():
            outcome = "no final answer (turn limit or empty reply)"
        else:
            outcome = "wrong answer"
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        table.append("| %s | %s | %s | %d | %d | %s | %s |" % (row.get("id"), row.get("kind"), outcome, len(steps), bad_args, row.get("model_tokens"), row.get("seconds")))
    r.check("no client/protocol errors", not errors, json.dumps(errors) if errors else "none")
    if injected:
        r.check("injected 429/529 recovered by run_agent.py's retries", proxy.get("faulted_then_ok", 0) == sum(injected.values()) and not injected_errors,
                "injected %s, recovered by a retry %s, questions lost to them %s" % (json.dumps(injected), proxy.get("faulted_then_ok", 0), json.dumps(injected_errors)))
    r.add("")
    r.add("Outcomes: " + json.dumps(outcomes) + (" ; stand-in limits " + json.dumps(limits) if limits else ""))
    if soft:
        r.add("Advisory findings (not rejected by the stand-in; see README): " + json.dumps(soft))
    r.add("Stand-in answers: status %s ; finish_reason %s ; tool calls %s %s ; arguments not JSON %s ; unknown tool names %s ; tool-call ids filled by the proxy %s ; answers without usage %s ; context overflows %s ; upstream errors %s" % (
        json.dumps(proxy.get("status")), json.dumps(proxy.get("finish_reason")), proxy.get("tool_calls"), json.dumps(proxy.get("tool_call_names")),
        proxy.get("args_not_json"), proxy.get("unknown_tool_name"), proxy.get("filled_tool_call_id"), proxy.get("no_usage"), proxy.get("context_overflow"), json.dumps(proxy.get("upstream_errors"))))
    r.add("Size: largest request %s bytes / %s messages ; largest prompt %s tokens ; %s prompt + %s completion tokens ; %s s in the stand-in (longest call %s s)" % (
        proxy.get("max_request_bytes"), proxy.get("max_messages"), proxy.get("max_prompt_tokens"), proxy.get("prompt_tokens"), proxy.get("completion_tokens"), proxy.get("seconds_total"), proxy.get("seconds_max")))
    if table:
        r.add("")
        r.add("| id | kind | outcome | tool calls | unparsed arguments | model tokens | seconds |")
        r.add("|---|---|---|---|---|---|---|")
        r.lines.extend(table)
    return r.done()


def local_standin(path, label):
    """The open-model stand-in's counts in an evidence run job: calls, inputs, truncations, seconds."""
    s = load(path)
    if not s:
        print("%s: no stand-in stats" % label)
        return 0
    m, main = s.get("_models") or {}, s.get("main") or {}
    models = m.get("models") or {}
    e, r = m.get("embed") or {}, m.get("rerank") or {}
    print("%s local models (load %s s, %s threads): embed %s calls, %s inputs (%s computed, %s cached, %s truncated at %s tokens), %s s; "
          "rerank %s calls, %s pairs (%s computed, %s cached, %s truncated at %s tokens), %s s, %s s waiting; "
          "HTTP %s; rejected %s; warnings %s"
          % (label, m.get("load_seconds"), m.get("threads"), e.get("calls"), e.get("inputs"), e.get("computed"), e.get("cache_hits"),
             e.get("truncated"), (models.get("embed") or {}).get("max_tokens"), e.get("seconds"),
             r.get("calls"), r.get("inputs"), r.get("computed"), r.get("cache_hits"), r.get("truncated"),
             (models.get("rerank") or {}).get("max_pair_tokens"), r.get("seconds"), r.get("wait_seconds"),
             json.dumps(main.get("status")), json.dumps(main.get("rejected")), json.dumps(main.get("warnings"))))
    return 0


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "local-standin":
        return local_standin(sys.argv[2], "shard " + sys.argv[3] if len(sys.argv) > 3 else "stand-in")
    if len(sys.argv) < 3 or sys.argv[1] not in ("cohere", "agent"):
        print(__doc__)
        return 2
    if sys.argv[1] == "cohere":
        return cohere(sys.argv[2])
    return agent(sys.argv[2])


if __name__ == "__main__":
    sys.exit(main())
