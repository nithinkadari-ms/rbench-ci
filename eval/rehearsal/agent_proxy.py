"""Rehearsal-only checking proxy (never shipped) between eval/agent/run_agent.py and an
OpenAI-compatible stand-in (llama.cpp llama-server). It forwards every request unchanged and
counts, without recording any text:

- requests the Claude API's OpenAI-compatible endpoint (https://api.anthropic.com/v1/) would
  reject or treat differently ("compat" findings: forced tool_choice, temperature below 1, top_p,
  n other than 1, response_format other than json_schema strict, audio/file parts, invalid tool
  names or non-object parameters, tool results without a matching call, calls left unanswered,
  empty text content, no max_tokens / max_completion_tokens);
- what the stand-in answered (status codes, finish_reason, tool calls, tool-call arguments that
  are not JSON, unknown tool names, missing tool-call ids, missing usage, context overflow);
- latency.

A missing tool-call id from the stand-in is filled in (and counted) so the client path goes on.
PROXY_FAULTS="429:0.1,529:0.05" answers that share of request bodies with the status the first
time the body is seen (deterministic by body hash; 429 carries Retry-After: 1), so a client that
retries gets a normal answer the second time.

usage: python -I agent_proxy.py --port 8979 --upstream http://127.0.0.1:8978 --stats out.json"""
import argparse
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOOL_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
LOCK = threading.Lock()
SEEN = {}
STATS = {
    "requests": 0, "status": {}, "compat": {}, "notes": {}, "faults_injected": {},
    "faulted_then_ok": 0, "repeated_bodies": 0,
    "finish_reason": {}, "tool_calls": 0, "tool_call_names": {}, "args_not_json": 0,
    "unknown_tool_name": 0, "filled_tool_call_id": 0, "no_usage": 0, "context_overflow": 0,
    "upstream_errors": {}, "max_request_bytes": 0, "max_messages": 0,
    "prompt_tokens": 0, "completion_tokens": 0, "max_prompt_tokens": 0,
    "seconds_total": 0.0, "seconds_max": 0.0,
}


def bump(d, key, n=1):
    key = str(key)
    d[key] = d.get(key, 0) + n


def save(path):
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(STATS, f, indent=1)
    os.replace(tmp, path)


def text_empty(content):
    if isinstance(content, str):
        return not content.strip()
    if isinstance(content, list):
        return all(isinstance(p, dict) and p.get("type") == "text" and not (p.get("text") or "").strip() for p in content)
    return False


def check_request(req, headers):
    found = []
    auth = headers.get("Authorization") or ""
    if not auth.startswith("Bearer ") or not auth[7:].strip():
        found.append("authorization missing (Bearer key required)")
    if not isinstance(req.get("model"), str) or not req.get("model"):
        found.append("model missing")
    if "max_tokens" not in req and "max_completion_tokens" not in req:
        found.append("no max_tokens/max_completion_tokens (relies on the endpoint's default)")
    temperature = req.get("temperature")
    if temperature is not None and temperature < 1:
        found.append("temperature below 1 (400 on Claude 4.7 and later)")
    if req.get("top_p") is not None:
        found.append("top_p set (400 on Claude 4.7 and later unless 0.99)")
    if req.get("n", 1) != 1:
        found.append("n other than 1 (400)")
    choice = req.get("tool_choice")
    if choice == "required" or isinstance(choice, dict):
        found.append("forced tool_choice (400 on Claude Opus 5.5)")
    fmt = req.get("response_format")
    if fmt is not None and not (fmt.get("type") == "json_schema" and (fmt.get("json_schema") or {}).get("strict") is True):
        found.append("response_format other than json_schema strict (400)")
    names = set()
    for tool in req.get("tools") or []:
        fn = tool.get("function") or {}
        name = fn.get("name") or ""
        names.add(name)
        if tool.get("type") != "function":
            found.append("tool type other than function")
        if not TOOL_NAME.match(name):
            found.append("tool name outside ^[a-zA-Z0-9_-]{1,64}$")
        if (fn.get("parameters") or {}).get("type") != "object":
            found.append("tool parameters not a JSON-schema object")
        if not fn.get("description"):
            found.append("tool without description")
    messages = req.get("messages") or []
    roles = [m.get("role") for m in messages]
    first = next((r for r in roles if r not in ("system", "developer")), None)
    if first != "user":
        found.append("first non-system message is not a user message")
    pending = set()
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("input_audio", "file"):
                    found.append("input_audio/file content part (400)")
        if role == "tool":
            if m.get("tool_call_id") not in pending:
                found.append("tool result without a matching pending tool call")
            pending.discard(m.get("tool_call_id"))
            continue
        if pending:
            found.append("tool calls left unanswered before the next message")
            pending = set()
        if role == "assistant":
            calls = m.get("tool_calls") or []
            for call in calls:
                if not call.get("id"):
                    found.append("assistant tool call without id")
                pending.add(call.get("id"))
                try:
                    json.loads((call.get("function") or {}).get("arguments") or "{}")
                except ValueError:
                    found.append("replayed tool-call arguments are not JSON")
            if calls and isinstance(content, str) and content == "":
                found.append("assistant message with tool calls and empty-string content (sent back as an empty text block?)")
            if not calls and (content is None or text_empty(content)):
                found.append("assistant message with no text and no tool calls")
        elif role in ("user", "system", "developer") and text_empty(content):
            found.append("empty %s text content" % role)
    if pending and messages and messages[-1].get("role") != "tool":
        found.append("tool calls left unanswered at the end of the request")
    return found, names


def parse_faults(spec):
    out = []
    for part in (spec or "").split(","):
        part = part.strip()
        if part:
            code, share = part.split(":")
            out.append((int(code), float(share)))
    return out


def make_handler(upstream, faults, stats_path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, extra=None):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            with LOCK:
                body = json.dumps({"ok": True, "stats": STATS}).encode("utf-8")
            self.send(200, body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n)
            digest = hashlib.sha256(raw).hexdigest()
            with LOCK:
                STATS["requests"] += 1
                STATS["max_request_bytes"] = max(STATS["max_request_bytes"], len(raw))
                count = SEEN.get(digest, 0) + 1
                SEEN[digest] = count
                if count > 1:
                    STATS["repeated_bodies"] += 1
            try:
                req = json.loads(raw.decode("utf-8"))
            except ValueError:
                req = None
            names = set()
            with LOCK:
                if not isinstance(req, dict):
                    bump(STATS["compat"], "body is not a JSON object")
                else:
                    try:
                        found, names = check_request(req, self.headers)
                    except Exception as e:  # malformed shapes are findings, never a proxy crash
                        found = ["request shape not checkable (%s)" % type(e).__name__]
                    for f in set(found):
                        bump(STATS["compat"], f)
                    STATS["max_messages"] = max(STATS["max_messages"], len(req.get("messages") or []))
                if len(raw) > 32 * 1024 * 1024:
                    bump(STATS["compat"], "request over 32 MB (413)")
            if count == 1 and faults:
                slot = int(digest[:8], 16) % 10000 / 10000.0
                edge = 0.0
                for code, share in faults:
                    if edge <= slot < edge + share:
                        with LOCK:
                            bump(STATS["faults_injected"], code)
                            bump(STATS["status"], code)
                            SEEN[digest] = -1000
                            save(stats_path)
                        kind = "rate_limit_error" if code == 429 else "overloaded_error"
                        body = json.dumps({"error": {"type": kind, "message": "rehearsal fault %d" % code}}).encode("utf-8")
                        return self.send(code, body, {"Retry-After": "1"} if code == 429 else None)
                    edge += share
            target = upstream.rstrip("/") + self.path
            headers = {"Content-Type": "application/json"}
            started = time.time()
            try:
                request = urllib.request.Request(target, data=raw, headers=headers)
                with urllib.request.urlopen(request, timeout=3600) as r:
                    status, body = r.status, r.read()
            except urllib.error.HTTPError as e:
                status, body = e.code, e.read()
            except Exception as e:  # upstream down or timed out: reported as 502 to the client
                with LOCK:
                    bump(STATS["upstream_errors"], type(e).__name__)
                    bump(STATS["status"], 502)
                    save(stats_path)
                return self.send(502, json.dumps({"error": {"type": "api_error", "message": "stand-in unavailable"}}).encode("utf-8"))
            seconds = time.time() - started
            with LOCK:
                bump(STATS["status"], status)
                STATS["seconds_total"] = round(STATS["seconds_total"] + seconds, 2)
                STATS["seconds_max"] = round(max(STATS["seconds_max"], seconds), 2)
                if SEEN.get(digest, 0) < 0 and status == 200:
                    STATS["faulted_then_ok"] += 1
                    SEEN[digest] = 1
                if status != 200:
                    text = body.decode("utf-8", "replace").lower()
                    if "context" in text and ("exceed" in text or "size" in text):
                        STATS["context_overflow"] += 1
                    save(stats_path)
                    return self.send(status, body)
            try:
                answer = json.loads(body.decode("utf-8"))
                choice = answer["choices"][0]
                message = choice.get("message") or {}
            except (ValueError, KeyError, IndexError, TypeError):
                with LOCK:
                    bump(STATS["notes"], "stand-in answer without choices[0].message")
                    save(stats_path)
                return self.send(status, body)
            changed = False
            with LOCK:
                bump(STATS["finish_reason"], choice.get("finish_reason"))
                usage = answer.get("usage")
                if not usage:
                    STATS["no_usage"] += 1
                else:
                    p = int(usage.get("prompt_tokens") or 0)
                    STATS["prompt_tokens"] += p
                    STATS["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                    STATS["max_prompt_tokens"] = max(STATS["max_prompt_tokens"], p)
                for call in message.get("tool_calls") or []:
                    STATS["tool_calls"] += 1
                    fn = call.get("function") or {}
                    name = fn.get("name") or ""
                    bump(STATS["tool_call_names"], name if name in names else "(unknown)")
                    if names and name not in names:
                        STATS["unknown_tool_name"] += 1
                    try:
                        json.loads(fn.get("arguments") or "{}")
                    except ValueError:
                        STATS["args_not_json"] += 1
                    if not call.get("id"):
                        call["id"] = "call_" + uuid.uuid4().hex[:24]
                        STATS["filled_tool_call_id"] += 1
                        changed = True
                if message.get("tool_calls") and choice.get("finish_reason") != "tool_calls":
                    bump(STATS["notes"], "tool calls with finish_reason %s" % choice.get("finish_reason"))
                save(stats_path)
            if changed:
                body = json.dumps(answer).encode("utf-8")
            return self.send(status, body)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8979)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--stats", default="")
    args = parser.parse_args()
    faults = parse_faults(os.environ.get("PROXY_FAULTS", ""))
    with LOCK:
        save(args.stats)
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.upstream, faults, args.stats)).serve_forever()


if __name__ == "__main__":
    main()
