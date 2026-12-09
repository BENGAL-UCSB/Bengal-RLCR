"""The search tool: BM25 retrieval formatted as numbered passages. The chains
(stage 1) and the verifier (stage 3) call it as a tool; Layer 2 (stage 4)
calls retrieve() directly. search.backend picks the corpus:

  wiki          the wiki-2026 index served by serving/bm25/ (tool wiki_search)
  context_all   every context of a context-grounded set (tool doc_search,
                reccon/context_search.py)
  context_own   only the context given for the statement being judged

    wiki_search(query, topk=3, scope=None) -> "[1] Title: text\\n\\n[2] ..."
    tool()                     the active tool's OpenAI function schema
    run_tool_calls(msg, messages, scope=None)  execute one assistant turn's tool calls

scope is the statement R the call is about; context_own searches its context.
configure() takes the search section of the config.
"""
import json
import re
import threading
import time

import requests

from reccon import context_search

_SETTINGS = {"url": "http://127.0.0.1:8000", "timeout": 20, "retry_sleeps": [2, 4, 8, 16, 32, 60],
             "topk_min": 1, "topk_max": 5, "result_chars": 4000}
RETRIEVAL_FAILED = "ERROR: retrieval failed"


def configure(**settings):
    _SETTINGS.update({k: v for k, v in settings.items() if k in _SETTINGS})
    context_search.configure(**settings)

WIKI_TOOL = {"type": "function", "function": {
    "name": "wiki_search",
    "description": "Search Wikipedia. Returns top passages.",
    "parameters": {"type": "object",
                   "properties": {"query": {"type": "string"},
                                  "topk": {"type": "integer", "description": "default 3"}},
                   "required": ["query"]}}}

DOC_TOOL = {"type": "function", "function": {
    "name": "doc_search",
    "description": "Search the given documents. Returns top passages.",
    "parameters": WIKI_TOOL["function"]["parameters"]}}


def tool():
    return DOC_TOOL if context_search.active() else WIKI_TOOL


_session = None
_lock = threading.Lock()


def _sess():
    global _session
    with _lock:
        if _session is None:
            _session = requests.Session()
    return _session


def retrieve(query, topk, scope=None):
    """Raw BM25 hits for one query: from the given contexts when the backend
    is a context one, else from the wiki server, with transport retries."""
    if context_search.active():
        return context_search.search(query, topk, scope)
    sleeps = _SETTINGS["retry_sleeps"]
    for attempt in range(len(sleeps) + 1):
        try:
            r = _sess().post(f"{_SETTINGS['url'].rstrip('/')}/retrieve",
                             json={"queries": [query], "topk": topk, "return_scores": False},
                             timeout=_SETTINGS["timeout"])
            r.raise_for_status()
            result = r.json().get("result", [])
            return result[0] if result else []
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError, ValueError) as e:
            if isinstance(e, requests.HTTPError) and e.response is not None and 400 <= e.response.status_code < 500:
                raise   # a bad request will not get better by waiting
            if attempt == len(sleeps):
                raise
            time.sleep(sleeps[attempt])


def format_passages(passages):
    if not passages:
        return "(no passages)"
    lines = []
    for i, p in enumerate(passages, 1):
        title = (p.get("title") or "").strip().strip('"')
        text = (p.get("text") or p.get("contents") or "").strip()
        lines.append(f"[{i}] {title}: {text}" if title else f"[{i}] {text}")
    return "\n\n".join(lines)


def wiki_search(query, topk=3, scope=None):
    """The tool result for one call, cut to result_chars. A retriever failure
    comes back as a string starting RETRIEVAL_FAILED, which is not evidence."""
    if not query or not query.strip():
        return "ERROR: empty query."
    topk = max(_SETTINGS["topk_min"], min(_SETTINGS["topk_max"], int(topk)))
    try:
        cap = context_search.result_chars() if context_search.active() else _SETTINGS["result_chars"]
        return format_passages(retrieve(query.strip(), topk, scope))[:cap]
    except Exception as e:
        return f"{RETRIEVAL_FAILED}: {e.__class__.__name__}: {e}"


def parse_call(name, arguments):
    """The arguments of a wiki_search call. gpt-oss sometimes writes its channel
    tag after the tool name ("wiki_searchcommentary"); there is only one tool,
    so such a name is the same call. Any other name is an error."""
    want = tool()["function"]["name"]
    if name != want and not re.fullmatch(
            re.escape(want) + r"(?:<\|channel\|>)?(?:commentary|analysis|final)?\s*", name or ""):
        raise ValueError(f"Unknown tool: {name}")
    return json.loads(arguments or "{}")


def run_tool_calls(msg, messages, scope=None):
    """Append the assistant turn with its tool calls, run each search and append
    its result. Returns the results."""
    messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
        {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
        for tc in msg.tool_calls]})
    results = []
    for tc in msg.tool_calls:
        try:
            a = parse_call(tc.function.name, tc.function.arguments)
            res = wiki_search(str(a.get("query", "")), int(a.get("topk", 3) or 3), scope)
        except Exception as e:
            res = f"ERROR: {type(e).__name__}: {e}"
        messages.append({"role": "tool", "tool_call_id": tc.id, "content": res})
        results.append(res)
    return results
