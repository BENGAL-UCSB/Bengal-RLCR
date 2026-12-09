"""OpenAI-compatible client helpers for every LLM call in the pipeline (local
vLLM servers or OpenRouter).

Every completion is streamed (stream_complete / stream_chat): a long
reasoning generation that is not streamed can outlive a proxy's response
timeout. Streamed usage blocks are counted in process-global counters that
stage_meter.py reads. configure() takes the llm section of the config.
"""
import os

from openai import OpenAI

_SETTINGS = {"timeout": 600, "openrouter_quantizations": ["fp8", "bf16"],
             "openrouter_ignore": ["DeepInfra"], "openrouter_order": []}


def configure(**settings):
    """Takes the llm section of the config; keys other modules own are ignored."""
    _SETTINGS.update({k: v for k, v in settings.items() if k in _SETTINGS})


def make_client(base_url, api_key=None, timeout=None):
    return OpenAI(base_url=base_url, api_key=api_key or "EMPTY", max_retries=0,
                  timeout=timeout or _SETTINGS["timeout"])


def endpoint_client(ep, timeout=None):
    """A client for one endpoint of the config: {model, base_url, api_key_env}."""
    return make_client(ep["base_url"], os.environ.get(ep.get("api_key_env") or ""), timeout)


# --- token accounting -------------------------------------------------------
# A streaming response only carries a usage block if you ask for one, and the
# final usage chunk arrives with an EMPTY choices list — which is exactly the
# case the read loops below skip. Both helpers therefore request usage and pick
# it out before the `if not chunk.choices: continue` guard.
#
# Counters are process-global and thread-safe: every stage runs a thread pool
# over roots, so per-call bookkeeping would need threading through every call
# site. Callers snapshot with usage_snapshot() around the work they want to
# measure. Serves that do not emit usage leave the counters at zero rather than
# reporting wrong numbers.

import threading as _threading

_USAGE_LOCK = _threading.Lock()
_USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0}


def _record_usage(chunk):
    u = getattr(chunk, "usage", None)
    if u is None:
        return
    with _USAGE_LOCK:
        _USAGE["prompt_tokens"] += getattr(u, "prompt_tokens", 0) or 0
        _USAGE["completion_tokens"] += getattr(u, "completion_tokens", 0) or 0
        _USAGE["total_tokens"] += getattr(u, "total_tokens", 0) or 0
        _USAGE["calls"] += 1


def usage_snapshot():
    """Cumulative token usage since process start (or the last reset)."""
    with _USAGE_LOCK:
        return dict(_USAGE)


# --- provider adaptation ------------------------------------------------------
# OpenRouter speaks the same API as vLLM's server but not vLLM's private knobs:
#   * chat_template_kwargs.enable_thinking=false  -> reasoning: {"enabled": false}
#   * repetition_detection / structured_outputs   -> dropped (vLLM-only)
# Everything else (tools, tool_choice, seed, response_format, stream_options)
# passes through unchanged. Reasoning arrives as `delta.reasoning`, which the
# read loops below already accept.

def is_openrouter(client):
    return "openrouter.ai" in str(getattr(client, "base_url", "") or "")


def adapt_request(client, kw):
    if not is_openrouter(client):
        kw = dict(kw); kw.pop("_model", None)
        return kw
    kw = dict(kw)
    hint = kw.pop("_model", "")
    kw["_model_hint"] = hint
    eb = dict(kw.get("extra_body") or {})
    ctk = eb.pop("chat_template_kwargs", None) or {}
    eb.pop("enable_thinking", None)
    eb.pop("repetition_detection", None)
    eb.pop("structured_outputs", None)
    if ctk.get("enable_thinking") is False:
        eb["reasoning"] = {"enabled": False}
    # Routing: providers that honour every parameter we send, fp8/bf16 weights
    # for the Qwen models and no DeepInfra for Qwen (its 16k output cap is below
    # the 32k chain budget); the config's openrouter_order is tried first.
    # parallel_tool_calls is dropped: no endpoint advertises it.
    kw.pop("parallel_tool_calls", None)
    prov = dict(eb.get("provider") or {})
    if str(kw.pop("_model_hint", "")).startswith("qwen/"):
        prov.setdefault("quantizations", list(_SETTINGS["openrouter_quantizations"]))
        prov.setdefault("ignore", list(_SETTINGS["openrouter_ignore"]))
    if _SETTINGS["openrouter_order"]:
        prov.setdefault("order", list(_SETTINGS["openrouter_order"]))
        prov.setdefault("allow_fallbacks", True)
    if prov:
        eb["provider"] = prov
    if eb:
        kw["extra_body"] = eb
    else:
        kw.pop("extra_body", None)
    return kw



def _with_usage(kw):
    """Ask the server for a usage block, keeping any stream_options of the caller."""
    kw = dict(kw)
    so = dict(kw.get("stream_options") or {})
    so.setdefault("include_usage", True)
    kw["stream_options"] = so
    return kw


def stream_complete(client, model, messages, max_tokens, **kw):
    """Run a streaming chat completion and return the final assistant ``content``.

    Reasoning tokens (``delta.reasoning_content``) are dropped — callers parse the
    answer text from the returned content. Token usage is accumulated globally;
    read it with usage_snapshot().
    """
    parts = []
    stream = client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens, stream=True,
        **_with_usage(adapt_request(client, {**kw, "_model": model})))
    for chunk in stream:
        _record_usage(chunk)
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if getattr(delta, "content", None):
            parts.append(delta.content)
    return "".join(parts)


# --- streaming tool-calling -------------------------------------------------
# Over streaming, tool_calls arrive as deltas (partial
# function.arguments per index) that we reassemble. These tiny shim classes mimic
# the OpenAI message/tool_call shape so callers use `msg.content`,
# `msg.tool_calls`, `tc.id`, `tc.function.name`, `tc.function.arguments` unchanged.

class _Fn:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _ToolCall:
    def __init__(self, id, name, arguments):
        self.id = id
        self.type = "function"
        self.function = _Fn(name, arguments)


class _Msg:
    def __init__(self, content, tool_calls, finish_reason, reasoning=None):
        self.content = content
        self.tool_calls = tool_calls or None
        self.finish_reason = finish_reason
        # Hidden reasoning trace (``delta.reasoning_content``) when the serve runs
        # a reasoning parser (e.g. vLLM --reasoning-parser qwen3). "" if none.
        self.reasoning = reasoning or ""


def stream_chat(client, model, messages, max_tokens, tools=None, tool_choice=None, **kw):
    """Streaming chat completion with optional tools=; returns a reconstructed
    message (``.content`` + ``.tool_calls``) assembled from the streamed deltas.
    Tool-call ids missing from the stream are synthesized so assistant/tool
    message pairing stays valid.
    """
    extra = dict(kw)
    if tools is not None:
        extra["tools"] = tools
        if tool_choice is not None:
            extra["tool_choice"] = tool_choice
    parts, rparts, tcs, finish = [], [], {}, None
    stream = client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens, stream=True,
        **_with_usage(adapt_request(client, {**extra, "_model": model})))
    for chunk in stream:
        _record_usage(chunk)
        if not chunk.choices:
            continue
        ch = chunk.choices[0]
        delta = ch.delta
        if getattr(delta, "content", None):
            parts.append(delta.content)
        # Field name varies by server: vLLM 0.23 emits `reasoning`, older
        # builds / DashScope emit `reasoning_content`. Accept either.
        r = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
        if r:
            rparts.append(r)
        for tcd in (getattr(delta, "tool_calls", None) or []):
            slot = tcs.setdefault(tcd.index, {"id": None, "name": None, "args": []})
            if tcd.id:
                slot["id"] = tcd.id
            if tcd.function and tcd.function.name:
                slot["name"] = tcd.function.name
            if tcd.function and tcd.function.arguments:
                slot["args"].append(tcd.function.arguments)
        if ch.finish_reason:
            finish = ch.finish_reason
    calls = [_ToolCall(v["id"] or f"call_{i}", v["name"], "".join(v["args"]))
             for i, (_, v) in enumerate(sorted(tcs.items()))]
    return _Msg("".join(parts), calls, finish, reasoning="".join(rparts))
