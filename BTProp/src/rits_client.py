"""Streaming OpenAI client used by the phase-1 scorers.

The original module only survives as a 3.13 bytecode file. This is the
subset those scorers call: a client and a streaming completion that returns
the assistant content.
"""
import os

from openai import OpenAI


def make_client(base_url=None, timeout=600):
    key = os.environ.get("RITS_API_KEY") or os.environ.get("DASHSCOPE_API_KEY")
    if not key:
        raise AssertionError("set RITS_API_KEY (or DASHSCOPE_API_KEY)")
    if not base_url:
        base_url = os.environ.get("RITS_BASE_URL") or os.environ.get("DASHSCOPE_BASE_URL")
    headers = {}
    if os.environ.get("RITS_API_KEY"):
        headers["RITS_API_KEY"] = os.environ["RITS_API_KEY"]
    return OpenAI(
        base_url=base_url,
        api_key=key,
        max_retries=0,
        timeout=timeout,
        default_headers=headers or None,
    )


def stream_complete(client, model, messages, max_tokens=1024, **kw):
    """Return the assembled assistant content. Reasoning deltas are dropped."""
    parts = []
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        stream=True,
        **kw,
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        content = getattr(delta, "content", None)
        if content:
            parts.append(content)
    return "".join(parts)
