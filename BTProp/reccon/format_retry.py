"""Bounded format retries for stages that parse a JSON answer out of a
completion (2 claim extraction, 5 rewrites, 6 judge).

A malformed reply tends to be reproduced verbatim by a plain retry of the same
prompt. So after the first call at most FORMAT_RETRIES further calls are
made, each sending the original prompt with a format-only correction appended
(no content hints) and decoding under the reply's JSON schema; every
attempt's raw text, outcome and elapsed time is kept on the output record.
Transport errors are not retried here: the stage's own call() handles those
and returns an "__ERR__ ..." placeholder, which the stage's resume redoes.
"""
import time

FORMAT_RETRIES = 2          # set from the config's llm.format_retries


def json_schema_format(name, schema):
    """OpenAI-style response_format for a JSON schema. vLLM turns it into
    structured (grammar-constrained) decoding, so the reply is guaranteed to be
    a parseable object of that shape; the content is still the model's."""
    return {"type": "json_schema", "json_schema": {"name": name, "schema": schema}}


def retry_messages(messages, correction):
    """The retry request: the original single user prompt with the format-only
    correction appended, as one fresh user turn. The malformed reply is not
    echoed back: the model tends to copy it, and with vLLM's qwen3 reasoning
    parser a prompt containing it made the server treat the whole reply as
    reasoning, so the JSON-schema grammar was never applied."""
    assert len(messages) == 1 and messages[0].get("role") == "user", "format retries expect a single user prompt"
    return [{"role": "user", "content": messages[0]["content"] + "\n\n" + correction}]


def with_format_retries(call, messages, parse, correction, schema=None):
    """call(messages, response_format) -> raw reply text; parse(raw) -> (value, ok).

    Attempt 0 is the frozen prompt with unconstrained decoding. Each retry sends
    retry_messages(...) and, when a schema is given, constrains decoding to that
    schema (json_schema response_format -> vLLM structured outputs), so the
    reply is a parseable object of the required shape while its content stays
    the model's. Returns (value, ok, raw, attempts); each attempt records ok,
    api_error, raw, elapsed_s and whether the schema was on."""
    attempts = []
    value, ok, raw = None, False, ""
    for attempt in range(FORMAT_RETRIES + 1):
        rf = json_schema_format("reply", schema) if (schema is not None and attempt > 0) else None
        msgs = list(messages) if attempt == 0 else retry_messages(messages, correction)
        t0 = time.time()
        raw = call(msgs, rf)
        api_error = isinstance(raw, str) and raw.startswith("__ERR__")
        value, ok = (None, False) if api_error else parse(raw)
        attempts.append({"attempt": attempt, "ok": bool(ok), "api_error": api_error, "schema_constrained": rf is not None,
                         "raw": raw, "elapsed_s": round(time.time() - t0, 3)})
        if ok or api_error:
            break
    return value, ok, raw, attempts
