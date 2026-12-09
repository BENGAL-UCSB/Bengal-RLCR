"""Official sampling parameters, resolved per model family and thinking mode.

Every call in the pipeline uses the sampling parameters the model's publisher
recommends; the chains differ by seed, not by sampling. Sources, each the
model's own published files:

* Qwen3.5 / Qwen3.6 (model card, "Best Practices -> Sampling Parameters"):
    thinking:  temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5,
               repetition_penalty=1.0
    instruct:  temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5,
               repetition_penalty=1.0
* Qwen3 (Qwen3-8B generation_config.json): temperature=0.6, top_p=0.95, top_k=20.
  The Layer-2 generator, a Qwen3-8B fine-tune, keeps the temperature it was
  trained with (layer2.gen_temperature) and does not use this table.
* gpt-oss-20b (generation_config.json: do_sample, no overrides): the library
  defaults temperature=1.0, top_p=1.0.

min_p is not sent: 0.0 is the neutral default and some OpenRouter fp8
endpoints reject the parameter. top_k and repetition_penalty are not OpenAI
fields; they travel in extra_body, which vLLM reads and OpenRouter forwards.
"""

QWEN35_THINKING = {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 1.5,
                   "body": {"top_k": 20, "repetition_penalty": 1.0}}
QWEN35_INSTRUCT = {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5,
                   "body": {"top_k": 20, "repetition_penalty": 1.0}}
QWEN3_THINKING = {"temperature": 0.6, "top_p": 0.95, "body": {"top_k": 20}}
QWEN3_INSTRUCT = {"temperature": 0.7, "top_p": 0.8, "body": {"top_k": 20}}
GPT_OSS = {"temperature": 1.0, "top_p": 1.0, "body": {}}


def family(model):
    name = (model or "").lower()
    if "gpt-oss" in name or "gpt_oss" in name:
        return "gpt_oss"
    if "qwen3.5" in name or "qwen3_5" in name or "qwen3.6" in name or "qwen3_6" in name:
        return "qwen3_5"
    if "qwen3" in name:
        return "qwen3"
    raise ValueError(f"No official sampling recipe recorded for model {model!r}; "
                     f"add its published values to reccon/sampling.py")


def policy(model, thinking=True):
    """The published sampling parameters for this model in this mode."""
    fam = family(model)
    if fam == "gpt_oss":
        return dict(GPT_OSS, body=dict(GPT_OSS["body"]))
    table = {"qwen3_5": (QWEN35_THINKING, QWEN35_INSTRUCT),
             "qwen3": (QWEN3_THINKING, QWEN3_INSTRUCT)}[fam]
    chosen = table[0] if thinking else table[1]
    return dict(chosen, body=dict(chosen["body"]))


def kwargs(model, thinking=True, extra_body=None, **passthrough):
    """Chat-completion keyword arguments carrying the official sampling values.

    `extra_body` from the caller (chat_template_kwargs, response_format) is merged with the sampling keys that must travel there; the
    caller's own entries win, so a stage can still override deliberately.
    """
    p = policy(model, thinking)
    body = dict(p["body"])
    body.update(extra_body or {})
    out = {"temperature": p["temperature"], "top_p": p["top_p"], **passthrough}
    if "presence_penalty" in p:
        out["presence_penalty"] = p["presence_penalty"]
    if body:
        out["extra_body"] = body
    return out


def resolved(model, thinking=True):
    """Flat record of what was actually sent, for the run spec / per-record provenance."""
    p = policy(model, thinking)
    out = {"model": model, "thinking": bool(thinking), "temperature": p["temperature"], "top_p": p["top_p"]}
    if "presence_penalty" in p:
        out["presence_penalty"] = p["presence_penalty"]
    out.update(p["body"])
    out["source"] = {"qwen3_5": "Qwen3.5/3.6 model card, Best Practices → Sampling Parameters",
                     "qwen3": "Qwen3-8B generation_config.json",
                     "gpt_oss": "gpt-oss-20b generation_config.json (do_sample, library defaults)"}[family(model)]
    return out
