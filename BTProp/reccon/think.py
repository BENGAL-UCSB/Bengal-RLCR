"""Think-on calls with a budget ladder.

Every structured call in the pipeline ends with "output ONLY a JSON object",
and the model's reasoning is dropped before the caller sees it, so thinking
costs tokens and latency but never pollutes a parse. What it does risk is
truncation: if the budget runs out inside the reasoning, the content comes
back empty and retrying at the same budget reproduces it.

So a think-on call escalates instead of retrying: the stage's own budget, then
the config's think_escalate_tokens, then one think-off call at
think_off_tokens, which always terminates.
"""

NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}, "enable_thinking": False}
_BUDGETS = {"escalate": 24576, "off": 4096}


def configure(escalate_tokens, off_tokens):
    _BUDGETS.update(escalate=escalate_tokens, off=off_tokens)


def ladder(max_tokens):
    """[(budget, extra_body or None)]; None means think-on."""
    rungs = [(max_tokens, None)]
    if max_tokens < _BUDGETS["escalate"]:
        rungs.append((_BUDGETS["escalate"], None))
    rungs.append((_BUDGETS["off"], dict(NO_THINK)))
    return tuple(rungs)


def usable(text):
    return bool(text) and "{" in text


def escalate(call, max_tokens, ok=usable):
    """call(budget, extra_body) -> text. Returns the first reply `ok` accepts,
    else the last one, so the caller's own parse and retry path still sees it."""
    out = ""
    for budget, body in ladder(max_tokens):
        out = call(budget, body)
        if ok(out):
            return out
    return out
