"""Stage 2: the sub-claims each chain's conclusion rests on.

One LLM call per (statement, chain) reads the chain's hidden reasoning and
final answer and lists the atomic factual claims its conclusion depends on.
Each claim is tagged with its provenance (src: search or memory, or judgment
for a forecast's estimate, a base rate or reference class, for which stage 3
asks for the record behind it instead of its probability) and its relation to
R; no stage reads the relation. A reply that does not parse gets the
bounded format retries of reccon/format_retry.py.

Reads : <run>/<ds>/chains.json
Writes: <run>/<ds>/claims.json   {statement: {chain: {"claims": [{id, text, src, estimate, relation}], ...}}}

    python stages/2_claims.py hover --run runs/myrun
"""
import os, re, json, time, random, argparse, threading, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import logging
for n in ("httpx", "openai", "httpcore"): logging.getLogger(n).setLevel(logging.WARNING)
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm.auto import tqdm
from reccon import config, io, sampling, think
from reccon.llm import endpoint_client, stream_complete
from reccon.stage_meter import meter
from reccon.format_retry import with_format_retries
from reccon.prompts import claims as P

_JOBJ = re.compile(r'\{.*\}', re.DOTALL)
SRC = ("memory", "search", "judgment")
RELATIONS = ("synonym", "support", "contradict", "unrelated")


def parse_claims(raw):
    rc = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL)
    rc = re.sub(r'^```(?:json)?\s*|```\s*$', '', rc.strip(), flags=re.MULTILINE)
    for txt in (rc, raw or ""):
        m = _JOBJ.search(txt)
        if not m: continue
        try:
            cl = json.loads(m.group()).get("claims")
            if isinstance(cl, list):
                out = [{"text": str(c.get("text", "")).strip(),
                        "src": c.get("src") if c.get("src") in SRC else "memory",
                        "estimate": c.get("src") == "judgment",
                        **({"relation": c["relation"]} if c.get("relation") in RELATIONS else {})}
                       for c in cl if isinstance(c, dict) and str(c.get("text", "")).strip()]
                return out, True
        except (json.JSONDecodeError, AttributeError):
            continue
    return [], False


def clip(text, n):
    """A reasoning longer than n characters keeps its first and its last n/2: a chain
    weighs the options and concludes at the end, so the tail is never dropped."""
    if len(text) <= n:
        return text
    h = n // 2
    return f"{text[:h]}\n...[{len(text) - 2 * h} characters left out]...\n{text[-h:]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--run", required=True)
    a, cfg = config.setup(ap, "claims")
    task = config.task_of(cfg, a.ds)
    d = os.path.join(a.run, a.ds)
    ep = cfg["endpoints"]["judge"]
    model, client = ep["model"], endpoint_client(ep)

    chains = io.load_chains(d)
    out_path = io.path(d, "claims")
    done = io.load(out_path, {})

    src = list(SRC) if task == "prediction" else ["memory", "search"]
    item = {"type": "object", "required": ["text", "src", "relation"],
            "properties": {"text": {"type": "string"}, "src": {"type": "string", "enum": src},
                           "relation": {"type": "string", "enum": list(RELATIONS)}}}
    schema = {"type": "object", "required": ["claims"], "properties": {"claims": {"type": "array", "items": item}}}

    def call(messages, response_format=None):
        extra = {"response_format": response_format} if response_format else {}

        def one(budget, body):
            kw = sampling.kwargs(model, thinking=body is None, extra_body=dict(body or {}), **extra)
            for i in range(a.max_retries + 1):
                try:
                    return stream_complete(client, model, messages, max_tokens=budget, **kw)
                except Exception as e:
                    if i == a.max_retries: return f"__ERR__ {type(e).__name__}: {e}"
                    time.sleep(min(40, 2 ** (i + 1) + random.random() * 2))
        return think.escalate(one, a.max_tokens)

    ok_rec = lambda r: isinstance(r, dict) and r.get("error") is None and isinstance(r.get("claims"), list)
    def needed(t):
        """A task audited on divergent statements only (verify.spread_only_tasks) needs
        the sub-claims of those alone: for qa the chains chose different options, for
        the others their estimates spread by more than the spread."""
        if task not in cfg["verify"].get("spread_only_tasks", []):
            return True
        cs = list(t["chains"].values())
        if task == "qa":
            return len({c.get("answer") for c in cs}) > 1
        ps = [c["p_true"] for c in cs]
        return max(ps) - min(ps) > cfg["spread"]

    todo = [(t, v) for t in chains.values() if needed(t) for v in t["chains"]
            if not ok_rec(done.get(t["statement"], {}).get(v))]
    print(f"[claims] {len(todo)} chains to extract")

    def one(t, v):
        ch = t["chains"][v]
        reasoning = "\n\n".join(ch.get("reasoning_turns") or []) or "(no private reasoning captured)"
        reasoning = clip(reasoning, a.trunc_chars)
        prompt = P.EXTRACT[task].format(R=t["statement"].strip(), think=reasoning, answer=ch.get("raw", ""))
        claims, ok, raw, attempts = with_format_retries(
            call, [{"role": "user", "content": prompt}], parse_claims, P.FORMAT_CORRECTION, schema=schema)
        return {"claims": [{"id": f"{v[:2]}{i+1}", **c} for i, c in enumerate(claims or [])],
                "raw": raw, "error": None if ok else "parse_fail",
                "format_retries": len(attempts) - 1, "attempts": attempts}

    lock = threading.Lock()
    with meter(d, "2_claims"):
        with ThreadPoolExecutor(max_workers=a.max_workers) as ex:
            futs = {ex.submit(one, t, v): (t, v) for t, v in todo}
            for f in tqdm(as_completed(futs), total=len(futs), desc="claims"):
                t, v = futs[f]
                with lock:
                    done.setdefault(t["statement"], {})[v] = f.result()
                    io.atomic_dump(done, out_path)
    io.atomic_dump(done, out_path)
    ns = sorted(len(e[v]["claims"]) for e in done.values() for v in e)
    print(f"[claims] wrote {out_path} - claims per chain: median {ns[len(ns)//2] if ns else 0}, max {ns[-1] if ns else 0}")


if __name__ == "__main__":
    main()
