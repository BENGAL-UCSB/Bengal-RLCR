"""Stage 1: three independent reasoning chains per statement.

Each chain is a search-augmented judge of R (wiki_search, thinking on) that
ends with a short visible rationale and its truthfulness for R, p_true. The
config's chains.variants gives each chain its endpoint, request seed and
tool-call transport: s1 and s3 are Qwen3.6-35B-A3B, s2 is gpt-oss-20b, whose
tool calls are requested without streaming. The spread of the three p_true
decides which statements go on to stage 3. Forecasts (task prediction) use
the forecasting prompt.

Reads : data/<ds>.json ([{statement, gold}]; chains.sample picks a subset)
Writes: <run>/<ds>/statements.json  (the statements of the run, reused on resume)
        <run>/<ds>/chains.json      (per statement and chain: p_true, reasoning, transcript)

    python stages/1_chains.py hover --run runs/myrun
"""
import os, json, re, time, random, argparse, threading, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import logging
for n in ("httpx", "openai", "httpcore"): logging.getLogger(n).setLevel(logging.WARNING)
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm.auto import tqdm
from reccon import config, io, sampling
from reccon.llm import endpoint_client, stream_chat, _Msg, _ToolCall, _record_usage, adapt_request
from reccon.wiki_search import tool, run_tool_calls
from reccon import context_search
from reccon.stage_meter import meter
from reccon.prompts import chains as P

_JSON = re.compile(r'\{[^{}]*"p_true"\s*:\s*([0-9.]+)[^{}]*\}')
_PT = re.compile(r'p_?true["\s:*`]*([01](?:\.\d+)?|0?\.\d+)', re.I)


def parse_ptrue(raw):
    rc = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL)
    for pat in (_JSON, _PT):
        ms = pat.findall(rc) or pat.findall(raw or "")
        if ms:
            try: return max(0.0, min(1.0, float(ms[-1]))), True
            except ValueError: continue
    return 0.5, False


_PROBS = re.compile(r'\{\s*"probs"\s*:\s*(\{[^{}]*\})\s*\}')


def parse_probs(raw):
    """A qa chain's option probabilities, normalised, or None."""
    rc = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL)
    for txt in (rc, raw or ""):
        for m in reversed(_PROBS.findall(txt)):
            try:
                d = {k.strip().upper(): max(0.0, float(v)) for k, v in json.loads(m).items()}
            except (ValueError, AttributeError):
                continue
            d = {k: d.get(k, 0.0) for k in "ABCD"}
            if sum(d.values()) > 0:
                z = sum(d.values())
                return {k: v / z for k, v in d.items()}
    return None


def has_visible_rationale(raw):
    """Letters remain once the score line, p_true mentions and fences are removed."""
    visible = re.sub(r'\{[^{}]*"p_true"\s*:\s*[0-9.]+[^{}]*\}', "", raw or "")
    visible = _PROBS.sub("", visible)
    visible = re.sub(r"```(?:json)?|```|<think>.*?</think>", "", visible, flags=re.DOTALL)
    visible = re.sub(r'\bp_?true["\s:*`=]*([01](?:\.\d+)?|0?\.\d+)', "", visible, flags=re.I)
    return bool(re.search(r"[A-Za-z]", visible))


def slim(messages, keep=3000):
    """The transcript as stored: a message long enough to carry a whole document
    (context_full) keeps its head and tail, so chains.json stays small; the
    document itself is in the dataset and doc_tokens records its truncation."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str) and len(c) > 50000:
            m = dict(m, content=c[:keep] + f"\n[... {len(c) - 2 * keep} characters of the document omitted ...]\n" + c[-keep:])
        out.append(m)
    return out


def check_windows(a, variants, clients):
    """context_full: stop when a server's window cannot hold the longest document
    at its token budget (chains.full_context_tokens) plus the answer. Stage 1
    would otherwise cut the documents further, prompt by prompt, until they fit."""
    longest = context_search.longest_chars()       # a token is at least one character
    for ep in dict.fromkeys(spec["endpoint"] for spec in variants.values()):
        budget = (getattr(a, "full_context_tokens", None) or {}).get(ep)
        if not (budget and (getattr(a, "full_context_tokenizers", None) or {}).get(ep)):
            continue                                # without a token budget the documents are cut by characters
        v = next(v for v, spec in variants.items() if spec["endpoint"] == ep)
        try:
            cards = [m for m in clients[v].with_options(timeout=30).models.list().data if m.id == variants[v]["model"]]
        except Exception:
            continue                                # the stage reports an unreachable server itself
        win = getattr(cards[0], "max_model_len", None) if cards else None   # vLLM reports it, OpenRouter does not
        need = min(budget, longest) + a.max_tokens + 4096
        if win and win < need:
            fit = [x for x in (65536, 131072, 262144) if x >= need]
            raise SystemExit(f"{ep} serves a {win}-token window, but context_full needs up to {need} tokens here "
                             f"(documents up to {min(budget, longest)} tokens, {a.max_tokens} for the answer, the prompt). "
                             + (f"Start it with MAX_LEN={fit[0]} (serving/serve_vllm.sh)" if fit
                                else f"Lower chains.full_context_tokens.{ep}")
                             + ", or set ALLOW_SHORT_WINDOW=1 to cut the documents shorter.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", help="an evaluation set, data/<ds>.json")
    ap.add_argument("--run", required=True, help="run directory; writes <run>/<ds>/")
    a, cfg = config.setup(ap, "chains")
    task = config.task_of(cfg, a.ds)
    d = os.path.join(a.run, a.ds)
    os.makedirs(d, exist_ok=True)
    variants = {v: dict(spec, **cfg["endpoints"][spec["endpoint"]]) for v, spec in a.variants.items()}
    long_wait = getattr(a, "full_context_timeout", None) if context_search.full() else None   # a whole document takes long to read
    clients = {v: endpoint_client(spec, timeout=long_wait) for v, spec in variants.items()}

    # the statements of the run: a seeded random sample when chains.sample is set
    st_path = io.path(d, "statements")
    if os.path.exists(st_path):
        statements = io.load(st_path)
    else:
        recs = io.load(os.path.join(config.REPO, "data", f"{a.ds}.json"))
        data = [{"statement": r["statement"], "gold": bool(r["gold"])} for r in recs]
        if task == "mcq":                                # sample whole questions, each with all of its options
            qids = list(dict.fromkeys(r["qid"] for r in recs))
            keep = set(qids if a.sample <= 0 or a.sample >= len(qids) else random.Random(a.sample_seed).sample(qids, a.sample))
            statements = [x for x, r in zip(data, recs) if r["qid"] in keep]
        else:
            statements = data if a.sample <= 0 or a.sample >= len(data) else random.Random(a.sample_seed).sample(data, a.sample)
        io.atomic_dump(statements, st_path)
    context_search.attach(d)             # the contexts, for a context-grounded set (search.backend)
    print(f"[{a.ds}] {len(statements)} statements ({sum(r['gold'] for r in statements)} true)")

    def tool_kw(allow_tool):
        """The search tool's request fields; none at all under context_full, where a
        tool list (even with tool_choice none) leads gpt-oss to emit tool calls."""
        if context_search.full():
            return {}
        return {"tools": [tool()], "tool_choice": "auto" if allow_tool else "none", "parallel_tool_calls": False}

    def chat_nonstream(v, messages, allow_tool, **kw):
        """The finished message, parsed by the server (s2: gpt-oss tool calls)."""
        r = clients[v].chat.completions.create(model=variants[v]["model"], messages=messages,
                                               max_tokens=a.max_tokens, stream=False,
                                               **tool_kw(allow_tool), **adapt_request(clients[v], kw))
        _record_usage(r)
        ch = r.choices[0]
        calls = [_ToolCall(tc.id or f"call_{i}", tc.function.name, tc.function.arguments or "")
                 for i, tc in enumerate(ch.message.tool_calls or [])]
        reasoning = getattr(ch.message, "reasoning_content", None) or getattr(ch.message, "reasoning", None) or ""
        return _Msg(ch.message.content or "", calls, ch.finish_reason, reasoning=reasoning)

    def chat(v, messages, allow_tool):
        spec = variants[v]
        kw = dict(seed=spec["seed"], **sampling.kwargs(spec["model"], thinking=True))
        for i in range(a.max_retries + 1):
            try:
                if spec["transport"] == "nonstream":
                    return chat_nonstream(v, messages, allow_tool, **kw)
                return stream_chat(clients[v], spec["model"], messages, max_tokens=a.max_tokens, **tool_kw(allow_tool), **kw)
            except Exception as e:
                if i == a.max_retries or "maximum context length" in str(e):   # a too-long prompt fails again: ask() cuts it
                    raise
                time.sleep(min(40, 2 ** (i + 1) + random.random() * 2))

    full = context_search.full()          # context_full: the documents in the prompt, no tool
    if full and task not in P.FULL:
        raise SystemExit(f"search.backend context_full has no prompt for task {task}")
    K = 0 if full else a.max_tool_calls

    def one_chain(stmt, v):
        prompt = (P.FULL[task].format(stmt=stmt, doc=context_search.document(stmt)) if full
                  else P.CHAIN[task].format(stmt=stmt, K=a.max_tool_calls).replace("<<CORPUS>>", context_search.corpus_name())
                  ) + P.RATIONALE.get(task, P.VISIBLE_RATIONALE)
        messages = [{"role": "user", "content": prompt}]
        reasonings, n_search, finishes = [], 0, []
        cap = [None]
        ep = variants[v]["endpoint"]
        tok_name = (getattr(a, "full_context_tokenizers", None) or {}).get(ep)
        budget = (getattr(a, "full_context_tokens", None) or {}).get(ep)

        def doc(tokens):
            return context_search.document(stmt, max_tokens=tokens, tokenizer=tok_name) if tokens and tok_name \
                else context_search.document(stmt)

        if full and budget and tok_name:
            cap[0] = budget
            messages[0]["content"] = P.FULL[task].format(stmt=stmt, doc=doc(budget)) + P.RATIONALE.get(task, P.VISIBLE_RATIONALE)

        def ask(allow):
            """chat(); under context_full a prompt the server still rejects as too
            long is rebuilt with a smaller token budget (0.8x each time)."""
            while True:
                try:
                    return chat(v, messages, allow_tool=allow)
                except Exception as e:
                    if not (full and len(messages) == 1 and "maximum context length" in str(e)):
                        raise
                    cap[0] = int((cap[0] or 100000) * 0.8)
                    if cap[0] < 8000:
                        raise
                    messages[0]["content"] = (P.FULL[task].format(stmt=stmt, doc=doc(cap[0]))
                                              + P.RATIONALE.get(task, P.VISIBLE_RATIONALE))
        rec = lambda **x: dict(n_search=n_search, reasoning_turns=reasonings, transcript=slim(messages),
                               finish_reasons=finishes, doc_tokens=cap[0], **x)
        # a chain answers with a score and a visible rationale; a reply without
        # either is asked for its final answer, up to twice
        def parse(raw):
            """(p_true, probs, ok): for qa, p_true is the probability of the chosen option."""
            if task == "qa":
                pr = parse_probs(raw)
                return (max(pr.values()) if pr else 0.5), pr, pr is not None
            p, ok = parse_ptrue(raw)
            return p, None, ok
        answered = lambda raw, msg: parse(raw)[2] and (msg.reasoning or has_visible_rationale(raw))
        for _ in range(K + 2):
            try:
                msg = ask(n_search < K)
            except Exception as e:
                return rec(p_true=0.5, ok=False, raw=f"__ERR__ {type(e).__name__}: {e}")
            finishes.append(msg.finish_reason)
            if msg.reasoning: reasonings.append(msg.reasoning)
            if msg.tool_calls and n_search < K:
                n_search += len(run_tool_calls(msg, messages, scope=stmt))
                continue
            raw = msg.content or ""
            for _retry in range(2):
                if answered(raw, msg): break
                messages.append({"role": "assistant", "content": raw or "(pending)"})
                messages.append({"role": "user", "content": P.FINAL_ANSWER_QA if task == "qa" else P.FINAL_ANSWER})
                try:
                    msg = chat(v, messages, allow_tool=False)
                except Exception as e:
                    return rec(p_true=0.5, ok=False, raw=f"__ERR__ {type(e).__name__}: {e}")
                finishes.append(msg.finish_reason)
                if msg.reasoning: reasonings.append(msg.reasoning)
                raw = msg.content or ""
            p, probs, ok = parse(raw)
            ok = bool(ok and (msg.reasoning or has_visible_rationale(raw)))
            messages.append({"role": "assistant", "content": raw})
            if probs is not None:
                return rec(p_true=p, probs=probs, answer=max(probs, key=probs.get), ok=ok, raw=raw)
            return rec(p_true=p, ok=ok, raw=raw)
        return rec(p_true=0.5, ok=False, raw="__NOSTOP__")

    out_path = io.path(d, "chains")
    done = {e["statement"]: e for e in io.load(out_path, [])}

    def passed(ch):
        """A cached chain is kept only if it parsed and no search failed; a failed
        chain is redone, never carried forward as a 0.5."""
        if not isinstance(ch, dict) or ch.get("ok") is not True:
            return False
        if not any(isinstance(x, str) and x.strip() for x in ch.get("reasoning_turns") or []) \
                and not has_visible_rationale(ch.get("raw", "")):
            return False
        return not any(m.get("role") == "tool" and str(m.get("content", "")).startswith("ERROR:")
                       for m in ch.get("transcript") or [])

    lock = threading.Lock()
    searched = [0]
    for attempt in range(a.redo_passes + 1):
        todo = [(r, v) for r in statements for v in variants
                if not passed(done.get(r["statement"], {}).get("chains", {}).get(v))]
        if not todo:
            break
        if full and attempt == 0 and os.environ.get("ALLOW_SHORT_WINDOW", "") in ("", "0"):
            check_windows(a, variants, clients)
        print(f"[{a.ds}] {len(todo)} chains to run" + (f" (redo pass {attempt})" if attempt else ""))
        searched[0] = 0
        last_dump = [time.time()]
        with meter(d, "1_chains", lambda: searched[0]), ThreadPoolExecutor(max_workers=a.max_workers) as ex:
            futs = {ex.submit(one_chain, r["statement"], v): (r, v) for r, v in todo}
            for f in tqdm(as_completed(futs), total=len(futs), desc=f"{a.ds}/chains"):
                r, v = futs[f]
                ch = f.result()
                spec = variants[v]
                ch.update(model=spec["model"], base_url=spec["base_url"], seed=spec["seed"],
                          transport=spec["transport"],
                          reasoning_chars=sum(len(x) for x in ch["reasoning_turns"]))
                with lock:
                    searched[0] += ch["n_search"]
                    done.setdefault(r["statement"], {"statement": r["statement"], "gold": r["gold"],
                                                     "chains": {}})["chains"][v] = ch
                    # under context_full every transcript holds its document, so the file
                    # grows to GBs: rewrite it at most once a minute, and once at the end
                    if time.time() - last_dump[0] > 60:
                        io.atomic_dump(list(done.values()), out_path); last_dump[0] = time.time()
            io.atomic_dump(list(done.values()), out_path)
    bad = sum(1 for e in done.values() if not all(passed(ch) for ch in e["chains"].values()))
    print(f"[{a.ds}] wrote {out_path} - {len(done)} statements, {bad} with a failed chain "
          f"(left out of stages 2-5; rerun to try again)")


if __name__ == "__main__":
    main()
