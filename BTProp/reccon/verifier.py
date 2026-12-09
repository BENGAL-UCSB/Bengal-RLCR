"""The verifier of stage 3: one wiki_search loop that judges every candidate
answer to one question the chains disagree on.

    verify(client, model, question, candidates, task, s, R=None) -> finding

Each candidate gets a verdict (supported / refuted / unsettled) and a
truthfulness, the probability that it is the right answer. Not finding support
is never a refutation. A question with no candidate is answered instead
(established_answer). The question's status follows from the verdicts:
confirmed or refuted when some candidate was decided, not_found otherwise.

The search that uses up the budget tells the model so, and asks for the final
answer. A final answer the model wrote inside its reasoning, leaving the
reply empty, is read from there. A reply that still lacks a finding or a
score is asked for its final answer again, up to s["format_retries"] times,
decoded under FINDING_SCHEMA. A retriever failure fails the finding
("__ERR__ ..."), so the stage's resume redoes it rather than passing the
error off as evidence.
"""
import json, re, time

from reccon import sampling
from reccon.format_retry import json_schema_format
from reccon.llm import stream_chat
from reccon.prompts import verify as P
from reccon import context_search
from reccon.wiki_search import parse_call, tool, RETRIEVAL_FAILED, run_tool_calls

_JOBJ = re.compile(r'\{.*\}', re.DOTALL)
V_KEY = "finding"

FINDING_SCHEMA = {"type": "object", "required": ["finding", "candidate_verdicts"],
                  "properties": {"finding": {"type": "string"},
                                 "established_answer": {"type": "string"},
                                 "candidate_verdicts": {
                                     "type": "array",
                                     "items": {"type": "object",
                                               "required": ["candidate", "verdict", "truthfulness"],
                                               "properties": {"candidate": {"type": "string"},
                                                              "verdict": {"type": "string",
                                                                          "enum": ["supported", "refuted", "unsettled"]},
                                                              "truthfulness": {"type": "number", "minimum": 0, "maximum": 1}}}}}}


BUDGET_USED = ("\n\n[Search budget used up: {K} of {K} searches. You cannot search again. "
               "Give your final answer now, as the one line of JSON described above.]")


def last_json(text, key):
    """The last JSON object in text that holds key: a model that answers inside
    its reasoning writes the final object last, after any drafts."""
    end = len(text)
    while True:
        end = text.rfind("}", 0, end)
        if end < 0:
            return None
        depth, i = 0, end
        while i >= 0:
            depth += {"}": 1, "{": -1}.get(text[i], 0)
            if depth == 0:
                try:
                    o = json.loads(text[i:end + 1])
                    if isinstance(o, dict) and key in o:
                        return o
                except json.JSONDecodeError:
                    pass
                break
            i -= 1


def jparse(raw, key):
    """The value of `key` in the reply's JSON object, reasoning stripped."""
    m = _JOBJ.search(re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL))
    if m:
        try:
            v = json.loads(m.group()).get(key)
            if v is not None:
                return v
        except json.JSONDecodeError:
            pass
    return None


def _vkey(s):
    """A candidate as the model is likely to echo it: case, surrounding
    punctuation and a trailing parenthetical are noise."""
    s = re.sub(r"\s*\([^()]*\)\s*$", "", str(s).strip())
    return re.sub(r"\s+", " ", s.strip(" .,:;\"'")).casefold()


def clean_verdicts(raw, candidates):
    """One verdict per offered candidate, matched to how the model echoed it:
    exactly, casefolded, on the normalised key, then on a prefix that continues
    with punctuation ("<candidate> - argued by s2"). An invented candidate is
    dropped, and a candidate left without a verdict is recorded as unsettled
    rather than left out."""
    out, seen = [], set()
    if isinstance(raw, list):
        exact = {c: c for c in candidates}
        fold = {c.strip().casefold(): c for c in candidates}
        norm = {_vkey(c): c for c in candidates}
        for item in raw:
            if not isinstance(item, dict):
                continue
            c, v = item.get("candidate"), item.get("verdict")
            if not isinstance(c, str) or v not in ("supported", "refuted", "unsettled"):
                continue
            k = _vkey(c)
            hit = exact.get(c) or fold.get(c.strip().casefold()) or norm.get(k)
            if hit is None:
                for cand in candidates:
                    ck = _vkey(cand)
                    if ck and k.startswith(ck) and not k[len(ck):len(ck)+1].isalnum():
                        hit = cand
                        break
            if hit is None or hit in seen:
                continue
            seen.add(hit)
            rec = {"candidate": hit, "verdict": v}
            try:
                rec["truthfulness"] = min(max(float(item.get("truthfulness")), 0.0), 1.0)
            except (TypeError, ValueError):
                pass
            out.append(rec)
    out += [{"candidate": c, "verdict": "unsettled"} for c in candidates if c not in seen]
    return out


# established_answer is for an answer the evidence settled on. The model
# sometimes fills it with a report that nothing was found; a non-empty field
# makes the status confirmed, so a non-answer is treated as no answer.
_NO_ANSWER = re.compile(
    r"\b(does not|do not|did not|cannot|could not|unable to|no (passages?|evidence|"
    r"information|record|mention|source|data)|not (establish|established|specified|"
    r"stated|found|mentioned|determined|available|clear)|insufficient|inconclusive)\b",
    re.I)
_NULL_ANSWER = {"none", "n/a", "na", "null", "unknown", "unclear", "none found",
                "not applicable", "nothing", "no answer", "-", "--"}


def clean_established(raw):
    """The field only when it actually names an answer."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s or s.strip(" .\"'").casefold() in _NULL_ANSWER:
        return None
    return s if not _NO_ANSWER.search(s) else None


def derive_status(verdicts, established):
    """confirmed when the evidence settled on an answer (a candidate or one no
    chain proposed), refuted when it ruled a candidate out without settling on
    a replacement, not_found when it decided nothing."""
    vs = {v["verdict"] for v in verdicts}
    if "supported" in vs or (isinstance(established, str) and established.strip()):
        return "confirmed"
    if "refuted" in vs:
        return "refuted"
    return "not_found"


def verify(client, model, question, candidates, task, s, R=None):
    """One search loop on one question. s: the stage's settings (max_tool_calls,
    max_tokens, format_retries, max_retries). R: the statement, which the
    forecast verifier needs to place the question in time."""
    open_q = not candidates
    cands = ", ".join(candidates) if candidates else "none. No analysis proposed an answer to this question."
    fmt = dict(task=(P.OPEN_TASK if open_q else P.TASK)[task], q=question, cands=cands, K=s["max_tool_calls"])
    if task == "prediction":
        fmt["R"] = R or "(not supplied)"
    if context_search.full():                       # context_full: the documents in the prompt, no tool
        if task not in P.FULL:
            raise ValueError(f"search.backend context_full has no verifier prompt for task {task}")
        tmpl, t, ot = P.FULL[task]
        fmt.update(task=ot if open_q else t, doc=context_search.document(R))
        s = dict(s, max_tool_calls=0)
        messages = [{"role": "user", "content": tmpl.format(**fmt)}]
    else:
        messages = [{"role": "user", "content": P.VERIFY[task].format(**fmt).replace("<<CORPUS>>", context_search.corpus_name())}]
    n_search, rturns, searches = 0, [], []
    constrained, format_retries = False, 0

    def evidence():
        """The passages this call actually scored against. context_full puts the
        document in the prompt; otherwise it is the tool results, in order."""
        if context_search.full():
            return context_search.document(R) or "(no passages)"
        parts = [hit["result"] for hit in searches if hit.get("result")]
        return "\n\n".join(parts) if parts else "(no passages)"

    fail = lambda why: {"finding": f"__ERR__ {why}", "status": "not_found", "n_search": n_search,
                        "reasoning_turns": rturns, "evidence": evidence(), "searches": searches}
    while format_retries <= s["format_retries"]:
        extra = ({"response_format": json_schema_format("finding", FINDING_SCHEMA), "tool_choice": "none"}
                 if constrained else {"tool_choice": "auto" if n_search < s["max_tool_calls"] else "none"})
        msg, err = None, None
        for attempt in range(s["max_retries"] + 1):
            try:
                msg = stream_chat(client, model, messages, max_tokens=s["max_tokens"], tools=[tool()],
                                  **sampling.kwargs(model, thinking=True, **extra))
                break
            except Exception as e:
                err = e
                time.sleep(min(60, 5 * 2 ** attempt))
        if msg is None:
            return fail(err)
        if msg.reasoning:
            rturns.append(msg.reasoning)
        if msg.tool_calls and n_search < s["max_tool_calls"]:
            results = run_tool_calls(msg, messages, scope=R)
            for tc, res in zip(msg.tool_calls, results):
                try:
                    query = str(parse_call(tc.function.name, tc.function.arguments).get("query", ""))
                except Exception:
                    query = ""
                searches.append({"query": query, "result": res})
            n_search += len(results)
            bad = next((r for r in results if r.startswith(RETRIEVAL_FAILED)), None)
            if bad:
                return fail(bad)
            if n_search >= s["max_tool_calls"]:
                messages[-1]["content"] += BUDGET_USED.format(K=s["max_tool_calls"])
            continue
        raw = msg.content or ""
        if V_KEY not in raw and msg.reasoning:
            o = last_json(msg.reasoning, V_KEY)       # the answer was written inside the reasoning
            if o is not None:
                raw = json.dumps(o, ensure_ascii=False)
        finding = jparse(raw, "finding")
        verdicts = clean_verdicts(jparse(raw, "candidate_verdicts"), candidates)
        established = clean_established(jparse(raw, "established_answer"))
        fs = str(finding or "").strip()
        if finding is not None and (fs.strip(" .") == "" or (fs.startswith("<") and fs.endswith(">"))):
            finding = None                    # a copied placeholder is no finding
        complete = finding is not None and all("truthfulness" in v for v in verdicts)
        if not complete and format_retries < s["format_retries"]:
            messages.append({"role": "assistant", "content": raw or "(pending)"})
            messages.append({"role": "user", "content": P.final_answer_request(candidates)})
            constrained, format_retries = True, format_retries + 1
            continue
        if finding is None:
            break
        return {"finding": str(finding), "candidate_verdicts": verdicts, "established_answer": established,
                "status": derive_status(verdicts, established), "n_search": n_search, "raw": raw,
                "reasoning_turns": rturns, "evidence": evidence(), "searches": searches,
                "format_retries": format_retries, "schema_constrained": constrained}
    return {"finding": "__NOSTOP__", "status": "not_found", "n_search": n_search,
            "reasoning_turns": rturns, "evidence": evidence(), "searches": searches}
