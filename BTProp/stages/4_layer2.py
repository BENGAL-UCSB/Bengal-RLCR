"""Stage 4: Layer 2 on the candidate answers verification left unsettled.

Every concrete candidate answer a that stage 3's verifier left unsettled, in
any question whatever its status, is rewritten into a self-contained
declarative statement H_a (one call, minimal edit, in the candidate's own
direction), and reccon/layer2/client.py expands H_a: the RL
generator writes paraphrases, each is labelled with its relation to H_a and
scored for truthfulness against BM25 evidence. answer_scores.py turns this
into q_H, the HMM posterior with the verifier's truthfulness b(a) as the prior.
A candidate that only asserts ignorance ("not specified") is left out. R's own
facts are candidates like any other.

Reads : <run>/<ds>/verify<tag>.json
Writes: <run>/<ds>/layer2<tag>.json
        {statement: {"targets": [{"q", "candidates", "statements": [{"statement", "asserts",
         "l2": {"statement", "evidence", "variants": [{"statement", "relation", "truthfulness"}]}}]}]}}

    python stages/4_layer2.py hover --run runs/myrun
"""
import os, re, json, time, argparse, sys, threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import logging
for n in ("httpx", "openai", "httpcore"): logging.getLogger(n).setLevel(logging.WARNING)
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm.auto import tqdm
from reccon import config, io, sampling, think
from reccon.llm import endpoint_client, stream_complete
from reccon.layer2.client import Layer2Client
from reccon.answer_scores import usable
from reccon.stage_meter import meter
from reccon.format_retry import with_format_retries
from reccon.prompts import layer2 as P

# candidates that name an answer vs. ones that merely assert ignorance
_NOT_ESTABLISHED = re.compile(
    r"not (established|specified|stated|known|mentioned|found|reported)"
    r"|unknown|no (specific|official)", re.I)
REWRITE_SCHEMA = {"type": "object", "required": ["statement"], "properties": {"statement": {"type": "string"}}}


def answers(finding):
    out = []
    for c in finding.get("candidates") or []:
        x = c.get("answer") if isinstance(c, dict) else c
        if x and str(x).strip():
            out.append(str(x).strip())
    return list(dict.fromkeys(out))


def unsettled(finding):
    """The concrete candidates the verifier left unsettled: a question can be
    settled on one answer and leave another undecided."""
    v = {str(cv.get("candidate", "")).strip(): cv.get("verdict", "unsettled")
         for cv in finding.get("candidate_verdicts") or []}
    return [c for c in answers(finding) if not _NOT_ESTABLISHED.search(c) and v.get(c, "unsettled") == "unsettled"]


def targets(entry):
    """The questions with an unsettled concrete candidate."""
    return [f for f in entry.get("findings", []) if usable(f) and unsettled(f)]


def parse_rewrite(raw):
    m = re.search(r"\{[\s\S]*\}", raw or "")
    try:
        o = json.loads(m.group()) if m else None
    except json.JSONDecodeError:
        return None, False
    if not isinstance(o, dict) or not o.get("statement"):
        return None, False
    return {"statement": o["statement"]}, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", default="")
    a, cfg = config.setup(ap, "layer2")
    d = os.path.join(a.run, a.ds)
    ep = cfg["endpoints"]["judge"]
    model, client = ep["model"], endpoint_client(ep)
    l2 = Layer2Client(ep, cfg["endpoints"]["generator"], vars(a))

    verify = io.load(io.path(d, "verify", a.tag))
    out_path = io.path(d, "layer2", a.tag)
    done = io.load(out_path, {})
    inflight = threading.BoundedSemaphore(a.max_inflight)   # calibrations in flight across all statements

    def rewrite(R, q, cand):
        """(statement or None, attempts). Think on, on the budget ladder of reccon/think.py."""
        def call(messages, response_format=None):
            extra = {"response_format": response_format} if response_format else {}

            def one(budget, body):
                kw = sampling.kwargs(model, thinking=body is None, extra_body=dict(body or {}), **extra)
                for i in range(a.max_retries + 1):
                    try:
                        return stream_complete(client, model, messages, max_tokens=budget, seed=a.seed, **kw)
                    except Exception as e:
                        if i == a.max_retries:
                            return f"__ERR__ {type(e).__name__}: {e}"
                        time.sleep(2 ** i)
            return think.escalate(one, a.rewrite_max_tokens)
        st, ok, _raw, attempts = with_format_retries(
            call, [{"role": "user", "content": P.REWRITE.format(R=R, q=q, cand=cand)}],
            parse_rewrite, P.REWRITE_CORRECTION, schema=REWRITE_SCHEMA)
        return (st if ok else None), attempts

    def calibrated(t):
        st = t.get("statements") or []
        return bool(st) and all("l2" in x and "error" not in x["l2"] for x in st)

    def calibrate_all(texts, scope):
        """{text: Layer-2 result}; opposite candidates often map to the same
        statement, and each unique text is expanded once."""
        def one(txt):
            with inflight:
                try:
                    return txt, l2.calibrate(txt, scope)
                except Exception as e:
                    return txt, {"error": str(e)[:200]}
        uniq = list(dict.fromkeys(texts))
        if len(uniq) <= 1:
            return dict(one(t) for t in uniq)
        with ThreadPoolExecutor(max_workers=min(a.statement_workers, len(uniq))) as ex:
            return dict(ex.map(one, uniq))

    def one_root(s, entry):
        # on resume, a question already rewritten keeps its statements and is
        # only calibrated again where that failed
        prior = {t["q"]: t for t in (done.get(s) or {}).get("targets", []) if t.get("statements")}

        def one_question(f):
            if f["q"] in prior and calibrated(prior[f["q"]]):
                return prior[f["q"]]
            if f["q"] in prior:
                rec = {"q": f["q"], "candidates": prior[f["q"]]["candidates"],
                       "statements": [{k: x[k] for k in ("statement", "asserts")} for x in prior[f["q"]]["statements"]]}
            else:
                rec = {"q": f["q"], "candidates": answers(f), "statements": [], "rewrite_attempts": []}
                for c in unsettled(f):
                    st, attempts = rewrite(s, f["q"], c)
                    rec["rewrite_attempts"].append(attempts)
                    if st:
                        rec["statements"].append({**st, "asserts": c})
            res = calibrate_all([x["statement"] for x in rec["statements"]], s)
            for x in rec["statements"]:
                x["l2"] = res[x["statement"]]
            return rec

        qs = targets(entry)
        if len(qs) <= 1:
            recs = [one_question(f) for f in qs]
        else:
            with ThreadPoolExecutor(max_workers=min(a.question_workers, len(qs))) as ex:
                recs = list(ex.map(one_question, qs))
        return {"statement": s, "targets": recs}

    def complete(s):
        """Every question of the current verify file with an unsettled candidate
        has a calibrated record here."""
        recs = {t.get("q"): t for t in (done.get(s) or {}).get("targets", [])}
        return s in done and all(f["q"] in recs and calibrated(recs[f["q"]]) for f in targets(verify.get(s) or {}))

    todo = [(s, e) for s, e in verify.items() if targets(e) and not complete(s)]
    print(f"[layer2] {len(todo)} statements with unsettled candidates to expand")
    with meter(d, "4_layer2", lambda: l2.n_retrievals):
        with ThreadPoolExecutor(max_workers=a.max_workers) as ex:
            futs = {ex.submit(one_root, s, e): s for s, e in todo}
            for fu in tqdm(as_completed(futs), total=len(futs), desc="layer2"):
                s = futs[fu]
                try:
                    done[s] = fu.result()
                except Exception as e:
                    print(f"  ERR {s[:60]}: {e}")
                io.atomic_dump(done, out_path)
    io.atomic_dump(done, out_path)
    n_s = sum(len(t["statements"]) for v in done.values() for t in v["targets"])
    print(f"[layer2] wrote {out_path} - {len(done)} statements, {n_s} rewritten answers")


if __name__ == "__main__":
    main()
