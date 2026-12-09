"""Stage 5: a judge gives each chain a truthfulness score on an audited statement.

For each statement stage 3 audited, the judge is called once per chain. Every
call of a statement sees the same context, and only its last line names the
chain to score:

  R (and, for a forecast, a note that the outcome was not yet known)
  every chain, in one fixed shuffled order and labelled A/B/C: its verdict
    (true / false), its initial estimate, and its closing rationale without the
    p_true line, whole (judge.closing_chars 0)
  every verification question: status, each candidate answer with its
    verdict, its truthfulness (the belief-tree posterior when Layer 2 ran on
    an unsettled answer) and who gave it (chains, or R itself), and the finding

The chains' sub-claims are not listed: each one's score is the score of the
answer it gave, which the question list already shows with its chains. With
the scored chain placed first and its answers marked, the calls of one
statement read the same finding along each chain's framing and disagreed;
one shared context removes that.

It returns w_i, the probability that chain i's verdict on R is right.
eval/evaluate.py combines the w_i with the chains' own estimates.

Reads : <run>/<ds>/chains.json, verify<tag>.json (stage 3), layer2<tag>.json
        (stage 4)
Writes: <run>/<ds>/judge<tag>.json
        {statement: {"parse_ok", "chains": {s1: {"t", "R_by_findings", "decisive", "why", ...}}}}

    python stages/5_judge.py hover --run runs/myrun
"""
import os, hashlib, re, sys, json, time, random, argparse, threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import logging
for n in ("httpx", "openai", "httpcore"): logging.getLogger(n).setLevel(logging.WARNING)
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm.auto import tqdm
from reccon import config, io, sampling, think
from reccon.llm import endpoint_client, stream_complete
from reccon.stage_meter import meter
from reccon.format_retry import with_format_retries
from reccon.answer_scores import answer_scores, truth, usable
from reccon.prompts import judge as P

_JOBJ = re.compile(r'\{[\s\S]*\}')
_PTRUE = re.compile(r'\{\s*"p_true"\s*:[^}]*\}|\{\s*"probs"\s*:\s*\{[^{}]*\}\s*\}')
SCHEMA_R = {"type": "object", "required": ["truthfulness"], "properties": {
    "R_by_findings": {"type": "string"}, "truthfulness": {"type": "number"}, "why": {"type": "string"}}}
SCHEMA = {"type": "object", "required": ["truthfulness"], "properties": {
    "R_by_findings": {"type": "string"},
    "decisive": {"type": "array", "items": {"type": "string"}},
    "truthfulness": {"type": "number"}, "why": {"type": "string"}}}


def closing(raw, cap=0):
    """The chain's visible final answer without its p_true (probs) line, whole unless
    cap (characters) is set."""
    txt = _PTRUE.sub("", raw or "").strip()
    if not txt:
        return "(the chain gave no closing rationale)"
    return txt[:cap] + " ..." if cap and len(txt) > cap else txt


def parse(raw):
    rc = re.sub(r"<think>[\s\S]*?</think>", "", raw or "")
    obj = None
    for txt in (rc, raw or ""):
        for m in _JOBJ.finditer(txt):
            try:
                o = json.loads(m.group())
            except json.JSONDecodeError:
                continue
            if isinstance(o, dict) and "truthfulness" in o:
                obj = o
    if obj is None:
        return None, False
    try:
        t = min(max(float(obj["truthfulness"]), 0.0), 1.0)
    except (TypeError, ValueError):
        return None, False
    return dict(obj, truthfulness=t), True


def question_lines(findings, l2rec, lab):
    """Every question with its answers: verdict, truthfulness (the belief
    tree's when it ran) and who gave each answer."""
    qs = []
    for i, f in enumerate(findings):
        sc = answer_scores(f, l2rec)
        lines = [f"- Q{i + 1}: {f.get('q', '')[:300]}", f"  status: {f.get('status', '')}"]
        for cv in f.get("candidate_verdicts") or []:
            ans = str(cv.get("candidate", "")).strip()
            p, src = sc.get(ans, (truth(cv), "verifier estimate"))
            num = "none" if p is None else f"{p:.2f}"
            how = f" ({src})" if cv.get("verdict") not in ("supported", "refuted") else ""
            who = [lab[u] for u in (cv.get("chains") or []) if u in lab]
            by = (f"chain{'s' if len(who) > 1 else ''} {', '.join(who)}" if who else "no chain")
            if cv.get("from_R"):
                by = "R itself" + ("" if not who else f" and {by}")
            lines.append(f'  answer "{ans[:120]}": {cv.get("verdict", "unsettled")}, truthfulness {num}{how}'
                         f' | given by {by}')
        if f.get("established_answer"):
            lines.append(f'  established answer: "{str(f["established_answer"])[:120]}"')
        lines.append(f"  finding: {f.get('finding', '')}")
        qs.append("\n".join(lines))
    return qs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", default="")
    a, cfg = config.setup(ap, "judge")
    task = config.task_of(cfg, a.ds)
    d = os.path.join(a.run, a.ds)
    ep = cfg["endpoints"]["judge"]
    model, client = ep["model"], endpoint_client(ep)
    chains = io.load_chains(d)
    vf = io.load(io.path(d, "verify", a.tag))
    l2 = io.load(io.path(d, "layer2", a.tag))
    out_path = io.path(d, "judge", a.tag)
    done = io.load(out_path, {})

    spread = cfg["spread"]
    r_tasks = cfg["verify"]["r_candidates"]

    def r_judged(s):
        """Contradiction-only statements, the ones the judge also scores R on
        when the evaluation uses that score (eval.r_source r_judge): below the
        spread, of a task with R's own facts, not counterfactual."""
        ps = [c["p_true"] for c in chains[s]["chains"].values()]
        return (cfg["eval"]["r_source"] == "r_judge" and task in r_tasks and max(ps) - min(ps) <= spread
                )

    def findings_of(s):
        return [f for f in (vf.get(s) or {}).get("findings", []) if usable(f)]


    def build(s, v):
        """The same context for every chain of a statement; only the line that
        names the chain to score, near the end, differs."""
        order = list(chains[s]["chains"])
        random.Random(s).shuffle(order)             # one fixed order per statement
        lab = dict(zip(order, "ABCDEFGH"))
        blocks = []
        for u in order:
            cu = chains[s]["chains"][u]
            head = (f"CHAIN {lab[u]} - its answer: ({cu.get('answer')}) "
                    f"(its probabilities: {', '.join(f'{k} {p:.2f}' for k, p in (cu.get('probs') or {}).items())})\n"
                    if task == "qa" else
                    f"CHAIN {lab[u]} - its verdict: R is {'true' if cu['p_true'] >= 0.5 else 'false'} "
                    f"(its truthfulness estimate for R: {cu['p_true']:.2f})\n")
            blocks.append(head +
                          f"  closing rationale: {closing(cu.get('raw', ''), a.closing_chars)}")
        qs = question_lines(findings_of(s), l2.get(s), lab)
        if v is None:                               # R itself (judge_r)
            return P.R_TMPL.format(R=s.strip(), task_note=P.TASK_NOTE[task], chains="\n\n".join(blocks),
                                   questions="\n\n".join(qs) or "(none)"), len(qs)
        steps = P.STEPS[task].replace("{focus}", lab[v])
        prompt = P.TMPL.replace("{steps}", steps.replace("{", "{{").replace("}", "}}")).format(
            focus=lab[v], R=s.strip(), task_note=P.TASK_NOTE[task], chains="\n\n".join(blocks),
            questions="\n\n".join(qs) or "(none)")
        return prompt, len(qs)

    def context(s):
        """Fingerprint of what the judge reads for s: a statement whose
        verification or Layer-2 results changed since it was judged is judged again."""
        return hashlib.sha1(build(s, next(iter(chains[s]["chains"])))[0].encode()).hexdigest()[:12]

    def kept(s):
        """The stored judgments of s that still apply: same context, all parsed."""
        r = done.get(s) or {}
        return r if r.get("parse_ok") and r.get("context") == context(s) else None

    todo = [s for s in chains if any(usable(f) for f in (vf.get(s) or {}).get("findings", []))
            and not ((r := kept(s)) and (not r_judged(s) or (r.get("R") or {}).get("parse_ok")))]
    print(f"[judge] {len(todo)} statements to judge")

    def call(messages, response_format=None):
        extra = {"response_format": response_format} if response_format else {}
        def one(budget, body):
            kw = sampling.kwargs(model, thinking=body is None, extra_body=dict(body or {}), **extra)
            for i in range(a.max_retries + 1):
                try:
                    return stream_complete(client, model, messages, max_tokens=budget, **kw)
                except Exception as e:
                    if i == a.max_retries: return f"__ERR__ {type(e).__name__}: {e}"
                    time.sleep(min(40, 2 ** (i + 1)))
        return think.escalate(one, a.max_tokens, ok=lambda x: bool(x) and "truthfulness" in x)

    def judge(s, v):
        prompt, nq = build(s, v)
        got, ok, raw, attempts = with_format_retries(call, [{"role": "user", "content": prompt}],
                                                     parse, P.CORRECTION, schema=SCHEMA)
        rec = {"parse_ok": ok, "n_questions": nq, "prompt_chars": len(prompt),
               "format_retries": max(len(attempts) - 1, 0)}
        if ok:
            rec.update(t=got["truthfulness"], R_by_findings=str(got.get("R_by_findings", "")),
                       why=str(got.get("why", ""))[:300], decisive=[str(k) for k in (got.get("decisive") or [])])
        return rec

    def judge_r(s):
        """R's own truthfulness from the same record, for a contradiction-only statement."""
        prompt = build(s, None)[0]
        got, ok, raw, attempts = with_format_retries(call, [{"role": "user", "content": prompt}],
                                                     parse, P.CORRECTION_R, schema=SCHEMA_R)
        rec = {"parse_ok": ok, "format_retries": max(len(attempts) - 1, 0)}
        if ok:
            rec.update(t=got["truthfulness"], R_by_findings=str(got.get("R_by_findings", "")),
                       why=str(got.get("why", ""))[:300])
        return rec

    def one_root(s):
        vs = list(chains[s]["chains"])
        kept_rec = kept(s) or {}
        with ThreadPoolExecutor(max_workers=len(vs) + 1) as ex2:
            fr = (ex2.submit(lambda: kept_rec["R"] if (kept_rec.get("R") or {}).get("parse_ok") else judge_r(s))
                  if r_judged(s) else None)
            res = dict(zip(vs, ex2.map(lambda v: judge(s, v), vs)))
            out = {"parse_ok": all(c["parse_ok"] for c in res.values()), "context": context(s), "chains": res}
            if fr:
                out["R"] = fr.result()
        return out

    lock = threading.Lock()
    with meter(d, "5_judge"):
        with ThreadPoolExecutor(max_workers=a.max_workers) as ex:
            futs = {ex.submit(one_root, s): s for s in todo}
            for fu in tqdm(as_completed(futs), total=len(futs), desc="judge"):
                s = futs[fu]
                try:
                    r = fu.result()
                except Exception as exc:
                    print(f"  ERR {s[:60]}: {exc}"); continue
                with lock:
                    done[s] = r
                    io.atomic_dump(done, out_path)
    io.atomic_dump(done, out_path)
    bad = sum(1 for r in done.values() if not r.get("parse_ok"))
    print(f"[judge] wrote {out_path} - {len(done)} statements, {bad} incomplete (rerun to redo)")


if __name__ == "__main__":
    main()
