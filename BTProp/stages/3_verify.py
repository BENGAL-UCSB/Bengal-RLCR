"""Stage 3: find what the chains disagree on and verify it.

Runs on the divergent statements, whose chains' estimates spread by more than
the config's spread; with verify.gate spread+contradiction also on those below
it whose chains contradict each other (their contradiction groups only). Per
statement:
  1. GROUP      one call groups the chains' sub-claims (stage 2) that state a
                fact differently (contradiction) or that only some chains
                state (asymmetry); a sub-claim joins at most one group.
  2. CRUX       one call (CRUX_R) splits R into the atomic facts it asserts
                (up to max_r_facts, a condition R places kept in each fact),
                with the chains' sub-claims as context. Each fact is a crux
                question whose only candidate is R's own wording (from_R):
                chains that agree can share a mistake. R's facts are not merged
                with the chains' subjects. Every set, counterfactuals and
                forecasts included.
  3. DEDUP      one call merges the groups whose subjects are the same fact.
  4. QUESTIONS  one call per group writes a question and its candidate
                answers, the chains' competing positions, each with the
                sub-claims (and so the chains) that give it. R's own answer
                is also a candidate (from_R).
  5. VERIFY     one search loop per question (reccon/verifier.py) gives every
                candidate a verdict and a truthfulness. A question left
                without a parsed answer is asked again, up to re_asks times.

Reads : <run>/<ds>/{chains,claims}.json
Writes: <run>/<ds>/verify<tag>.json
        {statement: {"groups", "questions", "findings": [{"q", "status", "finding",
         "candidate_verdicts": [{"candidate", "verdict", "truthfulness", "claim_ids",
         "chains", "from_R"}], "evidence", "searches": [{"query", "result"}], ...}]}}

    python stages/3_verify.py hover --run runs/myrun
"""
import os, re, json, time, random, argparse, threading, sys, hashlib, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import logging
for n in ("httpx", "openai", "httpcore"): logging.getLogger(n).setLevel(logging.WARNING)
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm.auto import tqdm
from reccon import config, io, sampling, think
from reccon.llm import endpoint_client, stream_complete
from reccon.stage_meter import meter
from reccon.verifier import verify, jparse
from reccon.prompts import verify as P
from reccon import rlcr_qa_scorer

_JOBJ = re.compile(r'\{.*\}', re.DOTALL)


def dedup_sets(raw, n):
    """Validated duplicate sets: in range, two or more members, disjoint."""
    out, used = [], set()
    for g in raw or []:
        if not isinstance(g, list): continue
        idx = sorted({int(i) for i in g if isinstance(i, int) or (isinstance(i, str) and i.isdigit())})
        idx = [i for i in idx if 0 <= i < n]
        if len(idx) < 2 or used & set(idx): continue
        out.append(idx); used |= set(idx)
    return out


def attach_chains(verdicts, cand_recs):
    """Carry each candidate's claim ids, chains and from_R onto its verdict: the
    judge charges a refuted answer to the chains that gave it."""
    by = {c["answer"]: c for c in cand_recs}
    return [dict(v, chains=list(by.get(v["candidate"], {}).get("chains") or []),
                 claim_ids=list(by.get(v["candidate"], {}).get("claim_ids") or []),
                 from_R=bool(by.get(v["candidate"], {}).get("from_R"))) for v in verdicts]


def logic_id(settings):
    """Fingerprint of the prompts and settings. A cached statement written under
    other prompts is redone rather than mixed into this output."""
    parts = [P.CRUX, P.CRUX_R, P.GROUP, P.DEDUP, P.QUESTION, P.FACTCHECK_VERIFY, P.FACTCHECK_TASK, P.FACTCHECK_OPEN_TASK,
             P.PREDICTION_VERIFY, P.PREDICTION_TASK, P.PREDICTION_OPEN_TASK, settings]
    return hashlib.sha1("\x00".join(parts).encode()).hexdigest()[:8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", default="", help="suffix of this stage's output")
    a, cfg = config.setup(ap, "verify")
    task = config.task_of(cfg, a.ds)
    r_candidates = task in a.r_candidates
    d = os.path.join(a.run, a.ds)
    ep = cfg["endpoints"]["judge"]
    model = ep["model"]
    client = endpoint_client(ep, timeout=a.timeout)   # queue waits behind long generations
    spread = cfg["spread"]

    chains = io.load_chains(d)
    claims = io.load(io.path(d, "claims"))
    out_path = io.path(d, "verify", a.tag)
    done = io.load(out_path, {})
    settings = dict(max_tool_calls=a.max_tool_calls, max_tokens=a.max_tokens,
                    format_retries=a.format_retries, max_retries=a.max_retries)

    def complete(prompt):
        """A structuring call (grouping, crux, dedup, question writing), think on."""
        def one(budget, body):
            kw = sampling.kwargs(model, thinking=body is None, extra_body=dict(body or {}))
            for i in range(a.max_retries + 1):
                try:
                    return stream_complete(client, model, [{"role": "user", "content": prompt}],
                                           max_tokens=budget, **kw)
                except Exception as e:
                    if i == a.max_retries: return f"__ERR__ {type(e).__name__}: {e}"
                    time.sleep(min(40, 2 ** (i + 1) + random.random() * 2))
        return think.escalate(one, a.max_tokens)

    def search_verify(q, R):
        cand_recs = [c for c in (q.get("candidates") or []) if str(c.get("answer", "")).strip()]
        # the verifier sees the answers only: who gave them would invite it to
        # anchor on a chain, and the judge gets the chains from the claim ids.
        # An mcq question goes with its multiple-choice question and options.
        p = mcq_parts(R)
        asked = P.MCQ_CONTEXT.format(q=p["q"], opts=p["opts"]) + q["question"] if p else q["question"]
        f = verify(client, model, asked, [c["answer"] for c in cand_recs], task, settings, R=R)
        f = {"q": q["question"], "candidates": cand_recs, "group": q.get("group"),
             **({"r_fact": True} if q.get("r_fact") else {}), **f}
        if "candidate_verdicts" in f:
            f["candidate_verdicts"] = attach_chains(f["candidate_verdicts"], cand_recs)
        # Optional RLCR-QA truthfulness rescoring (off unless RLCR_QA_SCORER=1).
        # Verdicts / status stay from the 35B verifier; parse fail keeps 35B score.
        if rlcr_qa_scorer.enabled():
            f = rlcr_qa_scorer.rescore_finding(f)
        return f

    variants = lambda s: list(chains[s]["chains"])

    def divergent(s):
        """The chains' estimates spread by more than the spread; for qa, the
        chains chose different options."""
        cs = list(chains[s]["chains"].values())
        if task == "qa":
            return len({c.get("answer") for c in cs}) > 1
        ps = [c["p_true"] for c in cs]
        return len(ps) >= 2 and max(ps) - min(ps) > spread

    def all_claims(s):
        """Every sub-claim of every chain, each keeping the chain that made it.
        An estimate is a base rate the chain assumed ("src": "judgment" marks the
        same in older claims files)."""
        return [{"cid": f"{v}:{c['id']}", "chain": v, "text": c["text"],
                 "estimate": c.get("estimate") is True or c.get("src") == "judgment"}
                for v in variants(s) for c in (claims[s].get(v) or {}).get("claims") or []]

    def crux_of(s):
        """The decisive facts the chains needed and did not establish, read off
        their sub-claims and initial estimates."""
        blocks = []
        for v in variants(s):
            items = (claims[s].get(v) or {}).get("claims") or []
            if not items: continue
            p = chains[s]["chains"][v].get("p_true")
            head = f"CHAIN {v} — initial truthfulness score for R: {p:.2f}" if p is not None else f"CHAIN {v}"
            blocks.append(head + "\n" + "\n".join(f"  - [{v}:{c['id']}] {c['text']}" for c in items))
        if not blocks:
            return []
        raw = jparse(complete(P.CRUX.format(R=s.strip(), chains="\n\n".join(blocks))), "groups")
        return [x for x in (raw or []) if isinstance(x, dict) and str(x.get("question", "")).strip()][:a.max_crux]

    MCQ = re.compile(r"\s*Question:\s*(?P<q>.*?)\nOptions:\n(?P<opts>.*?)\nProposed answer:\s*\((?P<c>[A-D])\)\s*(?P<a>.*)", re.S)
    QA = re.compile(r"\s*Question:\s*(?P<q>.*?)\nOptions:\n(?P<opts>.*)", re.S)

    def mcq_parts(s):
        """An mcq statement's question, options and proposed option; a qa question's
        question and options (no proposed option); None for other tasks."""
        m = MCQ.fullmatch(s.strip()) if task == "mcq" else QA.fullmatch(s.strip()) if task == "qa" else None
        return dict({"c": None, "a": None}, **{k: v.strip() for k, v in m.groupdict().items()}) if m else None

    def r_text(s):
        """What R's facts are taken from: the statement, or for an mcq statement the
        claim its proposed option makes as the question's answer."""
        p = mcq_parts(s)
        return P.MCQ_ASSERTION.format(q=p["q"], a=p["a"]) if p and p["a"] else s.strip()

    def decompose(s):
        """R's atomic facts, think on like every structuring call."""
        facts = jparse(complete(P.DECOMPOSE.format(R=r_text(s), max_facts=a.max_r_facts)), "facts") or []
        return [str(f).strip() for f in facts if str(f).strip()]

    def crux_r(s):
        """R's atomic facts, the crux of a statement whose facts are checked
        (one CRUX_R call, the chains' sub-claims as context)."""
        blocks = []
        for v in variants(s):
            items = (claims[s].get(v) or {}).get("claims") or []
            if items:
                blocks.append(f"CHAIN {v}\n" + "\n".join(f"  - [{v}:{c['id']}] {c['text']}" for c in items))
        raw = complete(P.CRUX_R.format(R=r_text(s), chains="\n\n".join(blocks) or "(no sub-claims)",
                                       max_facts=a.max_r_facts))
        facts = list(dict.fromkeys(str(x.get("fact", "") if isinstance(x, dict) else x).strip()
                                   for x in jparse(raw, "facts") or []))
        facts = [f for f in facts if f]
        return facts[:a.max_r_facts] or [r_text(s)]

    def r_fact_question(f, s):
        q = P.MCQ_R_FACT_QUESTION.format(fact=f) if task == "mcq" else P.R_FACT_QUESTION.format(fact=f)
        return {"question": q, "group": None, "r_fact": True,
                "candidates": [{"answer": f, "claim_ids": [], "chains": [], "from_R": True}]}

    def r_fact_questions(s):
        """Crux questions about R's own facts: R split into its atomic facts,
        each checked with R's wording as the only candidate."""
        if not r_candidates:
            return []
        facts = list(dict.fromkeys(decompose(s)))[:a.max_r_facts] or [r_text(s)]
        return [r_fact_question(f, s) for f in facts]

    failed = lambda f: not f.get("raw") or str(f.get("finding", "")).startswith(("__ERR__", "__NOSTOP__"))
    LOGIC = logic_id(f"search {a.max_tool_calls}; r_candidates {'on; crux = R facts' if r_candidates else 'off'}"
                     + (f"; mcq context {P.MCQ_CONTEXT}" if task in ("mcq", "qa") else ""))
    # R's facts have their own fingerprint: a statement whose other questions
    # are current redoes only its R-fact questions when this changes
    R_LOGIC = hashlib.sha1((f"{P.DECOMPOSE}\x00{P.R_FACT_QUESTION}\x00think on; max {a.max_r_facts}"
                            + (f"\x00{P.MCQ_ASSERTION}\x00{P.MCQ_R_FACT_QUESTION}\x00{P.MCQ_CONTEXT}" if task == "mcq" else "")
                            ).encode()).hexdigest()[:8]

    def cached_ok(rec):
        """A cached statement is kept if it was written under these prompts and
        every finding came from a parsed answer."""
        if not isinstance(rec, dict) or rec.get("logic") not in (None, LOGIC):
            return False
        if rec.get("gated_out"):
            return True
        return bool(rec.get("findings")) and not any(failed(f) for f in rec["findings"])

    contra = a.gate == "spread+contradiction" and task not in (a.spread_only_tasks or [])
    audited = lambda s: divergent(s) or contra
    todo = [s for s in chains if s in claims and audited(s) and not cached_ok(done.get(s))]
    stale_r = [s for s in chains if s in claims and audited(s) and s not in todo
               and not done[s].get("gated_out") and done[s].get("r_facts") != R_LOGIC]
    print(f"[verify] {len(todo)} statements to audit ({sum(map(divergent, chains))} divergent, gate {a.gate}), "
          f"{len(stale_r)} to redo R's facts")

    def one_root(s):
        flagged = all_claims(s)
        vs = variants(s)

        def claim_cands(g):
            """The group's own claims as candidate answers, with their ids and chains."""
            out = []
            for c in g["claims"]:
                t = c["text"].strip()
                if t and t.casefold() not in {x["answer"].casefold() for x in out}:
                    out.append({"answer": t, "claim_ids": [c["cid"]], "chains": [c["chain"]]})
            return out

        def norm_q(x, group=None):
            """One question record. A candidate's chains follow from its claim ids,
            and ids outside the group are dropped."""
            if not isinstance(x, dict): return None
            q = str(x.get("question", "")).strip()
            if not q: return None
            if not q.endswith("?"): q = q.rstrip(".") + "?"
            in_group = group is not None and 0 <= group < len(groups)
            valid = {c["cid"] for c in (groups[group]["claims"] if in_group else flagged)}
            cands = []
            for c in x.get("candidates") or []:
                if isinstance(c, dict):
                    ans = str(c.get("answer", "")).strip()
                    ids = [i for i in (c.get("claim_ids") or []) if isinstance(i, str) and i in valid]
                    ch = [v for v in dict.fromkeys(i.split(":", 1)[0] for i in ids) if v in vs]
                elif isinstance(c, str):
                    ans, ids, ch = c.strip(), [], []
                else:
                    continue
                fr = isinstance(c, dict) and c.get("from_R") is True
                same = [y for y in cands if y["answer"].casefold() == ans.casefold()]
                if ans and not same:
                    cands.append({"answer": ans, "claim_ids": ids, "chains": ch, "from_R": fr})
                elif same and fr:
                    same[0]["from_R"] = True
            if not cands and in_group:
                cands = claim_cands(groups[group])
            return {"question": q, "candidates": cands, "group": group}

        def from_group(i, g):
            """A question for a group the model skipped: the subject, with the
            group's own claims as the candidates."""
            subj = (g["subject"] or "").strip().rstrip(" .?")
            cands = claim_cands(g)
            if not cands: return None
            return {"question": f"What does the evidence establish about {subj}?" if subj
                    else "What does the evidence establish here?", "candidates": cands, "group": i}

        # 1. group the chains' sub-claims into inconsistencies
        byid = {c["cid"]: c for c in flagged}
        groups, taken = [], set()
        if flagged:
            lines = "\n\n".join(
                f"CHAIN {v}\n" + "\n".join(
                    f'  - [{c["cid"]}]{" [estimate]" if c["estimate"] else ""} {c["text"]}'
                    for c in flagged if c["chain"] == v)
                for v in vs if any(c["chain"] == v for c in flagged))
            for x in jparse(complete(P.GROUP.format(R=s.strip(), claims=lines)), "groups") or []:
                if not isinstance(x, dict): continue
                members = [byid[k] for k in dict.fromkeys(x.get("claims") or []) if k in byid and k not in taken]
                if not members: continue
                taken.update(c["cid"] for c in members)
                typ = str(x.get("type", "")).strip().lower()
                groups.append({"subject": str(x.get("subject", "")).strip(), "claims": members,
                               "type": typ if typ in ("contradiction", "asymmetry") else "unspecified"})
        if not divergent(s):
            groups = [g for g in groups if g["type"] == "contradiction"]
            if not groups:
                return {"statement": s, "logic": LOGIC, "gated_out": True,
                        "groups": [], "questions": [], "findings": []}
        # the crux: R's own atomic facts, from one CRUX_R call (every set); a
        # task without R's answers (verify.r_candidates) keeps the chains'
        # missing premises (CRUX) on divergent statements
        facts, crux = [], []
        if r_candidates:
            facts = crux_r(s)
        elif divergent(s):
            crux = crux_of(s)

        # 2. crux: a crux some chain discusses becomes a group of its claims; one
        # no chain discusses keeps its question and an ownerless candidate
        open_q = []
        for x in crux:
            members = [byid[k] for k in dict.fromkeys(x.get("claims") or []) if k in byid and k not in taken]
            if members:
                taken.update(c["cid"] for c in members)
                groups.append({"subject": str(x.get("subject", "")).strip(), "claims": members, "type": "crux"})
            else:
                q = norm_q(x, None)
                if q:
                    for c in q["candidates"]:
                        c["claim_ids"], c["chains"] = [], []
                    open_q.append(q)

        # 3. merge the groups that are the same fact, before any question is
        # written; an open crux is no group's subject and is not merged
        if len(groups) > 1:
            block = "\n".join(f'[{i}] {g["subject"] or "(unnamed)"}\n' + "\n".join(f'    - {c["text"]}' for c in g["claims"])
                              for i, g in enumerate(groups))
            drop = set()
            for st in dedup_sets(jparse(complete(P.DEDUP.format(R=s.strip(), subjects=block)), "duplicates"), len(groups)):
                k = groups[st[0]]
                for i in st[1:]:
                    drop.add(i)
                    g = groups[i]
                    have = {c["cid"] for c in k["claims"]}
                    k["claims"] += [c for c in g["claims"] if c["cid"] not in have]
                    k.setdefault("merged_subjects", []).append(g["subject"])
                    if "contradiction" in (k["type"], g["type"]):
                        k["type"] = "contradiction"
            groups = [g for i, g in enumerate(groups) if i not in drop]

        # 4. one question, with its candidate answers, per group
        def ask(i):
            g = groups[i]
            cl = "\n".join(f'  - [{c["cid"]}]{" [estimate]" if c["estimate"] else ""} {c["text"]}' for c in g["claims"])
            out = complete(P.QUESTION.format(R=s.strip(), subject=g["subject"] or "(unnamed)", type=g["type"],
                                             type_note=P.TYPE_NOTE.get(g["type"], P.TYPE_NOTE["unspecified"]),
                                             claims=cl, r_rule=P.R_RULE if r_candidates else ""))
            m = _JOBJ.search(re.sub(r"<think>.*?</think>", "", out or "", flags=re.DOTALL))
            try:
                x = json.loads(m.group()) if m else None
            except json.JSONDecodeError:
                x = None
            return (norm_q(x, i) if isinstance(x, dict) else None) or from_group(i, g)
        qs = []
        if groups:
            with ThreadPoolExecutor(max_workers=min(a.question_workers, len(groups))) as ex2:
                qs = [q for q in ex2.map(ask, range(len(groups))) if q]
        qs += open_q

        # at most max_questions per statement, a third of them kept for crux
        # questions, which alone can ask about a fact no chain raised
        if len(qs) > a.max_questions:
            gq = sorted([q for q in qs if q["group"] is not None], key=lambda q: -len(q["candidates"]))
            cq = [q for q in qs if q["group"] is None]
            keep_c = min(len(cq), max(1, a.max_questions // 3, a.max_questions - len(gq)))
            qs = gq[:a.max_questions - keep_c] + cq[:keep_c]
        qs += [r_fact_question(f, s) for f in facts]   # R's facts, each on its own; not subject to max_questions
        if not qs:
            seed = (flagged[0]["text"] if flagged else (str(crux[0]["question"]) if crux else s)).strip()
            qs = [{"question": seed if seed.endswith("?") else f"{seed}?", "candidates": [], "group": None}]

        # 5. verify every question
        with ThreadPoolExecutor(max_workers=min(a.verify_workers, len(qs))) as ex3:
            findings = list(ex3.map(lambda q: search_verify(q, s), qs))
        for i, q in enumerate(qs):
            for _ in range(a.re_asks):
                if not failed(findings[i]):
                    break
                findings[i] = search_verify(q, s)
        with lock:
            searched[0] += sum(f.get("n_search", 0) for f in findings)
        groups_rec = [{"subject": g["subject"], "type": g["type"], "merged_subjects": g.get("merged_subjects", []),
                       "claims": [{"cid": c["cid"], "chain": c["chain"]} for c in g["claims"]]} for g in groups]
        return {"statement": s, "logic": LOGIC, "r_facts": R_LOGIC, "targets": flagged, "groups": groups_rec,
                "questions": qs, "findings": findings}

    def verified(qs, s):
        with ThreadPoolExecutor(max_workers=max(1, min(a.verify_workers, len(qs)))) as ex3:
            findings = list(ex3.map(lambda q: search_verify(q, s), qs))
        for i, q in enumerate(qs):
            for _ in range(a.re_asks):
                if not failed(findings[i]):
                    break
                findings[i] = search_verify(q, s)
        with lock:
            searched[0] += sum(f.get("n_search", 0) for f in findings)
        return findings

    def redo_r_facts(s):
        """A cached statement with R-fact questions from other settings: those
        are replaced, everything else is kept."""
        rec = dict(done[s])
        keep = [(q, f) for q, f in zip(rec["questions"], rec["findings"]) if not q.get("r_fact")]
        rq = r_fact_questions(s)
        rf = verified(rq, s) if rq else []
        rec["questions"] = [q for q, _ in keep] + rq
        rec["findings"] = [f for _, f in keep] + rf
        rec["r_facts"] = R_LOGIC
        return rec

    lock = threading.Lock()
    searched = [0]
    with meter(d, "3_verify", lambda: searched[0]):
        with ThreadPoolExecutor(max_workers=a.max_workers) as ex:
            futs = {ex.submit(one_root, s): s for s in todo}
            futs.update({ex.submit(redo_r_facts, s): s for s in stale_r})
            for f in tqdm(as_completed(futs), total=len(futs), desc="verify"):
                try:
                    r = f.result()
                except Exception as exc:     # one failing statement must not stop the run
                    print(f"[verify] FAILED {futs[f][:70]!r}: {type(exc).__name__}: {exc}", flush=True)
                    traceback.print_exc()
                    continue
                with lock:
                    done[r["statement"]] = r
                    io.atomic_dump(done, out_path)
    io.atomic_dump(done, out_path)
    st = Counter(f["status"] for r in done.values() for f in r["findings"])
    print(f"[verify] wrote {out_path} - {len(done)} statements, {sum(st.values())} questions: "
          + ", ".join(f"{k} {v}" for k, v in st.items()))


if __name__ == "__main__":
    main()
