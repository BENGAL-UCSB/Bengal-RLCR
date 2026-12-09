"""Rebuild stage-5 judge context as RLCR-CRED evidence rows.

The training statement is "CHAIN X's verdict that R is {true|false} is correct."
The evidence block is the shared stage-5 context (chain verdicts + verification
questions) without the 35B judge's STEPS. Labels come from gold vs the chain's
verdict (p_true >= 0.5), never from the 35B w_i.

Hash check: sha1 of the reconstructed full judge prompt for the first chain
in chains.json order must equal judge.json[s]["context"] on every judged IFQA
statement. That is the same fingerprint stages/5_judge.py.context() stores.

  python pipeline_v2/97_cred_context.py check
  python pipeline_v2/97_cred_context.py dump --run RUN --ds hover --out hover.jsonl
  python pipeline_v2/97_cred_context.py tokens [--jsonl PATH] [--closing-chars N]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from reccon import config, io
from reccon.answer_scores import usable
from reccon.prompts import judge as P
from src.rlcr_belief import BELIEF_SYSTEM_PROMPT, PHASE1_EVIDENCE_TMPL

_spec = importlib.util.spec_from_file_location(
    "stage5_judge", os.path.join(ROOT, "stages", "5_judge.py"))
j5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(j5)

IFQA_CHAINS = "/data1/songyang/bengal-runs/e1_native/run/ifqa"
IFQA_JUDGED = "/data1/songyang/bengal-runs/e1e2e3/run/ifqa"
TOKENIZER = "/data1/songyang/bengal-runs/RLCR-D"
TARGET_P99 = 3584
VS = ("s1", "s2", "s3")


def findings_of(vf_rec):
    return [f for f in (vf_rec or {}).get("findings", []) if usable(f)]


def labels_for(statement, chain_ids):
    order = list(chain_ids)
    random.Random(statement).shuffle(order)
    return order, dict(zip(order, "ABCDEFGH"))


def chain_blocks(statement, rec, task, closing_chars):
    order, lab = labels_for(statement, rec["chains"])
    blocks = []
    for u in order:
        cu = rec["chains"][u]
        head = (
            f"CHAIN {lab[u]} - its answer: ({cu.get('answer')}) "
            f"(its probabilities: {', '.join(f'{k} {p:.2f}' for k, p in (cu.get('probs') or {}).items())})\n"
            if task == "qa" else
            f"CHAIN {lab[u]} - its verdict: R is {'true' if cu['p_true'] >= 0.5 else 'false'} "
            f"(its truthfulness estimate for R: {cu['p_true']:.2f})\n")
        blocks.append(head + f"  closing rationale: {j5.closing(cu.get('raw', ''), closing_chars)}")
    return order, lab, blocks


def build_judge_prompt(statement, v, rec, findings, l2rec, task, closing_chars):
    """Byte-identical to stages/5_judge.py build(s, v) for a factcheck statement."""
    order, lab, blocks = chain_blocks(statement, rec, task, closing_chars)
    qs = j5.question_lines(findings, l2rec, lab)
    joined_c = "\n\n".join(blocks)
    joined_q = "\n\n".join(qs) or "(none)"
    if v is None:
        prompt = P.R_TMPL.format(
            R=statement.strip(), task_note=P.TASK_NOTE[task],
            chains=joined_c, questions=joined_q)
        return prompt, lab, len(qs)
    steps = P.STEPS[task].replace("{focus}", lab[v])
    prompt = P.TMPL.replace("{steps}", steps.replace("{", "{{").replace("}", "}}")).format(
        focus=lab[v], R=statement.strip(), task_note=P.TASK_NOTE[task],
        chains=joined_c, questions=joined_q)
    return prompt, lab, len(qs)


def context_hash(prompt):
    return hashlib.sha1(prompt.encode()).hexdigest()[:12]


def evidence_block(statement, rec, findings, l2rec, task, closing_chars):
    """The shared stage-5 context, without STEPS or 'the chain you score'."""
    _order, lab, blocks = chain_blocks(statement, rec, task, closing_chars)
    qs = j5.question_lines(findings, l2rec, lab)
    text = (
        f"R: {statement.strip()}\n"
        f"{P.TASK_NOTE[task]}\n"
        + "\n\n".join(blocks)
        + "\n\nVERIFICATION QUESTIONS (targeted retrieval on the disputed facts)\n"
        + ("\n\n".join(qs) or "(none)")
    )
    return text, lab


def verdict_sentence(lab, chain_id, p_true):
    side = "true" if float(p_true) >= 0.5 else "false"
    return f"CHAIN {lab[chain_id]}'s verdict that R is {side} is correct."


def chain_correct(p_true, gold):
    return (float(p_true) >= 0.5) == bool(gold)


def problem_text(sentence, evidence):
    return PHASE1_EVIDENCE_TMPL.format(statement=sentence, evidence=evidence)


def load_run(run, ds, tag=""):
    d = os.path.join(run, ds)
    chains = io.load_chains(d)
    vf = io.load(io.path(d, "verify", tag), {})
    l2 = io.load(io.path(d, "layer2", tag), {})
    return d, chains, vf, l2


def iter_rows(chains, vf, l2, task, closing_chars, dataset, require_findings=True):
    for s, rec in chains.items():
        cs = rec.get("chains") or {}
        if rec.get("gold") is None:
            continue
        if not all((cs.get(v) or {}).get("p_true") is not None for v in VS):
            continue
        findings = findings_of(vf.get(s))
        if require_findings and not findings:
            continue
        ps = [float(cs[v]["p_true"]) for v in VS]
        spread = (max(ps) - min(ps)) > 0.25
        evidence, lab = evidence_block(s, rec, findings, l2.get(s), task, closing_chars)
        gold = bool(rec["gold"])
        first = next(iter(cs))
        judge_prompt, _, _ = build_judge_prompt(
            s, first, rec, findings, l2.get(s), task, closing_chars)
        sha = context_hash(judge_prompt)
        for v in VS:
            p = float(cs[v]["p_true"])
            y = chain_correct(p, gold)
            sent = verdict_sentence(lab, v, p)
            yield {
                "statement": s,
                "chain": v,
                "chain_label": lab[v],
                "verdict_sentence": sent,
                "evidence": evidence,
                "problem": problem_text(sent, evidence),
                "y": y,
                "answer": "True" if y else "False",
                "p_true": p,
                "root_gold": gold,
                "spread": spread,
                "dataset": dataset,
                "n_questions": len(findings),
                "prompt_chars": len(judge_prompt),
                "judge_prompt_sha12": sha,
            }


def cmd_check(args):
    chains = io.load_chains(IFQA_CHAINS)
    vf = io.load(io.path(IFQA_JUDGED, "verify", ""))
    l2 = io.load(io.path(IFQA_JUDGED, "layer2", ""), {})
    jd = io.load(io.path(IFQA_JUDGED, "judge", ""))
    task = "factcheck"
    n = hit = miss = skipped = 0
    first_miss = None
    for s, rec in jd.items():
        stored = rec.get("context")
        if not stored or s not in chains:
            skipped += 1
            continue
        n += 1
        findings = findings_of(vf.get(s))
        first = next(iter(chains[s]["chains"]))
        prompt, _, _ = build_judge_prompt(
            s, first, chains[s], findings, l2.get(s), task, args.closing_chars)
        got = context_hash(prompt)
        if got == stored:
            hit += 1
        else:
            miss += 1
            if first_miss is None:
                first_miss = (s, stored, got, len(prompt))
    print(json.dumps({
        "judged": len(jd), "checked": n, "hit": hit, "miss": miss,
        "skipped": skipped, "closing_chars": args.closing_chars,
        "first_miss": None if first_miss is None else {
            "statement": first_miss[0][:120],
            "stored": first_miss[1], "got": first_miss[2],
            "prompt_chars": first_miss[3],
        },
    }, indent=2))
    if miss:
        raise SystemExit(f"hash check failed: {miss}/{n} mismatches")
    if hit == 0:
        raise SystemExit("hash check matched nothing")
    print(f"[97] hash check ok {hit}/{n}")


def cmd_dump(args):
    cfg = config.load(args.config)
    task = config.task_of(cfg, args.ds)
    _d, chains, vf, l2 = load_run(args.run, args.ds, args.tag)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    n = n_spread = n_pos = 0
    with open(args.out, "w") as f:
        for row in iter_rows(chains, vf, l2, task, args.closing_chars, args.ds):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            n_spread += int(row["spread"])
            n_pos += int(row["y"])
    print(json.dumps({
        "out": args.out, "rows": n, "spread_rows": n_spread,
        "label_true": n_pos, "label_rate": round(n_pos / n, 3) if n else None,
        "closing_chars": args.closing_chars,
    }))


def _token_counts(rows, tok):
    lengths = []
    for row in rows:
        msgs = [
            {"role": "system", "content": BELIEF_SYSTEM_PROMPT},
            {"role": "user", "content": f"\n\n{row['problem']}\n\n"},
        ]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        lengths.append(len(tok.encode(text)))
    return np.asarray(lengths, dtype=int)


def _summarise(lengths):
    if len(lengths) == 0:
        return {}
    return {
        "n": int(len(lengths)),
        "p50": int(np.percentile(lengths, 50)),
        "p90": int(np.percentile(lengths, 90)),
        "p99": int(np.percentile(lengths, 99)),
        "max": int(lengths.max()),
        "frac_over_target": round(float((lengths > TARGET_P99).mean()), 4),
    }


def cmd_tokens(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if args.jsonl:
        rows = [json.loads(l) for l in open(args.jsonl) if l.strip()]
    else:
        chains = io.load_chains(IFQA_CHAINS)
        vf = io.load(io.path(IFQA_JUDGED, "verify", ""))
        l2 = io.load(io.path(IFQA_JUDGED, "layer2", ""), {})
        rows = list(iter_rows(
            chains, vf, l2, "factcheck", args.closing_chars, "ifqa"))
    lengths = _token_counts(rows, tok)
    summary = _summarise(lengths)
    summary["closing_chars"] = args.closing_chars
    summary["target_p99"] = TARGET_P99
    if summary.get("p99", 0) > TARGET_P99 and args.closing_chars == 0:
        chosen = None
        for cap in (4000, 2500, 1500, 800, 400):
            rebuilt = list(iter_rows(
                io.load_chains(IFQA_CHAINS),
                io.load(io.path(IFQA_JUDGED, "verify", "")),
                io.load(io.path(IFQA_JUDGED, "layer2", ""), {}),
                "factcheck", cap, "ifqa"))
            alt = _summarise(_token_counts(rebuilt, tok))
            alt["closing_chars"] = cap
            summary.setdefault("caps", []).append(alt)
            if alt["p99"] <= TARGET_P99 and chosen is None:
                chosen = cap
        summary["recommended_closing_chars"] = chosen
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("check")
    p_check.add_argument("--closing-chars", type=int, default=0)
    p_check.set_defaults(func=cmd_check)

    p_dump = sub.add_parser("dump")
    p_dump.add_argument("--run", required=True)
    p_dump.add_argument("--ds", required=True)
    p_dump.add_argument("--out", required=True)
    p_dump.add_argument("--tag", default="")
    p_dump.add_argument("--config", default=os.path.join(ROOT, "configs", "reccon.yaml"))
    p_dump.add_argument("--closing-chars", type=int, default=0)
    p_dump.set_defaults(func=cmd_dump)

    p_tok = sub.add_parser("tokens")
    p_tok.add_argument("--jsonl")
    p_tok.add_argument("--tokenizer", default=TOKENIZER)
    p_tok.add_argument("--closing-chars", type=int, default=0)
    p_tok.set_defaults(func=cmd_tokens)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
