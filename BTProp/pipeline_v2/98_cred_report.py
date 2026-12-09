"""IFQA spread-subset report for the RLCR-CRED w_i substitution.

Does not write judge.json. Rebuilds p_rw in memory: chain mean vs 35B w_i vs
an optional 8B scores jsonl keyed by (statement, chain). Parse failure keeps
the 35B t (never 0.5). Gate is the 387 spread&judged statements, not the 194
contradiction roots.

  python pipeline_v2/98_cred_report.py
  python pipeline_v2/98_cred_report.py --scores PATH.jsonl
  python pipeline_v2/98_cred_report.py score --base-url URL --model NAME
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from reccon import io
from src.rlcr_belief import BELIEF_SYSTEM_PROMPT, extract_belief

_s = importlib.util.spec_from_file_location(
    "cred_ctx", os.path.join(ROOT, "pipeline_v2", "97_cred_context.py"))
ctx = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ctx)
_e = importlib.util.spec_from_file_location(
    "ev", os.path.join(ROOT, "eval", "evaluate.py"))
ev = importlib.util.module_from_spec(_e)
_e.loader.exec_module(ev)

CHAINS = ctx.IFQA_CHAINS
JUDGED = ctx.IFQA_JUDGED
VS = ctx.VS
OUT_DIR = "/data1/songyang/bengal-runs/cred_pool"
SCORES_DEFAULT = os.path.join(OUT_DIR, "ifqa_cred_scores.jsonl")
REPORT_DEFAULT = os.path.join(OUT_DIR, "report_cred.json")
B = 10000
SEED = 0


def load_spread():
    """387 spread&judged IFQA statements with chain p_true, 35B w_i, gold."""
    chains = io.load_chains(CHAINS)
    jd = io.load(io.path(JUDGED, "judge", ""))
    keep = {r["statement"].strip() for r in io.load(io.path(JUDGED, "statements"))}
    rows = []
    for s, rec in chains.items():
        if rec.get("gold") is None or s.strip() not in keep:
            continue
        cs = rec.get("chains") or {}
        if not all((cs.get(v) or {}).get("p_true") is not None for v in VS):
            continue
        judged = jd.get(s) or {}
        if not judged.get("parse_ok"):
            continue
        ps = {v: float(cs[v]["p_true"]) for v in VS}
        if max(ps.values()) - min(ps.values()) <= 0.25:
            continue
        w = {v: float(judged["chains"][v]["t"]) for v in VS}
        rows.append({
            "statement": s,
            "gold": bool(rec["gold"]),
            "p": ps,
            "w35": w,
            "y": {v: ctx.chain_correct(ps[v], rec["gold"]) for v in VS},
        })
    return rows


def reweight(p, w):
    total = sum(w.values())
    if total <= 0:
        return float(np.mean(list(p.values())))
    return sum(w[v] * p[v] for v in VS) / total


def pack_statement(p, g):
    vals = ev.metrics(p, g)
    return {k: round(float(v), 4) for k, v in zip(ev.METRICS, vals)}


def pack_row(t, y):
    t = np.asarray(t, float)
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        auroc = float("nan")
    else:
        auroc = 100 * roc_auc_score(y.astype(int), t)
    return {
        "AUROC": round(float(auroc), 4),
        "Acc": round(float(100 * np.mean((t >= 0.5) == y)), 4),
        "Brier": round(float(100 * np.mean((t - y.astype(float)) ** 2)), 4),
        "mean_y1": round(float(t[y].mean()) if y.any() else float("nan"), 4),
        "mean_y0": round(float(t[~y].mean()) if (~y).any() else float("nan"), 4),
        "n": int(len(y)), "n_pos": int(y.sum()),
    }


def load_scores(path):
    out = {}
    if not path or not os.path.exists(path):
        return out
    for line in open(path):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("value") is None:
            continue
        out[(rec["statement"], rec["chain"])] = float(rec["value"])
    return out


def apply_8b(rows, scores):
    """Replace w_i with 8B where parsed; keep 35B on failure."""
    w8 = []
    n_hit = n_keep = 0
    for row in rows:
        w = dict(row["w35"])
        for v in VS:
            if (row["statement"], v) in scores:
                w[v] = scores[(row["statement"], v)]
                n_hit += 1
            else:
                n_keep += 1
        w8.append(w)
    return w8, n_hit, n_keep


def report(rows, scores=None):
    g = np.array([r["gold"] for r in rows])
    mean = np.array([float(np.mean(list(r["p"].values()))) for r in rows])
    rw35 = np.array([reweight(r["p"], r["w35"]) for r in rows])
    t35 = np.array([r["w35"][v] for r in rows for v in VS])
    y = np.array([r["y"][v] for r in rows for v in VS])
    out = {
        "n_statements": len(rows),
        "n_true": int(g.sum()),
        "n_false": int((~g).sum()),
        "n_rows": int(len(y)),
        "statement": {
            "chain_mean": pack_statement(mean, g),
            "reweight_35b": pack_statement(rw35, g),
        },
        "row": {"w35": pack_row(t35, y)},
        "bootstrap_auroc_10000_seed0": {
            "reweight35_minus_chain_mean": ev.ci_record(
                ev.boot_deltas(g, mean, rw35, B, SEED)),
        },
    }
    if scores is not None:
        w8, n_hit, n_keep = apply_8b(rows, scores)
        rw8 = np.array([reweight(r["p"], w) for r, w in zip(rows, w8)])
        t8 = np.array([w[v] for w in w8 for v in VS])
        out["n_8b_hit"] = n_hit
        out["n_8b_kept_35b"] = n_keep
        out["statement"]["reweight_8b"] = pack_statement(rw8, g)
        out["row"]["w8"] = pack_row(t8, y)
        out["bootstrap_auroc_10000_seed0"]["reweight8_minus_chain_mean"] = ev.ci_record(
            ev.boot_deltas(g, mean, rw8, B, SEED))
        out["bootstrap_auroc_10000_seed0"]["reweight8_minus_reweight35"] = ev.ci_record(
            ev.boot_deltas(g, rw35, rw8, B, SEED))
        between = []
        for w in w8:
            vals = np.array(list(w.values()), float)
            between.append(float(vals.std()))
        out["between_chain_w_std_mean"] = round(float(np.mean(between)), 4)
    return out


def dump_eval_rows(closing_chars=0):
    chains = io.load_chains(CHAINS)
    vf = io.load(io.path(JUDGED, "verify", ""))
    l2 = io.load(io.path(JUDGED, "layer2", ""), {})
    by_stmt = {r["statement"]: r for r in load_spread()}
    rows = []
    for rec in ctx.iter_rows(chains, vf, l2, "factcheck", closing_chars, "ifqa"):
        if rec["statement"] in by_stmt and rec["spread"]:
            rows.append(rec)
    return rows


def cmd_report(args):
    rows = load_spread()
    scores = load_scores(args.scores) if args.scores else (
        load_scores(SCORES_DEFAULT) if os.path.exists(SCORES_DEFAULT) else None)
    if scores is not None and len(scores) == 0:
        scores = None
    out = report(rows, scores)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(out, indent=2))
    print(f"[98] wrote {args.out}")


def cmd_score(args):
    from openai import OpenAI
    eval_rows = dump_eval_rows(args.closing_chars)
    done = load_scores(args.scores)
    todo = [r for r in eval_rows if (r["statement"], r["chain"]) not in done]
    print(f"cached {len(done)} todo {len(todo)}", flush=True)
    url = args.base_url
    if not url.endswith("/v1"):
        url = url.rstrip("/") + "/v1"
    client = OpenAI(base_url=url, api_key="EMPTY")
    os.makedirs(os.path.dirname(os.path.abspath(args.scores)) or ".", exist_ok=True)
    lock = threading.Lock()
    out = open(args.scores, "a")

    def one(row):
        msgs = [
            {"role": "system", "content": BELIEF_SYSTEM_PROMPT},
            {"role": "user", "content": f"\n\n{row['problem']}\n\n"},
        ]
        last = None
        for attempt in range(4):
            try:
                resp = client.chat.completions.create(
                    model=args.model, messages=msgs, temperature=0,
                    max_tokens=args.max_tokens,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                raw = resp.choices[0].message.content or ""
                return {**row, "value": extract_belief(raw), "raw": raw[:800]}
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(min(16, 2 ** attempt))
        return {**row, "value": None, "raw": f"call_failed: {type(last).__name__}: {last}"}

    n = fails = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, r) for r in todo]
        for fu in as_completed(futs):
            rec = fu.result()
            with lock:
                out.write(json.dumps({
                    "statement": rec["statement"], "chain": rec["chain"],
                    "value": rec["value"],
                    "error": None if rec["value"] is not None else "parse_fail",
                    "raw": rec.get("raw", "")[:400],
                }, ensure_ascii=False) + "\n")
                out.flush()
                n += 1
                fails += int(rec["value"] is None)
                if n % 50 == 0:
                    print(f"  scored {n}/{len(todo)} fail {fails}", flush=True)
    out.close()
    print(f"scored {n} fail {fails}", flush=True)
    args.out = args.out or REPORT_DEFAULT
    cmd_report(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", default="")
    ap.add_argument("--out", default=REPORT_DEFAULT)
    sub = ap.add_subparsers(dest="cmd")
    p_score = sub.add_parser("score")
    p_score.add_argument("--base-url", required=True)
    p_score.add_argument("--model", default="rlcr-cred")
    p_score.add_argument("--scores", default=SCORES_DEFAULT)
    p_score.add_argument("--out", default=REPORT_DEFAULT)
    p_score.add_argument("--workers", type=int, default=8)
    p_score.add_argument("--max-tokens", type=int, default=2048)
    p_score.add_argument("--closing-chars", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "score":
        cmd_score(args)
    else:
        if not args.scores:
            args.scores = SCORES_DEFAULT if os.path.exists(SCORES_DEFAULT) else ""
        cmd_report(args)


if __name__ == "__main__":
    main()
