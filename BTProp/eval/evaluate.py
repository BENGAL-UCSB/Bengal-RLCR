"""Evaluate ReCCon's final estimate against the chain mean (RAG + self-consistency).

The final estimate for a statement stage 3 audited:

  divergent (spread above    the chains' own estimates p_i weighted by the
  the config's spread)       stage-5 scores w_i (the probability that chain
                             i's verdict is right): sum(w_i p_i) / sum(w_i)
  contradiction-only         the same reweighted estimate, averaged (weight
  (audited below the spread) eval.mix) with a score of R itself (eval.r_source):
                             the judge's truthfulness for R from the whole
                             verification record (r_judge), or the lowest
                             truthfulness of R's own facts (r_facts). The
                             chains agree here, so their weights cannot move
                             the estimate. Counterfactuals, and tasks without
                             R's own facts (verify.r_candidates: not
                             forecasts), keep the reweighted estimate.
  everything else            the chain mean

Rows: the chain mean (RAG + self-consistency), "reweight" (the reweighted
estimate alone) and "reccon" (the final estimate). Subsets: the full set, the divergent set (spread above the
config's spread), and, when stage 3 also audited contradictions below the
spread (verify.gate spread+contradiction), the contradiction-only set and the
audited set (divergent plus contradiction-only).

Metrics, all x100, as in the paper: AUROC and PR-AUC treat a hallucination
(gold false) as the positive class, scored by 1 - p; Acc = mean(1[p >= 0.5] ==
gold); Brier = mean((p - gold)^2), lower is better.

--bootstrap B runs a paired bootstrap of reccon minus the chain mean on the
full and divergent sets (B resamples, seed 0; the paper used 10000): the AUROC
difference, its 95% interval and p = P(difference <= 0). With several datasets
it also reports the mean AUROC and a macro bootstrap over the datasets.

Usage:
  evaluate.py hover --run runs/myrun
  evaluate.py factchd hover ifqa futurex --run runs/myrun --bootstrap 10000
"""
import os, sys, json, argparse
import numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reccon import config, io
from reccon.answer_scores import answer_scores, usable
from reccon.prompts.verify import R_FACT_QUESTION
from sklearn.metrics import roc_auc_score, average_precision_score

R_FACT_PREFIX = R_FACT_QUESTION.split("{")[0]

VS = ("s1", "s2", "s3")
METRICS = ("AUROC", "PR-AUC", "Acc", "Brier")


def auroc(p, gold):
    """Hallucination (gold false) is the positive class, scored by 1 - p. NaN
    when the statements carry one label only (a small sample or subset)."""
    gold = np.asarray(gold, bool)
    if gold.all() or not gold.any():
        return float("nan")
    return 100 * roc_auc_score((~gold).astype(int), 1 - np.asarray(p, float))


def metrics(p, gold):
    p = np.asarray(p, float); gold = np.asarray(gold, bool)
    y, s = (~gold).astype(int), 1 - p
    ap = 100 * average_precision_score(y, s) if 0 < y.sum() < len(y) else float("nan")
    return [auroc(p, gold), ap, 100 * np.mean((p >= 0.5) == gold), 100 * np.mean((p - gold) ** 2)]


def r_answers(finding_list, l2rec=None):
    """Truthfulness of R's own facts, the questions stage 3 asks about R alone,
    scored as the judge sees them (the Layer-2 posterior when the verifier left
    a fact unsettled). R's position on a question the chains raised is left
    out: it is judged together with the chains' answers, not independently."""
    out = []
    for f in finding_list:
        if not (usable(f) and is_r_fact(f)):
            continue
        sc = answer_scores(f, l2rec)
        out += [t for cv in f.get("candidate_verdicts") or [] if cv.get("from_R")
                and (t := sc.get(str(cv.get("candidate", "")).strip(), (None,))[0]) is not None]
    return out


def is_r_fact(f):
    return bool(f.get("r_fact")) or str(f.get("q", "")).startswith(R_FACT_PREFIX)


def estimates(D, tag, spread, mix, r_answers_on=True, r_source="r_facts", contra=True, *, judge_tag=None,
              repeat_source=True):
    """gold, chain mean, reweighted and final estimate, divergent and audited masks."""
    keep = {r["statement"].strip() for r in io.load(io.path(D, "statements"))}
    tr = [t for t in io.load_chains(D).values() if t["statement"].strip() in keep and t.get("gold") is not None
          and all((t["chains"].get(v) or {}).get("p_true") is not None for v in VS)]
    judged_recs = io.load(io.path(D, "judge", tag if judge_tag is None else judge_tag))
    vf = io.load(io.path(D, "verify", tag))
    l2 = io.load(io.path(D, "layer2", tag), {})

    g = np.array([bool(t["gold"]) for t in tr])
    ps = [{v: float(t["chains"][v]["p_true"]) for v in VS} for t in tr]
    sp = np.array([max(p.values()) - min(p.values()) > spread for p in ps])
    mean = np.array([np.mean(list(p.values())) for p in ps])
    reweight, judged = mean.copy(), np.zeros(len(tr), bool)
    for i, (t, p) in enumerate(zip(tr, ps)):
        rec = judged_recs.get(t["statement"]) or {}
        if not rec.get("parse_ok") or (not contra and not sp[i]):   # verify.spread_only_tasks: divergent only
            continue
        judged[i] = True
        w = {v: float(rec["chains"][v]["t"]) for v in VS}
        if sum(w.values()) > 0:
            reweight[i] = sum(w[v] * p[v] for v in VS) / sum(w.values())
    reccon, nmix = reweight.copy(), 0
    for i, t in enumerate(tr):
        if not r_answers_on or sp[i] or not judged[i]:
            continue
        if r_source == "r_judge":
            rj = (judged_recs.get(t["statement"]) or {}).get("R") or {}
            rs = [float(rj["t"])] if rj.get("parse_ok") else []
        else:
            rs = r_answers((vf.get(t["statement"]) or {}).get("findings", []), l2.get(t["statement"]))
        if rs:
            reccon[i] = (1 - mix) * reweight[i] + mix * min(rs)
            nmix += 1
    # a statement that stands for several identical source items (RAGTruth: the
    # same response to the same context from several models) counts that often
    data = os.path.join(config.REPO, "data", f"{os.path.basename(os.path.normpath(D))}.json")
    times = Counter(r["statement"].strip() for r in io.load(data, [])) if repeat_source and os.path.exists(data) else {}
    n = np.array([times.get(t["statement"].strip(), 1) for t in tr])
    if (n > 1).any():
        g, mean, reweight, reccon, sp, judged = (np.repeat(x, n) for x in (g, mean, reweight, reccon, sp, judged))
    return g, mean, reweight, reccon, sp, judged | sp, int(judged.sum()), nmix


def boot_deltas(g, a, b, B, seed=0):
    """AUROC(b) - AUROC(a) over B paired resamples (one-class resamples skipped)."""
    rng = np.random.default_rng(seed); n = len(g); d = np.empty(B)
    for k in range(B):
        idx = rng.integers(0, n, n)
        if g[idx].all() or (~g[idx]).all():
            d[k] = np.nan; continue
        d[k] = auroc(b[idx], g[idx]) - auroc(a[idx], g[idx])
    return d[~np.isnan(d)]


def ci(d):
    lo, hi = np.percentile(d, [2.5, 97.5])
    return f"delta {d.mean():+5.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  p(delta<=0) = {(d <= 0).mean():.4f}"


def ci_record(d):
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"delta": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p": round(float((d <= 0).mean()), 6), "resamples": int(len(d))}


def markdown(report):
    """The results as tables: one per subset, datasets as rows."""
    out = [f"# Results: {report['run']}", ""]
    subsets = list(dict.fromkeys(sub for r in report["datasets"].values() for sub in r["subsets"]))
    for sub in subsets:
        out += [f"## {sub}", "", "| dataset | n | method | " + " | ".join(METRICS) + " |",
                "|---|---|---|" + "---|" * len(METRICS)]
        for ds, r in report["datasets"].items():
            if sub not in r["subsets"]:
                continue
            x = r["subsets"][sub]
            for method, vals in x["metrics"].items():
                out.append(f"| {ds} | {x['n']} | {method} | " + " | ".join(f"{vals[k]:.2f}" for k in METRICS) + " |")
        out.append("")
    if report.get("mean_auroc"):
        out += ["## mean AUROC over datasets", "", "| subset | chain mean | reccon | macro delta [95% CI] | p |", "|---|---|---|---|---|"]
        for sub, m in report["mean_auroc"].items():
            b = m.get("bootstrap")
            out.append(f"| {sub} | {m['chain mean']:.2f} | {m['reccon']:.2f} | "
                       + (f"{b['delta']:+.2f} [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}] | {b['p']:.4f} |" if b else "- | - |"))
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", nargs="+")
    ap.add_argument("--run", required=True, help="run directory: <run>/<ds>/ holds the stage outputs")
    ap.add_argument("--tag", default="", help="suffix of the stage 3-6 outputs")
    ap.add_argument("--judge-tag", default=None, help="use a separate suffix for the Stage 5 judge")
    ap.add_argument("--bootstrap", type=int, default=0, help="paired bootstrap resamples (0: none; the paper used 10000)")
    ap.add_argument("--out", default=None, help="write results.json and results.md to this directory")
    a, cfg = config.setup(ap, "eval")

    report = {"run": a.run, "tag": a.tag, "spread": cfg["spread"], "mix": a.mix, "r_source": a.r_source, "bootstrap": a.bootstrap,
              "metrics": list(METRICS), "datasets": {}}
    if a.judge_tag is not None:
        report["judge_tag"] = a.judge_tag
    auc_table, boots = {}, {}
    for ds in a.ds:
        g, mean, reweight, reccon, sp, aud, nj, nmix = estimates(os.path.join(a.run, ds), a.tag, cfg["spread"], a.mix,
                                                                   config.task_of(cfg, ds) in cfg["verify"]["r_candidates"], a.r_source,
                                                                   config.task_of(cfg, ds) not in cfg["verify"].get("spread_only_tasks", []),
                                                                   judge_tag=a.judge_tag)
        subsets = [("full", np.ones_like(sp)), ("divergent", sp)] + (
            [("contradiction", aud & ~sp), ("audited", aud)] if (aud & ~sp).any() else [])
        rows = (("chain mean", mean), ("reweight", reweight), ("reccon", reccon))
        rec = report["datasets"][ds] = {"statements": len(g), "divergent": int(sp.sum()), "judged": nj,
                                        "r_answers_mixed": nmix, "subsets": {}}
        for name, m in subsets:
            rec["subsets"][name] = {"n": int(m.sum()), "metrics": {
                method: dict(zip(METRICS, (float(v) for v in metrics(x[m], g[m])))) for method, x in rows}}
        print(f"{ds}: {len(g)} statements, {int(sp.sum())} divergent, {nj} judged, "
              f"R's answers mixed into {nmix} contradiction-only")
        print(f"  {'':11s}" + "".join(f"  {name} (n={int(m.sum())})".ljust(34) for name, m in subsets))
        print(f"  {'':11s}" + "".join(("  " + " ".join(f"{x:>7s}" for x in METRICS)).ljust(34) for _ in subsets))
        for method, _x in rows:
            print(f"  {method:11s}" + "".join(("  " + " ".join(f"{rec['subsets'][name]['metrics'][method][k]:7.2f}" for k in METRICS)).ljust(34)
                                               for name, _ in subsets))
        auc_table[ds] = {sub: (auroc(mean[m], g[m]), auroc(reccon[m], g[m])) for sub, m in subsets[:2]}
        if a.bootstrap:
            for sub, m in subsets[:2]:
                if g[m].all() or not g[m].any():
                    continue                  # one label only: no AUROC to compare
                boots[(ds, sub)] = boot_deltas(g[m], mean[m], reccon[m], a.bootstrap)
                rec["subsets"][sub]["bootstrap_auroc"] = ci_record(boots[(ds, sub)])
                print(f"  bootstrap {sub:9s} reccon - chain mean: {ci(boots[(ds, sub)])}")
        print()
    if len(a.ds) > 1:
        report["mean_auroc"] = {}
        for sub in ("full", "divergent"):
            base = np.mean([auc_table[ds][sub][0] for ds in a.ds]); ours = np.mean([auc_table[ds][sub][1] for ds in a.ds])
            report["mean_auroc"][sub] = {"chain mean": round(float(base), 4), "reccon": round(float(ours), 4)}
            line = f"mean AUROC over {len(a.ds)} datasets, {sub:9s}: chain mean {base:6.2f}  reccon {ours:6.2f}"
            if a.bootstrap and all((ds, sub) in boots for ds in a.ds):
                k = min(len(boots[(ds, sub)]) for ds in a.ds)
                macro = np.mean([boots[(ds, sub)][:k] for ds in a.ds], axis=0)
                report["mean_auroc"][sub]["bootstrap"] = ci_record(macro)
                line += "   macro " + ci(macro)
            print(line)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "results.json"), "w") as f:
            json.dump(report, f, indent=1)
        with open(os.path.join(a.out, "results.md"), "w") as f:
            f.write(markdown(report))
        print(f"wrote {a.out}/results.json and results.md")


if __name__ == "__main__":
    main()
