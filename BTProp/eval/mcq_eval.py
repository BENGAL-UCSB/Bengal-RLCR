"""Evaluate a multiple-choice set whose options were verified one by one (task
mcq, e.g. longbench_v2_mcq): every option is a statement with its own p_true,
and a question's answer is its option with the highest score.

    python eval/mcq_eval.py longbench_v2_mcq --run runs/myrun [--tag T] [--bootstrap 2000]

Reported for the baseline (the 3-chain mean of each option) and ReCCon (the
score eval/evaluate.py gives each option), on every question whose four options
were all scored, and on the questions where ReCCon audited at least one option:
  accuracy       the highest-scored option is the correct one
  AUROC within   per question, the share of its wrong options scored below the
                 correct one (a tie counts half), averaged over questions: options
                 are only compared with the options of their own question
  AUROC pooled   all options of all questions ranked together (it also compares
                 options across questions, so it mixes in how scores compare
                 from one question to another)
A paired bootstrap over questions gives the 95% intervals of the accuracy and
AUROC-within gains.
"""
import os, sys, json, argparse
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reccon import config, io
import importlib.util
_spec = importlib.util.spec_from_file_location("evaluate", os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate.py"))
ev = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ev)


def option_scores(run, ds, tag, cfg):
    """statement -> (baseline score, ReCCon score, audited) for every scored option."""
    D = os.path.join(run, ds)
    task = config.task_of(cfg, ds)
    g, mean, rw, rc, sp, aud, nj, nm = ev.estimates(D, tag, cfg["spread"], cfg["eval"]["mix"],
                                                    task in cfg["verify"]["r_candidates"], cfg["eval"]["r_source"],
                                                    task not in cfg["verify"].get("spread_only_tasks", []))
    keep = {r["statement"].strip() for r in io.load(io.path(D, "statements"))}
    tr = [t for t in io.load_chains(D).values() if t["statement"].strip() in keep and t.get("gold") is not None
          and all((t["chains"].get(v) or {}).get("p_true") is not None for v in ev.VS)]
    # estimates() repeats a statement that occurs several times in the data; undo that
    data = json.load(open(os.path.join(config.REPO, "data", f"{ds}.json")))
    times = {}
    for r in data:
        times[r["statement"].strip()] = times.get(r["statement"].strip(), 0) + 1
    out, i = {}, 0
    for t in tr:
        s = t["statement"].strip()
        out[s] = (float(mean[i]), float(rc[i]), bool(aud[i]))
        i += times.get(s, 1)
    return out, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = config.load(a.config) if a.config else config.load()
    sc, data = option_scores(a.run, a.ds, a.tag, cfg)
    qs = defaultdict(dict)
    for r in data:
        s = r["statement"].strip()
        if s in sc:
            qs[r["qid"]][r["choice"]] = (r["gold"], *sc[s])
    full = {q: o for q, o in qs.items() if len(o) == 4}
    def within(o, k):
        """The share of the question's wrong options scored below its correct one."""
        c = [v[k] for v in o.values() if v[0]][0]
        return float(np.mean([1.0 if c > v[k] else 0.5 if c == v[k] else 0.0 for v in o.values() if not v[0]]))
    rows = []
    for q, o in full.items():
        gold = [c for c, v in o.items() if v[0]][0]
        b = max(o, key=lambda c: o[c][1]); m = max(o, key=lambda c: o[c][2])
        rows.append((b == gold, m == gold, any(v[3] for v in o.values()), q, within(o, 1), within(o, 2)))
    res = {}
    for name, sel in [("all", lambda r: True), ("audited", lambda r: r[2])]:
        R = [r for r in rows if sel(r)]
        if not R:
            continue
        b = np.array([r[0] for r in R], float); m = np.array([r[1] for r in R], float)
        wb = np.array([r[4] for r in R]); wm = np.array([r[5] for r in R])
        rng = np.random.default_rng(0)
        idx = [rng.integers(0, len(R), len(R)) for _ in range(a.bootstrap)]
        ci = lambda d: [float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        opts = [(v[0], v[1], v[2]) for q in (r[3] for r in R) for v in full[q].values()]
        y = np.array([o[0] for o in opts]); pb = np.array([o[1] for o in opts]); pm = np.array([o[2] for o in opts])
        res[name] = {"questions": len(R), "acc baseline": 100 * b.mean(), "acc reccon": 100 * m.mean(),
                     "acc delta": ci([100 * (m[i].mean() - b[i].mean()) for i in idx]),
                     "AUROC within baseline": 100 * wb.mean(), "AUROC within reccon": 100 * wm.mean(),
                     "AUROC within delta": ci([100 * (wm[i].mean() - wb[i].mean()) for i in idx]),
                     "AUROC pooled baseline": 100 * roc_auc_score(y, pb), "AUROC pooled reccon": 100 * roc_auc_score(y, pm)}
        x = res[name]
        print(f"{a.ds} {name:8s} questions={x['questions']:4d}  acc {x['acc baseline']:.1f} -> {x['acc reccon']:.1f} "
              f"(delta {x['acc delta'][0]:+.1f} [{x['acc delta'][1]:+.1f}, {x['acc delta'][2]:+.1f}])  "
              f"AUROC within {x['AUROC within baseline']:.1f} -> {x['AUROC within reccon']:.1f} "
              f"(delta {x['AUROC within delta'][0]:+.1f} [{x['AUROC within delta'][1]:+.1f}, {x['AUROC within delta'][2]:+.1f}])  "
              f"pooled {x['AUROC pooled baseline']:.1f} -> {x['AUROC pooled reccon']:.1f}")
    print(f"{len(qs) - len(full)} questions skipped (not all four options scored)")
    json.dump(res, open(os.path.join(a.run, a.ds, f"mcq_results{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
