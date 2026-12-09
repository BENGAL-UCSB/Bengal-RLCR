"""Evaluate a multiple-choice QA run (task qa, e.g. longbench_v2_qa): the three
chains answer each question with a probability per option.

    python eval/qa_eval.py longbench_v2_qa --run runs/myrun [--bootstrap 10000]

Reported, on all questions and on the divergent ones (the chains' chosen options
differ):
  accuracy     of each chain, of the majority vote (ties broken by the mean
               probabilities) and of the mean of the three probability vectors
               (the self-consistency baseline)
  AUROC        hallucination detection: the baseline's confidence in its chosen
               option (its mean probability) as a score of the answer being
               right, with a wrong answer as the positive class
  ReCCon       with --tag's judge (or the run's untagged one): on a judged
               question the probability vectors are averaged with the judge's
               scores w_i as weights, sum_i w_i probs_i / sum_i w_i; elsewhere
               the mean. Accuracy of its argmax and AUROC of its confidence
A question that repeats in the data counts once per record.
"""
import os, sys, json, argparse
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reccon import config, io

VS = ("s1", "s2", "s3")


def load(run, ds, tag=""):
    d = os.path.join(run, ds)
    judged = io.load(io.path(d, "judge", tag), {})
    data = json.load(open(os.path.join(config.REPO, "data", f"{ds}.json")))
    times = Counter(r["statement"].strip() for r in data)
    answer = {r["statement"].strip(): r["answer"] for r in data}
    rows = []
    for t in io.load_chains(d).values():
        s = t["statement"].strip()
        cs = [t["chains"].get(v) or {} for v in VS]
        if s not in answer or not all(c.get("probs") for c in cs):
            continue
        rec = judged.get(t["statement"]) or {}
        w = [float(rec["chains"][v]["t"]) for v in VS] if rec.get("parse_ok") else None
        rows += [(answer[s], [c["probs"] for c in cs], w)] * times[s]
    return rows


def scores(rows):
    gold = np.array([r[0] for r in rows])
    P = np.array([[[p.get(k, 0.0) for k in "ABCD"] for p in r[1]] for r in rows])     # n x 3 x 4
    letters = np.array(list("ABCD"))
    each = letters[P.argmax(2)]                                             # n x 3
    mean = P.mean(1)
    base = letters[mean.argmax(1)]
    vote = []
    for i in range(len(rows)):
        c = Counter(each[i]).most_common()
        top = [k for k, n in c if n == c[0][1]]
        vote.append(top[0] if len(top) == 1 else max(top, key=lambda k: mean[i]["ABCD".index(k)]))
    vote = np.array(vote)
    div = np.array([len(set(e)) > 1 for e in each])
    W = np.array([r[2] if r[2] and sum(r[2]) > 0 else [1.0] * 3 for r in rows])
    rc = (W[:, :, None] * P).sum(1) / W.sum(1)[:, None]
    judged = np.array([bool(r[2]) for r in rows])
    return gold, each, base, vote, mean.max(1), div, letters[rc.argmax(1)], rc.max(1), judged


def auroc(wrong, score):
    return 100 * float(roc_auc_score(wrong, score)) if 0 < wrong.sum() < len(wrong) else float("nan")


def report(gold, each, base, vote, conf, div, rc, rconf, judged, mask):
    out = {"n": int(mask.sum()), "judged": int(judged[mask].sum())}
    for j, v in enumerate(VS):
        out[f"acc {v}"] = 100 * float(np.mean(each[mask, j] == gold[mask]))
    out["acc vote"] = 100 * float(np.mean(vote[mask] == gold[mask]))
    out["acc mean"] = 100 * float(np.mean(base[mask] == gold[mask]))
    wrong = (base[mask] != gold[mask]).astype(int)
    out["AUROC mean"] = auroc(wrong, 1 - conf[mask])
    out["acc reccon"] = 100 * float(np.mean(rc[mask] == gold[mask]))
    out["AUROC reccon"] = auroc((rc[mask] != gold[mask]).astype(int), 1 - rconf[mask])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    rows = load(a.run, a.ds, a.tag)
    sc = scores(rows)
    res = {"all": report(*sc, np.ones(len(rows), bool)), "divergent": report(*sc, sc[5])}
    for name, r in res.items():
        print(f"{a.ds} {name:9s} n={r['n']:4d} judged={r['judged']:4d}  "
              + "  ".join(f"{k} {v:.1f}" for k, v in r.items() if k not in ("n", "judged")))
    json.dump(res, open(os.path.join(a.run, a.ds, f"qa_results{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
