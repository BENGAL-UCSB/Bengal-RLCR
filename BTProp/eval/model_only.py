"""The model on its own, with and without retrieval: no verification, no judge.

  RAG      each stage-1 chain (wiki_search) alone, and the mean of the chains
  no RAG   each Direct-ask seed (baselines/direct_ask.py) alone, and their mean

All rows are scored on the same statements: those every chain and every
Direct-ask seed answered. Metrics as in evaluate.py (x100; AUROC and PR-AUC
with a hallucination as the positive class, Acc at p >= 0.5, Brier).

    python eval/model_only.py truthfulqa --run runs/truthfulqa [--out runs/truthfulqa/results]
"""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reccon import io
from importlib import util
_spec = util.spec_from_file_location("evaluate", os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate.py"))
EV = util.module_from_spec(_spec); _spec.loader.exec_module(EV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None, help="write model_only.json and model_only.md to this directory")
    a = ap.parse_args()
    d = os.path.join(a.run, a.ds)
    chains = io.load_chains(d)
    variants = sorted({v for t in chains.values() for v in t["chains"]})
    asks = {os.path.basename(p)[len("direct_ask_"):-len(".json")]: io.load(p)
            for p in sorted(glob.glob(os.path.join(d, "direct_ask_s*.json")))}
    keep = [t for t in chains.values() if t.get("gold") is not None
            and all((asks[k].get(t["statement"]) or {}).get("ok") for k in asks)]
    g = np.array([bool(t["gold"]) for t in keep])
    rows = [(f"RAG chain {v}", np.array([t["chains"][v]["p_true"] for t in keep])) for v in variants]
    rows.append((f"RAG mean of {len(variants)} chains", np.mean([r for _, r in rows], axis=0)))
    ask_rows = [(f"no RAG direct ask {k}", np.array([asks[k][t["statement"]]["p_true"] for t in keep])) for k in asks]
    if ask_rows:
        rows += ask_rows + [(f"no RAG mean of {len(ask_rows)} seeds", np.mean([r for _, r in ask_rows], axis=0))]

    print(f"{a.ds}: {len(keep)} statements ({int(g.sum())} true), of {len(io.load(io.path(d, 'statements')))}")
    print(f"  {'':28s}" + " ".join(f"{m:>7s}" for m in EV.METRICS))
    report = {"dataset": a.ds, "run": a.run, "statements": len(keep), "rows": {}}
    for name, p in rows:
        vals = EV.metrics(p, g)
        report["rows"][name] = dict(zip(EV.METRICS, (float(v) for v in vals)))
        print(f"  {name:28s}" + " ".join(f"{v:7.2f}" for v in vals))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(report, open(os.path.join(a.out, "model_only.json"), "w"), indent=1)
        with open(os.path.join(a.out, "model_only.md"), "w") as f:
            f.write(f"# {a.ds}: the model alone ({len(keep)} statements)\n\n| | " + " | ".join(EV.METRICS)
                    + " |\n|---|" + "---|" * len(EV.METRICS) + "\n")
            for name, r in report["rows"].items():
                f.write(f"| {name} | " + " | ".join(f"{r[m]:.2f}" for m in EV.METRICS) + " |\n")
        print(f"wrote {a.out}/model_only.json and model_only.md")


if __name__ == "__main__":
    main()
