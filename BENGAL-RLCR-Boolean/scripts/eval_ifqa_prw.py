"""Statement-level p_rw on the IFQA 387 spread set.

Reports three clean protocols alongside the legacy 35B fallback:
  - eq_fb(w=1): unparsed chains fall back to equal weight w_i = 1.0 (pure model, no 35B)
  - half_fb(w=0.5): unparsed chains fall back to w_i = 0.5 (pure model, no 35B)
  - all3_parsed: subset of statements where all 3 chains parsed (pure model, no fallback)
  - 35b_fb(legacy): unparsed belief keeps that chain's 35B t (`w35`)
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
from datasets import load_from_disk
from sklearn.metrics import roc_auc_score


def auroc(y, p):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    if len(y) < 4 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def gold_of(row):
    return 1.0 if row["root_gold"] in (True, "True", "true", 1, 1.0) else 0.0


def pack(pairs):
    if not pairs:
        return "n=0 AUROC=n/a"
    y, s = zip(*pairs)
    auc = auroc(y, s)
    label = "n/a" if auc is None else f"{100 * auc:.2f}"
    return f"n={len(pairs)} AUROC={label}"


def main():
    store = sys.argv[1]
    ds = load_from_disk(store)
    arms = sorted(c[: -len("-beliefs")] for c in ds.column_names if c.endswith("-beliefs"))
    by_stmt = defaultdict(list)
    for i in range(len(ds)):
        by_stmt[ds[i]["statement"]].append(i)

    chain_mean, rw35 = [], []
    model_35fb = {arm: [] for arm in arms}
    model_eqfb = {arm: [] for arm in arms}
    model_halffb = {arm: [] for arm in arms}
    model_all3 = {arm: [] for arm in arms}
    kept = {arm: 0 for arm in arms}
    for idxs in by_stmt.values():
        row0 = ds[idxs[0]]
        if not row0["spread"]:
            continue
        g = gold_of(row0)
        p = np.array([float(ds[j]["p_true"]) for j in idxs])
        t = np.array([float(ds[j]["w35"]) for j in idxs])
        chain_mean.append((g, float(p.mean())))
        rw35.append((g, float((t * p).sum() / t.sum()) if t.sum() > 0 else float(p.mean())))
        for arm in arms:
            w_35, w_eq, w_half, oks = [], [], [], []
            for j in idxs:
                parsed = ds[j][f"{arm}-belief_parse_adherence"]
                ok = bool(parsed[0] if isinstance(parsed, (list, tuple)) else parsed)
                oks.append(ok)
                if ok:
                    belief = ds[j][f"{arm}-beliefs"]
                    bv = float(belief[0] if isinstance(belief, (list, tuple)) else belief)
                    w_35.append(bv)
                    w_eq.append(bv)
                    w_half.append(bv)
                else:
                    w_35.append(float(ds[j]["w35"]))
                    w_eq.append(1.0)
                    w_half.append(0.5)
                    kept[arm] += 1
            w_35 = np.array(w_35, float)
            w_eq = np.array(w_eq, float)
            w_half = np.array(w_half, float)
            s_35 = float((w_35 * p).sum() / w_35.sum()) if w_35.sum() > 0 else float(p.mean())
            s_eq = float((w_eq * p).sum() / w_eq.sum()) if w_eq.sum() > 0 else float(p.mean())
            s_half = float((w_half * p).sum() / w_half.sum()) if w_half.sum() > 0 else float(p.mean())
            model_35fb[arm].append((g, s_35))
            model_eqfb[arm].append((g, s_eq))
            model_halffb[arm].append((g, s_half))
            if all(oks):
                model_all3[arm].append((g, s_eq))

    print(f"store {store} n_rows={len(ds)} n_stmt={len(by_stmt)} arms={arms}")
    print(f"  chain_mean: {pack(chain_mean)}")
    print(f"  reweight_35b: {pack(rw35)}")
    for arm in arms:
        n_parsed = len(ds) - kept[arm]
        print(
            f"  {arm:6s}: parse={n_parsed}/{len(ds)} ({100*n_parsed/len(ds):5.1f}%) | "
            f"pure_eq_fb(w=1): {pack(model_eqfb[arm])} | "
            f"pure_half_fb(w=.5): {pack(model_halffb[arm])} | "
            f"all3_parsed: {pack(model_all3[arm])} | "
            f"legacy_35b_fb: {pack(model_35fb[arm])} (kept_35b={kept[arm]})"
        )


if __name__ == "__main__":
    main()
