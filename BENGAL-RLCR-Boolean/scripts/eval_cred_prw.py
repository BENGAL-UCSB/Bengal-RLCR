"""Statement-level p_rw for every arm in one cred eval store.

p_rw = sum(w_i * p_i) / sum(w_i) over the chains of one statement.
The positive class is the root statement being true.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from datasets import load_from_disk
from sklearn.metrics import roc_auc_score


def auroc(y, p):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    if len(y) < 4 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def main():
    store = sys.argv[1]
    ds = load_from_disk(store)
    arms = sorted(c[: -len("-beliefs")] for c in ds.column_names if c.endswith("-beliefs"))
    by_stmt = defaultdict(list)
    for i in range(len(ds)):
        by_stmt[ds[i]["statement"]].append(i)
    print(f"store {store} n_rows={len(ds)} n_stmt={len(by_stmt)} arms={arms}")
    for arm in arms:
        buckets = {
            "spread": [],
            "spread_hover": [],
            "spread_factchd": [],
        }
        for idxs in by_stmt.values():
            row0 = ds[idxs[0]]
            if not row0["spread"]:
                continue
            gold = 1.0 if row0["root_gold"] in (True, "True", "true", 1, 1.0) else 0.0
            p = np.array([float(ds[j]["p_true"]) for j in idxs])
            w = np.array([float(ds[j][f"{arm}-beliefs"][0]) for j in idxs])
            total = float(w.sum())
            score = float((w * p).sum() / total) if total > 0 else float(p.mean())
            buckets["spread"].append((gold, score))
            key = "spread_hover" if row0["dataset_name"] == "hover" else "spread_factchd"
            buckets[key].append((gold, score))
        parts = []
        for name, pairs in buckets.items():
            if not pairs:
                continue
            y, s = zip(*pairs)
            auc = auroc(y, s)
            label = "n/a" if auc is None else f"{100 * auc:.2f}"
            parts.append(f"{name} n={len(pairs)} AUROC={label}")
        print(f"  {arm}: " + " | ".join(parts))


if __name__ == "__main__":
    main()
