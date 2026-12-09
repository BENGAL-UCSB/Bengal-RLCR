"""Evaluate Joint RLCR outputs (Verdict Accuracy + Self-Confidence Calibration).

Reads an evaluation.py store (which contains `<arm>-output_0`, `<arm>-evals`,
`<arm>-confidence_levels`, `<arm>-conf_format_adherence`) and reports:
  - Overall and per-slice (hover, factchd, ifqa, spread) metrics:
    * Verdict Accuracy: E[1(a_i == G)]
    * Self-Confidence Brier: E[(q_i - c_i)^2]
    * Self-Confidence ECE
    * Confidence AUROC (ranking c_i by q_i)
    * Format adherence rate (both <answer> and <confidence> parsed)
    * Derived Statement Truth Probability p_true = q_i if a_i==True else (1 - q_i),
      and its Statement Truth AUROC against G.
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from datasets import load_from_disk
from eval.eval_utils import get_ece
from sklearn.metrics import roc_auc_score

ANS_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.MULTILINE)


def safe_auc(y: np.ndarray, s: np.ndarray) -> str:
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    if len(y) < 4 or len(np.unique(y)) < 2:
        return "n/a"
    return f"{100 * float(roc_auc_score(y, s)):.2f}"


def parse_verdict(text: str) -> bool | None:
    m = ANS_RE.findall(text or "")
    if not m:
        return None
    tok = m[-1].strip().lower().strip(".,:;!\"'")
    if tok == "true":
        return True
    if tok == "false":
        return False
    return None


def summarize_slice(name: str, c: np.ndarray, q: np.ndarray, fmt: np.ndarray, g: np.ndarray, p_stmt: np.ndarray) -> str:
    acc = 100 * float(np.mean(c))
    brier = 100 * float(np.mean((q - c) ** 2))
    ece = 100 * float(get_ece(c, q))
    c_auc = safe_auc(c, q)
    s_auc = safe_auc(g, p_stmt)
    f_rate = 100 * float(np.mean(fmt))
    return (
        f"{name} (n={len(c)}): Acc={acc:.2f} | ConfBrier={brier:.2f} | "
        f"ConfECE={ece:.2f} | ConfAUROC={c_auc} | StmtAUROC={s_auc} | Parse={f_rate:.1f}%"
    )


def main() -> None:
    store = sys.argv[1]
    ds = load_from_disk(store)
    arms = sorted(c[: -len("-evals")] for c in ds.column_names if c.endswith("-evals"))
    print(f"=== Joint RLCR store: {store} (n={len(ds)}) arms={arms} ===")
    g = np.array([1 if r in (True, "True", "true", 1, 1.0) else 0 for r in ds["root_gold"]], int)
    ds_names = np.array(ds["dataset_name"])
    spreads = np.array([bool(x) for x in ds["spread"]], bool)

    for arm in arms:
        c = np.array([int(x[0]) for x in ds[f"{arm}-evals"]], float)
        q = np.array([float(x[0]) for x in ds[f"{arm}-confidence_levels"]], float)
        conf_ok = np.array([int(x[0]) for x in ds[f"{arm}-conf_format_adherence"]], int)
        outputs = [x for x in ds[f"{arm}-output_0"]]
        verdicts = [parse_verdict(txt) for txt in outputs]
        both_ok = np.array([1 if (v is not None and cf == 1) else 0 for v, cf in zip(verdicts, conf_ok)], float)
        p_stmt = np.array(
            [
                qi if v is True else ((1.0 - qi) if v is False else 0.5)
                for v, qi in zip(verdicts, q)
            ],
            float,
        )
        print(f"  [{arm}]")
        print("    " + summarize_slice("all", c, q, both_ok, g, p_stmt))
        for sub in sorted(set(ds_names)):
            mask = ds_names == sub
            if mask.sum() > 0:
                print("    " + summarize_slice(f"ds={sub}", c[mask], q[mask], both_ok[mask], g[mask], p_stmt[mask]))
        if spreads.any() and (~spreads).any():
            print("    " + summarize_slice("spread", c[spreads], q[spreads], both_ok[spreads], g[spreads], p_stmt[spreads]))


if __name__ == "__main__":
    main()
