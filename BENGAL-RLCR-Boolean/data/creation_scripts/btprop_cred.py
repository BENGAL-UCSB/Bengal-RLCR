"""Build the RLCR-CRED training set (v3-cred) from 97_cred_context dumps.

Each row is one chain of one statement. The `problem` column is already the
deployment user message:

    STATEMENT: CHAIN X's verdict that R is {true|false} is correct.
    EVIDENCE:
    <stage-5 shared context>
    Report your probability that the statement above is true. ...

`answer` is True iff that chain's verdict matches the statement gold
(p_true >= 0.5). Never emit a column named `source`.

The three rows of one statement stay in the same split. Training is spread
rows plus at most one non-spread judged row per three spread rows.

Usage:
    python data/creation_scripts/btprop_cred.py \\
        --jsonl /data1/songyang/bengal-runs/cred_pool/hover_cred.jsonl \\
               /data1/songyang/bengal-runs/cred_pool/factchd_cred.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys

import datasets

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from system_prompts_boolean import BELIEF_TASK_TEMPLATE_EVIDENCE  # noqa: E402

OUT = os.path.join(_REPO_ROOT, "data", "BTProp", "built", "v3-cred")
IFQA = os.path.join(
    os.path.dirname(_REPO_ROOT), "BTProp", "data", "ifqa.json")
# Fallback if the sibling path is not the live BTProp checkout.
IFQA_ALT = "../BTProp/data/ifqa.json"

# Never emit a column named `source`.
KEEP = [
    "problem", "answer", "statement", "chain", "chain_label",
    "verdict_sentence", "evidence", "p_true", "root_gold",
    "spread", "dataset_name", "n_questions",
]
SPLIT_FRACS = (("train", 0.80), ("validation", 0.10), ("test", 0.10))
NON_SPREAD_RATIO = 3  # at most 1 non-spread row per this many spread rows
SEED = 43


def load_jsonl(paths):
    rows = []
    for path in paths:
        with open(path) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def ifqa_statements():
    path = IFQA if os.path.exists(IFQA) else IFQA_ALT
    data = json.load(open(path))
    return {r["statement"].strip() for r in data}


def group_by_statement(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["statement"], []).append(row)
    return groups


def select_rows(groups, rng):
    """Spread rows always; non-spread judged rows up to 1:NON_SPREAD_RATIO."""
    spread_groups, other_groups = [], []
    for stmt, items in groups.items():
        if any(r["spread"] for r in items):
            spread_groups.append((stmt, items))
        else:
            other_groups.append((stmt, items))
    n_spread_rows = sum(len(items) for _, items in spread_groups)
    cap = n_spread_rows // NON_SPREAD_RATIO
    rng.shuffle(other_groups)
    kept_other, n_other = [], 0
    for stmt, items in other_groups:
        if n_other + len(items) > cap:
            continue
        kept_other.append((stmt, items))
        n_other += len(items)
    return spread_groups + kept_other


def assign_splits(groups, rng):
    """Statement-level split so the three chain rows never cross splits."""
    stmts = [stmt for stmt, _ in groups]
    rng.shuffle(stmts)
    n = len(stmts)
    n_train = int(n * SPLIT_FRACS[0][1])
    n_val = int(n * SPLIT_FRACS[1][1])
    mapping = {}
    for i, stmt in enumerate(stmts):
        if i < n_train:
            mapping[stmt] = "train"
        elif i < n_train + n_val:
            mapping[stmt] = "validation"
        else:
            mapping[stmt] = "test"
    return mapping


def to_example(row):
    return {
        "problem": row["problem"],
        "answer": row["answer"],
        "statement": row["statement"],
        "chain": row["chain"],
        "chain_label": row["chain_label"],
        "verdict_sentence": row["verdict_sentence"],
        "evidence": row["evidence"],
        "p_true": float(row["p_true"]),
        "root_gold": bool(row["root_gold"]),
        "spread": bool(row["spread"]),
        "dataset_name": row.get("dataset") or row.get("dataset_name") or "",
        "n_questions": int(row.get("n_questions") or 0),
    }


def split_summary(split):
    labels = split["answer"]
    n_true = sum(1 for label in labels if label == "True")
    n_spread = sum(1 for flag in split["spread"] if flag)
    return {
        "n": len(labels),
        "n_true": n_true,
        "n_false": len(labels) - n_true,
        "base_rate_true": round(n_true / len(labels), 4) if labels else None,
        "n_spread": n_spread,
        "n_statements": len(set(split["statement"])),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jsonl", nargs="+", required=True)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    rows = load_jsonl(args.jsonl)
    ifqa = ifqa_statements()
    overlap = {r["statement"].strip() for r in rows} & ifqa
    if overlap:
        raise SystemExit(
            f"IFQA overlap: {len(overlap)} statements (e.g. {next(iter(overlap))[:120]!r})")

    for row in rows:
        if row.get("answer") not in ("True", "False"):
            raise SystemExit(f"bad answer {row.get('answer')!r}")
        if "source" in row:
            raise SystemExit("input jsonl has a `source` column")

    rng = random.Random(args.seed)
    groups = select_rows(group_by_statement(rows), rng)
    split_of = assign_splits(groups, rng)

    buckets = {"train": [], "validation": [], "test": []}
    for stmt, items in groups:
        for row in items:
            buckets[split_of[stmt]].append(to_example(row))

    built = {}
    for name, examples in buckets.items():
        if not examples:
            raise SystemExit(f"split {name} is empty")
        ds = datasets.Dataset.from_list(examples)
        drop = [c for c in ds.column_names if c not in KEEP]
        if drop:
            ds = ds.remove_columns(drop)
        extra = [c for c in ds.column_names if c not in KEEP]
        if extra:
            raise SystemExit(f"unexpected columns {extra}")
        if "source" in ds.column_names:
            raise SystemExit("refusing to write a `source` column")
        built[name] = ds
        print(f"  {name}: {split_summary(ds)}")

    out = datasets.DatasetDict(built)
    os.makedirs(args.out, exist_ok=True)
    hf_dict = os.path.join(args.out, "hf_dict")
    hf_files = os.path.join(args.out, "hf_files")
    out.save_to_disk(hf_dict)
    os.makedirs(hf_files, exist_ok=True)
    for name, split in out.items():
        split.to_parquet(os.path.join(hf_files, f"{name}-00000-of-00001.parquet"))

    template_sha = hashlib.sha256(BELIEF_TASK_TEMPLATE_EVIDENCE.encode()).hexdigest()
    manifest = {
        "version": "v3-cred",
        "jsonl": [os.path.abspath(p) for p in args.jsonl],
        "seed": args.seed,
        "non_spread_ratio": NON_SPREAD_RATIO,
        "ifqa_overlap": 0,
        "n_input_rows": len(rows),
        "n_input_statements": len({r["statement"] for r in rows}),
        "belief_task_template_sha256": template_sha,
        "columns": KEEP,
        "splits": {name: split_summary(out[name]) for name in out},
        "example_problem": out["train"][0]["problem"][:500],
        "example_answer": out["train"][0]["answer"],
        "example_verdict_sentence": out["train"][0]["verdict_sentence"],
    }
    with open(os.path.join(args.out, "build_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[btprop_cred] wrote {hf_dict}")
    print(f"[btprop_cred] wrote {hf_files}")
    print(f"[btprop_cred] example verdict: {out['train'][0]['verdict_sentence']}")


if __name__ == "__main__":
    main()
