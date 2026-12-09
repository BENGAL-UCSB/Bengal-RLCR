"""Build the RLCR-QA training set (v2-qa) from v1-ctx + multi-query evidence.

Each row keeps the original True/False gold label, but the statement inside
`problem` is the deployment QA wrapper used by ReCCon E1:

    The answer to the question "Is this part of R true: {statement}" is {statement}.

Evidence comes from data/BTProp/built/v2-qa/evidence_cache.json (multi-query
BM25, 6000-char cap). Splits and sizes match v1-ctx (13678 / 1708 / 1708).

Usage:
    python data/creation_scripts/btprop_qa.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import datasets

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from system_prompts_boolean import BELIEF_TASK_TEMPLATE_EVIDENCE  # noqa: E402

V1_CTX = os.path.join(_REPO_ROOT, "data", "BTProp", "built", "v1-ctx", "hf_dict")
OUT = os.path.join(_REPO_ROOT, "data", "BTProp", "built", "v2-qa")
CACHE = os.path.join(OUT, "evidence_cache.json")

R_FACT_QA = (
    'The answer to the question "Is this part of R true: {statement}" is {statement}.'
)

# Never emit a column named `source` — reward_fns forward kwargs and a
# `source` column silently switches accuracy_reward onto the Hotpot branch.
KEEP = [
    "problem", "answer", "statement_source",
    "statement", "domain", "pattern", "source_id",
    "evidence", "wrapped_statement",
]


def wrap_statement(statement: str) -> str:
    return R_FACT_QA.format(statement=statement.strip())


def build_row(example, evidence_map):
    statement = example["statement"]
    if statement not in evidence_map:
        raise KeyError(f"missing evidence for statement: {statement[:120]!r}")
    evidence = evidence_map[statement]
    wrapped = wrap_statement(statement)
    return {
        "problem": BELIEF_TASK_TEMPLATE_EVIDENCE.format(
            statement=wrapped, evidence=evidence),
        "answer": example["answer"],
        "statement_source": example["statement_source"],
        "statement": statement,
        "domain": example.get("domain"),
        "pattern": example.get("pattern"),
        "source_id": example.get("source_id"),
        "evidence": evidence,
        "wrapped_statement": wrapped,
    }


def split_summary(split):
    labels = split["answer"]
    n_true = sum(1 for label in labels if label == "True")
    return {
        "n": len(labels),
        "n_true": n_true,
        "n_false": len(labels) - n_true,
        "base_rate_true": round(n_true / len(labels), 4) if labels else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence_cache", default=CACHE)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    if not os.path.exists(args.evidence_cache):
        raise SystemExit(
            f"missing evidence cache: {args.evidence_cache}\n"
            "Run scripts/rebuild_qa_evidence.py first.")

    with open(args.evidence_cache) as f:
        evidence_map = json.load(f)
    print(f"[btprop_qa] evidence_cache n={len(evidence_map)}")

    src = datasets.load_from_disk(V1_CTX)
    built = {}
    for name in ("train", "validation", "test"):
        missing = [s for s in src[name]["statement"] if s not in evidence_map]
        if missing:
            raise SystemExit(
                f"{name}: {len(missing)} statements missing from evidence cache "
                f"(e.g. {missing[0][:120]!r})")
        split = src[name].map(
            lambda ex: build_row(ex, evidence_map),
            remove_columns=[c for c in src[name].column_names if c not in KEEP],
        )
        # Drop any leftover columns not in KEEP (map may preserve extras).
        drop = [c for c in split.column_names if c not in KEEP]
        if drop:
            split = split.remove_columns(drop)
        built[name] = split
        print(f"  {name}: {split_summary(split)}")

    out = datasets.DatasetDict(built)
    os.makedirs(args.out, exist_ok=True)
    hf_dict = os.path.join(args.out, "hf_dict")
    hf_files = os.path.join(args.out, "hf_files")
    out.save_to_disk(hf_dict)
    os.makedirs(hf_files, exist_ok=True)
    for name, split in out.items():
        split.to_parquet(os.path.join(hf_files, f"{name}-00000-of-00001.parquet"))

    template_sha = hashlib.sha256(BELIEF_TASK_TEMPLATE_EVIDENCE.encode()).hexdigest()
    wrap_sha = hashlib.sha256(R_FACT_QA.encode()).hexdigest()
    manifest = {
        "version": "v2-qa",
        "source": "v1-ctx",
        "with_evidence": True,
        "evidence_cache": os.path.relpath(args.evidence_cache, _REPO_ROOT),
        "evidence_cache_n": len(evidence_map),
        "wrap_template": R_FACT_QA,
        "wrap_template_sha256": wrap_sha,
        "belief_task_template": BELIEF_TASK_TEMPLATE_EVIDENCE,
        "belief_task_template_sha256": template_sha,
        "columns": KEEP,
        "splits": {name: split_summary(out[name]) for name in out},
        "example_problem": out["train"][0]["problem"][:500],
        "example_answer": out["train"][0]["answer"],
        "example_wrapped_statement": out["train"][0]["wrapped_statement"][:200],
    }
    with open(os.path.join(args.out, "build_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[btprop_qa] wrote {hf_dict}")
    print(f"[btprop_qa] wrote {hf_files}")
    print(f"[btprop_qa] example wrapped:\n{out['train'][0]['wrapped_statement'][:200]}")


if __name__ == "__main__":
    main()
