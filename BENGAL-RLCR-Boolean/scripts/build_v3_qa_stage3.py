"""Build the Stage-3 aligned RLCR-QA dataset (v3-qa).

Improvements over v2-qa:
  1. Strictly filters out all IFQA rows from train/validation/test so IFQA remains 100% OOD,
     and excludes any HoVer/FactCHD statement that sits in v3-cred / v1-joint-ctx validation or test.
  2. Adds real Stage-3 `(question, candidate, evidence)` rows extracted from `cred_pool`
     (HoVer + FactCHD `verify.json`) for train-split roots:
       - `from_R` atomic facts on gold=True roots where 35B verdict == 'supported' -> True
       - any candidate where 35B verdict == 'refuted' -> False
       - non-from_R candidates where 35B verdict == 'supported' and truthfulness >= 0.90 -> True
  3. Never emits a column named `source` (which would trigger the HotpotQA branch in reward_fns).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

import pyarrow as pa
import pyarrow.parquet as pq

SEED = 43
EVIDENCE_CAP = 6000
EMPTY_EVIDENCE = "(no evidence retrieved)"

BELIEF_TASK_TEMPLATE_EVIDENCE = (
    "STATEMENT: {statement}\n\n"
    "EVIDENCE:\n{evidence}\n\n"
    "Report your probability that the statement above is true. A statement counts as true only if all of it is "
    "accurate. If any part of it is inaccurate, the statement is false. Respond with a single number between 0 and 1 "
    "inside the <belief> </belief> tags. Do not put any other words, sentences or reasoning inside the <belief> </belief> tags."
)


def evidence_to_train_format(raw: str) -> str:
    txt = (raw or "").strip()
    if not txt:
        return EMPTY_EVIDENCE
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt[:EVIDENCE_CAP]


def wrap_qa(question: str, candidate: str) -> str:
    return f'The answer to the question "{question.strip()}" is {candidate.strip()}.'


def make_row(
    statement: str,
    wrapped: str,
    evidence: str,
    gold: bool,
    src_name: str,
    domain: str = "wikipedia",
    pattern: str = "stage3_qa",
    source_id: str = "",
) -> dict:
    ans = "True" if bool(gold) else "False"
    return {
        "problem": BELIEF_TASK_TEMPLATE_EVIDENCE.format(statement=wrapped, evidence=evidence),
        "answer": ans,
        "statement_source": src_name,
        "statement": statement,
        "domain": domain,
        "pattern": pattern,
        "source_id": source_id,
        "evidence": evidence,
        "wrapped_statement": wrapped,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-qa", default="data/BTProp/built/v2-qa/hf_files")
    ap.add_argument("--v1-joint", default="/data1/songyang/bengal-runs/cred_pool/joint_rlcr/v1-joint-ctx/hf_files")
    ap.add_argument("--cred-pool", default="/data1/songyang/bengal-runs/cred_pool")
    ap.add_argument("--out-dir", default="/data1/songyang/bengal-runs/cred_pool/v3-qa/hf_files")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    heldout_roots: set[str] = set()
    for sp in ("validation", "test"):
        p = os.path.join(args.v1_joint, f"{sp}-00000-of-00001.parquet")
        if os.path.exists(p):
            t = pq.read_table(p)
            for r in t.to_pylist():
                heldout_roots.add(r["statement"].strip())

    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for sp in ("train", "validation", "test"):
        t = pq.read_table(os.path.join(args.v2_qa, f"{sp}-00000-of-00001.parquet"))
        for r in t.to_pylist():
            src = str(r.get("statement_source") or "").lower()
            if src == "ifqa":
                continue
            s = r["statement"].strip()
            if sp == "train" and s in heldout_roots:
                continue
            splits[sp].append(
                {
                    "problem": r["problem"],
                    "answer": r["answer"],
                    "statement_source": src,
                    "statement": s,
                    "domain": str(r.get("domain") or ""),
                    "pattern": str(r.get("pattern") or ""),
                    "source_id": str(r.get("source_id") or ""),
                    "evidence": r.get("evidence") or EMPTY_EVIDENCE,
                    "wrapped_statement": r["wrapped_statement"],
                }
            )

    # Extract real Stage-3 (question, candidate, evidence) rows from cred_pool train statements
    s3_pos: list[dict] = []
    s3_neg: list[dict] = []
    seen_wrapped = {r["wrapped_statement"] for r in splits["train"]}

    for ds_name in ("hover", "factchd"):
        chains = {
            r["statement"].strip(): bool(r["gold"])
            for r in json.load(open(os.path.join(args.cred_pool, ds_name, "chains.json")))
            if r.get("gold") is not None
        }
        vf = json.load(open(os.path.join(args.cred_pool, ds_name, "verify.json")))
        for root, rec in vf.items():
            root_s = root.strip()
            if root_s in heldout_roots or root_s not in chains:
                continue
            root_gold = chains[root_s]
            for fi, f in enumerate(rec.get("findings") or []):
                q = (f.get("q") or "").strip()
                if not q:
                    continue
                ev = evidence_to_train_format(f.get("evidence") or "")
                for ci, cv in enumerate(f.get("candidate_verdicts") or []):
                    cand = str(cv.get("candidate") or "").strip()
                    if not cand:
                        continue
                    verdict = cv.get("verdict")
                    truth_val = cv.get("truthfulness")
                    t_float = float(truth_val) if truth_val is not None else 0.5
                    from_r = bool(cv.get("from_R"))
                    wrapped = wrap_qa(q, cand)
                    if wrapped in seen_wrapped:
                        continue

                    label: bool | None = None
                    if verdict == "refuted" and t_float <= 0.15:
                        label = False
                    elif not root_gold and from_r and verdict == "unsettled" and t_float <= 0.25:
                        label = False
                    elif root_gold and from_r and verdict == "supported" and t_float >= 0.80:
                        label = True
                    elif verdict == "supported" and t_float >= 0.90:
                        label = True

                    if label is None:
                        continue
                    seen_wrapped.add(wrapped)
                    row = make_row(
                        statement=cand,
                        wrapped=wrapped,
                        evidence=ev,
                        gold=label,
                        src_name=f"{ds_name}_stage3",
                        domain=ds_name,
                        pattern="stage3_verify",
                        source_id=f"{ds_name}::{fi}::{ci}",
                    )
                    if label:
                        s3_pos.append(row)
                    else:
                        s3_neg.append(row)

    rng = random.Random(SEED)
    rng.shuffle(s3_pos)
    rng.shuffle(s3_neg)
    # Balance Stage-3 positive and negative additions and upsample 2x so Stage-3 format is well-represented
    n_pair = min(len(s3_pos), len(s3_neg))
    s3_balanced = (s3_pos[:n_pair] + s3_neg[:n_pair]) * 2
    splits["train"].extend(s3_balanced)
    rng.shuffle(splits["train"])

    for sp, rows in splits.items():
        dest = os.path.join(args.out_dir, f"{sp}-00000-of-00001.parquet")
        pq.write_table(pa.Table.from_pylist(rows), dest)
        n_true = sum(1 for r in rows if r["answer"] == "True")
        print(
            f"wrote v3-qa {sp}: n={len(rows)} (true={n_true}, false={len(rows)-n_true}, "
            f"s3_added={len(s3_balanced) if sp=='train' else 0})"
        )


if __name__ == "__main__":
    main()
