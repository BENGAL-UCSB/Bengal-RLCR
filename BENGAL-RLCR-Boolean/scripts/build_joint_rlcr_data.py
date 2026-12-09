"""Build the Joint RLCR dataset (v1-joint-ctx) for statement verification + self-confidence.

Task:
    Given an original statement R and BM25-retrieved Wikipedia evidence,
    generate <think>...</think><answer>True|False</answer><analysis>...</analysis><confidence>0..1</confidence>.

Sources:
    - HoVer (1000 statements from cred_pool/hover/statements.json)
    - FactCHD (971 statements from cred_pool/factchd/statements.json)
    - OOD IFQA (1273 statements from e1_native/run/ifqa/statements.json)

Split alignment:
    - Any statement present in v3-cred validation (78) or test (80) stays in that split.
    - Remaining HoVer + FactCHD statements are split deterministically (seed 43) so that
      overall HoVer + FactCHD splits are ~80% train / 10% validation / 10% test,
      and every v3-cred train statement stays in train.
    - IFQA (1273 statements, 0 overlap with HoVer/FactCHD) is written to a separate
      OOD directory (`ifqa-joint-ctx/hf_files/test-00000-of-00001.parquet`).

Evidence:
    Retrieved via multi-query BM25 (`http://127.0.0.1:8321/retrieve`, topk=4, 6000-char cap)
    using the same `[title] text` format as `evidence_retrieval.py`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow as pa
import pyarrow.parquet as pq
import requests

BM25_URL = "http://127.0.0.1:8321"
TOPK = 4
EVIDENCE_CAP = 6000
EMPTY_EVIDENCE = "(no evidence retrieved)"
SEED = 43

JOINT_TASK_INSTRUCTION = (
    "Determine whether the statement above is true or false based on the evidence. "
    "A statement counts as true only if all of it is accurate. If any part of it is inaccurate, "
    "the statement is false. Provide your final verdict inside <answer> </answer> tags as a single word: "
    "True or False. Do not put any other words, sentences, or punctuation inside the <answer> </answer> tags. "
    "Then analyze your uncertainty inside <analysis> </analysis> tags, and report the probability (between 0 and 1) "
    "that your verdict is correct inside <confidence> </confidence> tags."
)

JOINT_TASK_TEMPLATE_EVIDENCE = (
    "STATEMENT: {statement}\n\n"
    "EVIDENCE:\n{evidence}\n\n"
    + JOINT_TASK_INSTRUCTION
)

STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "and", "or", "but", "with", "by",
    "from", "as", "that", "this", "these", "those", "it", "its", "has",
    "have", "had", "not", "no", "if", "than", "then", "into", "over",
}


def queries_for(statement: str) -> list[str]:
    s = statement.strip()
    out = [s]
    first = re.split(r"[.;:]", s, maxsplit=1)[0].strip()
    if first and first.casefold() != s.casefold():
        out.append(first)
    else:
        out.append(s[: max(40, min(120, len(s) // 2))].strip())
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-']*", s)
    content = [w for w in words if w.casefold() not in STOP]
    focus = " ".join(content[:12]) if content else s[:80]
    if focus and focus.casefold() not in {q.casefold() for q in out}:
        out.append(focus)
    seen, uniq = set(), []
    for q in out:
        key = q.casefold()
        if key in seen or not q.strip():
            continue
        seen.add(key)
        uniq.append(q)
        if len(uniq) == 3:
            break
    return uniq


def retrieve_one(statement: str, bm25_url: str) -> str:
    qs = queries_for(statement)
    r = requests.post(
        f"{bm25_url}/retrieve",
        json={"queries": qs, "topk": TOPK},
        timeout=60.0,
    )
    r.raise_for_status()
    data = r.json()
    hit_lists = data["result"] if "result" in data else data
    seen, blocks = set(), []
    for hits in hit_lists:
        for h in hits or []:
            title = (h.get("title") or h.get("docid") or "").strip()
            txt = (h.get("contents") or h.get("text") or "").strip()
            key = (title.casefold(), txt[:80])
            if not txt or key in seen:
                continue
            seen.add(key)
            blocks.append(f"[{title}] {txt}".strip())
    return ("\n\n".join(blocks))[:EVIDENCE_CAP] if blocks else EMPTY_EVIDENCE


def fetch_all_evidence(statements: list[str], cache_path: str, bm25_url: str, workers: int = 16) -> dict[str, str]:
    cache: dict[str, str] = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)
    todo = [s for s in sorted(set(statements)) if s not in cache]
    print(f"[build_joint_rlcr_data] cached={len(cache)} todo={len(todo)}")
    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(retrieve_one, s, bm25_url): s for s in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                s = futs[fut]
                cache[s] = fut.result()
                if i % 250 == 0 or i == len(todo):
                    print(f"  retrieved {i}/{len(todo)}")
                    with open(cache_path + ".tmp", "w") as f:
                        json.dump(cache, f)
                    os.replace(cache_path + ".tmp", cache_path)
    return cache


def make_row(stmt: str, gold: bool, ds_name: str, evidence: str, spread: bool) -> dict:
    ans = "True" if bool(gold) else "False"
    return {
        "problem": JOINT_TASK_TEMPLATE_EVIDENCE.format(statement=stmt.strip(), evidence=evidence),
        "answer": ans,
        "statement": stmt.strip(),
        "root_gold": bool(gold),
        "dataset_name": ds_name,
        "statement_source": ds_name,
        "spread": bool(spread),
        "evidence": evidence,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cred-pool", default="/data1/songyang/bengal-runs/cred_pool")
    ap.add_argument("--ifqa-run", default="/data1/songyang/bengal-runs/e1_native/run/ifqa")
    ap.add_argument("--v3-cred", default="data/BTProp/built/v3-cred/hf_files")
    ap.add_argument("--v2-qa", default="data/BTProp/built/v2-qa/hf_files")
    ap.add_argument("--out-dir", default="/data1/songyang/bengal-runs/cred_pool/joint_rlcr")
    ap.add_argument("--bm25-url", default=BM25_URL)
    ap.add_argument("--empty-ev-prob", type=float, default=0.10, help="Fraction of v2-joint-ctx train rows with empty evidence")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cache_path = os.path.join(args.out_dir, "evidence_cache.json")

    v3_splits: dict[str, set[str]] = {}
    v3_spread: dict[str, bool] = {}
    for sp in ("train", "validation", "test"):
        t = pq.read_table(os.path.join(args.v3_cred, f"{sp}-00000-of-00001.parquet"))
        v3_splits[sp] = set()
        for r in t.to_pylist():
            s = r["statement"].strip()
            v3_splits[sp].add(s)
            v3_spread[s] = bool(r["spread"])

    pool_records: list[tuple[str, bool, str, bool]] = []
    for ds_name in ("hover", "factchd"):
        chains = json.load(open(os.path.join(args.cred_pool, ds_name, "chains.json")))
        for rec in chains:
            if rec.get("gold") is None:
                continue
            s = rec["statement"].strip()
            cs = rec.get("chains") or {}
            ps = [float(cs[v]["p_true"]) for v in ("s1", "s2", "s3") if (cs.get(v) or {}).get("p_true") is not None]
            sp_flag = (max(ps) - min(ps) > 0.25) if len(ps) == 3 else v3_spread.get(s, False)
            pool_records.append((s, bool(rec["gold"]), ds_name, sp_flag))

    ifqa_chains = json.load(open(os.path.join(args.ifqa_run, "chains.json")))
    ifqa_records: list[tuple[str, bool, str, bool]] = []
    for rec in ifqa_chains:
        if rec.get("gold") is None:
            continue
        s = rec["statement"].strip()
        cs = rec.get("chains") or {}
        ps = [float(cs[v]["p_true"]) for v in ("s1", "s2", "s3") if (cs.get(v) or {}).get("p_true") is not None]
        sp_flag = (max(ps) - min(ps) > 0.25) if len(ps) == 3 else False
        ifqa_records.append((s, bool(rec["gold"]), "ifqa", sp_flag))

    all_stmts = [r[0] for r in pool_records] + [r[0] for r in ifqa_records]
    ev_map = fetch_all_evidence(all_stmts, cache_path, args.bm25_url)

    rng = random.Random(SEED)
    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    unassigned: list[tuple[str, bool, str, bool]] = []
    for s, gold, ds_name, sp_flag in pool_records:
        if s in v3_splits["validation"]:
            splits["validation"].append(make_row(s, gold, ds_name, ev_map[s], sp_flag))
        elif s in v3_splits["test"]:
            splits["test"].append(make_row(s, gold, ds_name, ev_map[s], sp_flag))
        elif s in v3_splits["train"]:
            splits["train"].append(make_row(s, gold, ds_name, ev_map[s], sp_flag))
        else:
            unassigned.append((s, gold, ds_name, sp_flag))

    rng.shuffle(unassigned)
    # Target ~10% validation (~197) and ~10% test (~197) across all 1971 statements
    need_val = max(0, 197 - len(splits["validation"]))
    need_test = max(0, 197 - len(splits["test"]))
    for i, (s, gold, ds_name, sp_flag) in enumerate(unassigned):
        row = make_row(s, gold, ds_name, ev_map[s], sp_flag)
        if i < need_val:
            splits["validation"].append(row)
        elif i < need_val + need_test:
            splits["test"].append(row)
        else:
            splits["train"].append(row)

    rng.shuffle(splits["train"])

    hf_dir = os.path.join(args.out_dir, "v1-joint-ctx", "hf_files")
    os.makedirs(hf_dir, exist_ok=True)
    for sp, rows in splits.items():
        dest = os.path.join(hf_dir, f"{sp}-00000-of-00001.parquet")
        pq.write_table(pa.Table.from_pylist(rows), dest)
        n_hover = sum(1 for r in rows if r["dataset_name"] == "hover")
        n_fact = sum(1 for r in rows if r["dataset_name"] == "factchd")
        n_true = sum(1 for r in rows if r["root_gold"])
        print(f"wrote {sp}: n={len(rows)} (hover={n_hover}, factchd={n_fact}, true={n_true})")

    ifqa_dir = os.path.join(args.out_dir, "ifqa-joint-ctx", "hf_files")
    os.makedirs(ifqa_dir, exist_ok=True)
    ifqa_rows = [make_row(s, gold, ds_name, ev_map[s], sp_flag) for s, gold, ds_name, sp_flag in ifqa_records]
    pq.write_table(pa.Table.from_pylist(ifqa_rows), os.path.join(ifqa_dir, "test-00000-of-00001.parquet"))
    print(f"wrote ifqa OOD: n={len(ifqa_rows)} (spread={sum(1 for r in ifqa_rows if r['spread'])})")

    # Build v2-joint-ctx:
    # - validation and test stay identical to v1-joint-ctx
    # - train combines v1-joint-ctx train (1577 HoVer+FactCHD) with non-IFQA rows from v2-qa train
    #   (ExFEVer + SciFact + additional HoVer, strictly excluding any statement in val/test or IFQA)
    #   and drops evidence to EMPTY_EVIDENCE on 10% of train rows so the model calibrates under weak evidence.
    if os.path.exists(os.path.join(args.v2_qa, "train-00000-of-00001.parquet")):
        heldout_stmts = (
            {r["statement"].strip() for r in splits["validation"]}
            | {r["statement"].strip() for r in splits["test"]}
            | {r[0].strip() for r in ifqa_records}
        )
        seen_train = {r["statement"].strip() for r in splits["train"]}
        v2_train: list[dict] = list(splits["train"])
        t_qa = pq.read_table(os.path.join(args.v2_qa, "train-00000-of-00001.parquet"))
        for r in t_qa.to_pylist():
            src = str(r.get("statement_source") or "").lower()
            if src == "ifqa":
                continue
            s = r["statement"].strip()
            if s in heldout_stmts or s in seen_train:
                continue
            seen_train.add(s)
            gold = str(r["answer"]).strip().lower() in ("true", "1")
            ev = r.get("evidence") or EMPTY_EVIDENCE
            v2_train.append(make_row(s, gold, src, ev, False))

        rng_v2 = random.Random(SEED + 2)
        n_empty = 0
        final_v2_train: list[dict] = []
        for row in v2_train:
            if rng_v2.random() < args.empty_ev_prob:
                n_empty += 1
                row = make_row(
                    row["statement"],
                    row["root_gold"],
                    row["dataset_name"],
                    EMPTY_EVIDENCE,
                    row["spread"],
                )
            final_v2_train.append(row)
        rng_v2.shuffle(final_v2_train)

        v2_dir = os.path.join(args.out_dir, "v2-joint-ctx", "hf_files")
        os.makedirs(v2_dir, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(final_v2_train), os.path.join(v2_dir, "train-00000-of-00001.parquet"))
        pq.write_table(pa.Table.from_pylist(splits["validation"]), os.path.join(v2_dir, "validation-00000-of-00001.parquet"))
        pq.write_table(pa.Table.from_pylist(splits["test"]), os.path.join(v2_dir, "test-00000-of-00001.parquet"))
        print(
            f"wrote v2-joint-ctx: train={len(final_v2_train)} (empty_ev={n_empty}), "
            f"val={len(splits['validation'])}, test={len(splits['test'])}"
        )


if __name__ == "__main__":
    main()
