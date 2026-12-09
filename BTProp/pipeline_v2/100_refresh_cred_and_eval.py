"""Offline batch vLLM rescoring of Stage-3 candidate truthfulness using RLCR-QA,
and reconstruction of Stage-5 credibility training/eval datasets (`v5-cred-qa` / `v5-cred-joint-qa`).

Features:
  1. `rescore_verify`: loads `<run>/<ds>/verify.json`, batches every `(question, candidate, evidence)`
     through `vllm.LLM` using the deployment prompt and parser, preserves original
     scores on parse failure, and writes `<out_run>/<ds>/verify.json`.
  2. `build_v5_cred`: uses `97_cred_context.py` over the refreshed `cred_pool` (`hover`, `factchd`)
     to emit aligned Stage-5 rows, keeping the exact `v3-cred` train/validation/test statement split,
     2x FactCHD upsampling, spread-only filtering on train, and 50% parenthetical `p_true` dropout.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import sys

import pyarrow as pa
import pyarrow.parquet as pq

_BTPROP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_PROJECT_ROOT = os.path.abspath(os.path.join(_BTPROP_ROOT, ".."))
_BOOL_ROOT = os.path.join(_PROJECT_ROOT, "BENGAL-RLCR-Boolean")
for _p in (_BTPROP_ROOT, _BOOL_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval.check_functions_boolean import extract_belief_lenient  # noqa: E402
from reccon.answer_scores import usable  # noqa: E402
from reccon.io import atomic_dump  # noqa: E402
from reccon.rlcr_qa_scorer import qa_prompt  # noqa: E402
from src.rlcr_belief import extract_belief  # noqa: E402

BELIEF_RE = re.compile(r"<belief>(.*?)</belief>", re.DOTALL | re.MULTILINE)
BELIEF_AT_END_INSTRUCTION = (
    "Thinking time ended \n\n. My probability that the statement is true, as a "
    "number between 0 and 1, is equal to "
)
PTRUE_PAREN_RE = re.compile(r" \(its truthfulness estimate for R: [0-9.]+\)")

STAGE5_READER_GUIDE = (
    'VERIFICATION RECORD GUIDE:\n'
    '- How to read an answer line: "truthfulness" is the probability that the answer is right. '
    '"supported" or "refuted" means targeted retrieval settled it. "unsettled" means retrieval did not, '
    'and an estimate below 0.5 only says the evidence did not confirm the answer, NOT that the answer is false '
    '(treat unsettled answers as open, never overturned). "given by" names the chains that put the answer '
    'forward, and R itself when R states that answer: a settled verdict on R\'s own answer settles that detail of R.\n'
    '- Settled findings vs side details: Take only SETTLED findings (status confirmed or refuted) about the same '
    'entities, events and attributes R is about; status not_found settles nothing. R is false when a settled '
    'finding contradicts any detail R itself states, however minor. A detail only a chain introduced, one R does '
    'not state, does not decide R even when it is refuted; a chain whose side details were wrong can still be right about R.\n'
    '- Counterfactual claims: If R is a counterfactual ("If A had ..., B would ..."), A is contrary to fact by '
    'design. A finding that A did not happen, that a detail inside the if-clause is off, or that B is not what '
    'actually happened does NOT decide R. R is false only when a settled finding shows that B does not follow '
    'under A, or contradicts a real-world fact B itself relies on.\n'
    '- Decisive premises: Judge the chain by whether the decisive facts its verdict on R actually rests on are '
    'supported or overturned by settled findings, not by whether it agrees with other chains.\n\n'
)


def inject_reader_guide(problem: str) -> str:
    marker = "EVIDENCE:\n"
    if STAGE5_READER_GUIDE in problem:
        return problem
    if marker in problem:
        return problem.replace(marker, marker + STAGE5_READER_GUIDE, 1)
    return STAGE5_READER_GUIDE + problem


def rescore_verify(
    model_path: str,
    src_run_dir: str,
    dst_run_dir: str,
    datasets: list[str],
    tp: int = 1,
    gpu_util: float = 0.80,
    max_tokens: int = 2048,
    prompt_budget: int | None = None,
    recover_belief: bool = False,
    batch_size: int = 0,
    evidence_by_question: dict | None = None,
    evidence_arm: str | None = None,
) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(model=model_path, tensor_parallel_size=tp, gpu_memory_utilization=gpu_util)

    for ds in datasets:
        src_ds = os.path.join(src_run_dir, ds)
        dst_ds = os.path.join(dst_run_dir, ds)
        os.makedirs(dst_ds, exist_ok=True)
        verify_path = os.path.join(src_ds, "verify.json")
        verify = json.load(open(verify_path))

        # Collect unique (q, cand, ev) prompts
        prompt_map: dict[tuple[str, str, str], int] = {}
        prompts: list[dict] = []
        pointers: list[tuple[str, int, int, tuple[str, str, str]]] = []

        for root, rec in verify.items():
            for fi, f in enumerate(rec.get("findings") or []):
                if not usable(f):
                    continue
                q = (f.get("q") or "").strip()
                if not q:
                    continue
                ev = f.get("evidence") or ""
                for ci, cv in enumerate(f.get("candidate_verdicts") or []):
                    cand = str(cv.get("candidate") or "").strip()
                    if not cand:
                        continue
                    if evidence_by_question is not None:
                        ev = evidence_by_question[root][q][evidence_arm]
                    key = (q, cand, ev)
                    if key not in prompt_map:
                        prompt_map[key] = len(prompts)
                        prompts.append({"prompt_token_ids": qa_prompt(tokenizer, q, cand, ev, prompt_budget)})
                    pointers.append((root, fi, ci, key))

        print(f"[rescore_verify] {ds}: {len(pointers)} candidates ({len(prompts)} unique prompts)")
        values = []
        size = batch_size or max(1, len(prompts))
        for start in range(0, len(prompts), size):
            batch = prompts[start:start + size]
            identity = json.dumps((os.path.realpath(model_path), max_tokens, recover_belief, batch))
            digest = hashlib.sha256(identity.encode()).hexdigest()
            cache_path = os.path.join(dst_ds, f"qa_batch_{start}_{digest[:16]}.json")
            if batch_size and os.path.isfile(cache_path):
                with open(cache_path) as handle:
                    cached = json.load(handle)
                if len(cached) != len(batch):
                    raise ValueError(f"Incomplete QA cache: {cache_path}")
                values.extend(cached)
                continue
            outputs = llm.generate(batch, sampling_params=SamplingParams(n=1, temperature=0, max_tokens=max_tokens))
            texts = [o.outputs[0].text for o in outputs]
            if len(texts) != len(batch):
                raise RuntimeError("Missing Stage 3 scores")
            if recover_belief:
                need_idx = [i for i, text in enumerate(texts) if extract_belief(text) is None]
                suffix = tokenizer.encode(BELIEF_AT_END_INSTRUCTION, add_special_tokens=False)
                rec_prompts = [
                    {"prompt_token_ids": batch[i]["prompt_token_ids"]
                     + list(outputs[i].outputs[0].token_ids) + suffix}
                    for i in need_idx
                ]
                if rec_prompts:
                    rec_outs = llm.generate(rec_prompts, sampling_params=SamplingParams(n=1, temperature=0, max_tokens=24))
                    for idx, output in zip(need_idx, rec_outs, strict=True):
                        texts[idx] += f"<belief>{output.outputs[0].text}</belief>"

            scored = []
            for text in texts:
                value = extract_belief(text)
                if value is None and recover_belief:
                    _, value = extract_belief_lenient(text)
                scored.append(float(value) if value is not None and 0 <= value <= 1 else None)
            if batch_size:
                atomic_dump(scored, cache_path)
            values.extend(scored)
        print(f"[rescore_verify] {ds}: parsed {sum(v is not None for v in values)}/{len(values)} unique prompts", flush=True)
        beliefs = {key: values[idx] for key, idx in prompt_map.items()}

        new_verify = copy.deepcopy(verify)
        for root, fi, ci, key in pointers:
            cv = new_verify[root]["findings"][fi]["candidate_verdicts"][ci]
            cv["truthfulness_orig"] = cv.get("truthfulness")
            if beliefs[key] is not None:
                cv["truthfulness"] = beliefs[key]
                cv["truthfulness_src"] = "rlcr_qa_offline"
            else:
                # Keep original 35B score when belief parse fails; never fill 0.5.
                cv["truthfulness_src"] = "orig_fallback"

        for fname in ("chains.json", "layer2.json", "statements.json", "judge.json"):
            s_file = os.path.join(src_ds, fname)
            d_file = os.path.join(dst_ds, fname)
            if os.path.exists(s_file) and not os.path.exists(d_file):
                shutil.copyfile(s_file, d_file)
        out_vf = os.path.join(dst_ds, "verify.json")
        atomic_dump(new_verify, out_vf)
        print(f"[rescore_verify] wrote {out_vf}")


def build_v5_cred(
    refreshed_pool_dirs: list[str],
    v3_cred_dir: str,
    out_hf_dir: str,
    reccon_cfg: str,
    seed: int = 45,
    strip_prob: float = 0.25,
    add_rules: bool = False,
) -> None:
    spec = importlib.util.spec_from_file_location(
        "cred97", os.path.join(_BTPROP_ROOT, "pipeline_v2", "97_cred_context.py")
    )
    cred97 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cred97)

    v3_splits: dict[str, set[str]] = {}
    for sp in ("train", "validation", "test"):
        t = pq.read_table(os.path.join(v3_cred_dir, f"{sp}-00000-of-00001.parquet"))
        v3_splits[sp] = {r["statement"].strip() for r in t.to_pylist()}

    cfg = cred97.config.load(reccon_cfg)
    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}

    for p_idx, pool_dir in enumerate(refreshed_pool_dirs):
        for ds in ("hover", "factchd"):
            task = cred97.config.task_of(cfg, ds)
            _d, chains, vf, l2 = cred97.load_run(pool_dir, ds, "")
            # Group triples per statement so 3 rows of one statement stay together!
            stmt_triples: dict[str, list[dict]] = {}
            for row in cred97.iter_rows(chains, vf, l2, task, 0, ds):
                s = row["statement"].strip()
                if s in v3_splits["validation"]:
                    if p_idx == 0:
                        splits["validation"].append(row)
                elif s in v3_splits["test"]:
                    if p_idx == 0:
                        splits["test"].append(row)
                else:
                    if row["spread"]:
                        stmt_triples.setdefault(s, []).append(row)
            for s, trows in stmt_triples.items():
                splits["train"].extend(trows)

    rng = random.Random(seed)
    hover_train = [r for r in splits["train"] if r["dataset"] == "hover"]
    fact_train = [r for r in splits["train"] if r["dataset"] == "factchd"]
    balanced_train = hover_train + fact_train * 2

    final_train: list[dict] = []
    for r in balanced_train:
        rc = dict(r)
        rc["dataset_name"] = rc.pop("dataset", rc.get("dataset_name", ""))
        if rng.random() < strip_prob:
            rc["problem"] = PTRUE_PAREN_RE.sub("", rc["problem"])
            rc["evidence"] = PTRUE_PAREN_RE.sub("", rc["evidence"])
        if add_rules:
            rc["problem"] = inject_reader_guide(rc["problem"])
            rc["evidence"] = STAGE5_READER_GUIDE + rc["evidence"]
        final_train.append(rc)
    rng.shuffle(final_train)
    splits["train"] = final_train

    for sp in ("validation", "test"):
        normed = []
        for r in splits[sp]:
            rc = dict(r)
            rc["dataset_name"] = rc.pop("dataset", rc.get("dataset_name", ""))
            if add_rules:
                rc["problem"] = inject_reader_guide(rc["problem"])
                rc["evidence"] = STAGE5_READER_GUIDE + rc["evidence"]
            normed.append(rc)
        splits[sp] = normed

    os.makedirs(out_hf_dir, exist_ok=True)
    for sp, rows in splits.items():
        dest = os.path.join(out_hf_dir, f"{sp}-00000-of-00001.parquet")
        pq.write_table(pa.Table.from_pylist(rows), dest)
        print(f"[build_v5_cred] wrote {sp}: n={len(rows)} (pools={len(refreshed_pool_dirs)}, strip_prob={strip_prob}, add_rules={add_rules}) -> {dest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("rescore")
    p1.add_argument("--model", required=True)
    p1.add_argument("--src-run", required=True)
    p1.add_argument("--dst-run", required=True)
    p1.add_argument("--datasets", nargs="+", default=["hover", "factchd"])
    p1.add_argument("--tp", type=int, default=1)
    p1.add_argument("--gpu-util", type=float, default=0.80)
    p1.add_argument("--prompt-budget", type=int)
    p1.add_argument("--batch-size", type=int, default=0)
    p1.add_argument("--evidence-arms", type=Path)
    p1.add_argument("--evidence-arm", choices=("cached", "targeted", "merged"))
    p1.add_argument("--recover-belief", action="store_true", help="Enable the offline continuation protocol")

    p2 = sub.add_parser("build-cred")
    p2.add_argument("--pool", nargs="+", required=True)
    p2.add_argument("--v3-cred", required=True)
    p2.add_argument("--out-hf", required=True)
    p2.add_argument("--strip-prob", type=float, default=0.25)
    p2.add_argument("--add-rules", action="store_true")
    p2.add_argument("--config", default=os.path.join(_BTPROP_ROOT, "configs", "reccon.yaml"))

    args = ap.parse_args()
    if args.cmd == "rescore":
        if args.batch_size < 0:
            ap.error("--batch-size must be nonnegative")
        if bool(args.evidence_arms) != bool(args.evidence_arm):
            ap.error("--evidence-arms and --evidence-arm must be used together")
        evidence = json.loads(args.evidence_arms.read_text()) if args.evidence_arms else None
        rescore_verify(args.model, args.src_run, args.dst_run, args.datasets, tp=args.tp,
                       gpu_util=args.gpu_util, prompt_budget=args.prompt_budget, recover_belief=args.recover_belief,
                       batch_size=args.batch_size, evidence_by_question=evidence, evidence_arm=args.evidence_arm)
    else:
        build_v5_cred(
            args.pool,
            args.v3_cred,
            args.out_hf,
            args.config,
            strip_prob=args.strip_prob,
            add_rules=args.add_rules,
        )


if __name__ == "__main__":
    main()
