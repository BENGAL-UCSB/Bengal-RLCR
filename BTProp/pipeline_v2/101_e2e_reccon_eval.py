"""End-to-end evaluation of the 3-stage RLCR replacement on ReCCon IFQA & held-out splits.

Supports evaluating:
  1. Stage-1 replacement (`RLCR-Joint` 3-chain sampling vs original 35B/20B chains):
     - Full-set & divergent-set `chain_mean` AUROC, PR-AUC, Acc, Brier
  2. Stage-3 replacement (`RLCR-QA` candidate truthfulness on contradiction roots):
     - 194 IFQA contradiction roots `min(from_R)` AUROC & fused score
  3. Stage-5 replacement (`RLCR-CRED` chain weights `w_i` on divergent statements):
     - Evaluates CRED checkpoints using `belief_at_end` and optional native fallback on the
       refreshed Stage-5 context (`verify_rlcr.json` + either original chains
       or Joint 3-chains), and runs `BTProp/eval/evaluate.py` with 10,000 bootstrap resamples.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys

import numpy as np

_BTPROP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_PROJECT_ROOT = os.path.abspath(os.path.join(_BTPROP_ROOT, ".."))
_BOOL_ROOT = os.path.join(_PROJECT_ROOT, "BENGAL-RLCR-Boolean")
for _p in (_BTPROP_ROOT, _BOOL_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval import evaluate as ev_mod  # noqa: E402
from eval.check_functions_boolean import extract_belief_lenient  # noqa: E402
from reccon.prompts import judge as judge_prompts  # noqa: E402
from src.rlcr_belief import extract_belief  # noqa: E402
from reccon import io
from reccon.cred_prompt import pack_cred_problem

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


def stage5_weight(value, original):
    if value is not None and 0 <= value <= 1:
        return float(value), "rlcr_cred"
    native = original.get("t") if original.get("parse_ok") else None
    if isinstance(native, (int, float)) and 0 <= native <= 1:
        return native, "native_fallback"
    return None, "missing"


def usable_judgment(chains):
    return set(chains) == {"s1", "s2", "s3"} and all(chain["parse_ok"] for chain in chains.values())


def paired_spread_report(directory, native_path, cred_path):
    native, cred = io.load(native_path), io.load(cred_path)
    groups = {"direction_conflict": [], "same_direction": []}
    coverage = dict.fromkeys(groups, 0)
    for statement, record in io.load_chains(directory).items():
        slots = ("s1", "s2", "s3")
        if record.get("gold") is None or not all(slot in record["chains"] for slot in slots):
            continue
        ps = np.array([record["chains"][slot]["p_true"] for slot in slots])
        if np.ptp(ps) <= 0.25:
            continue
        group = "direction_conflict" if (ps < 0.5).any() and (ps >= 0.5).any() else "same_direction"
        coverage[group] += 1
        if not all(records.get(statement, {}).get("parse_ok") for records in (native, cred)):
            continue
        values = [float(ps.mean())]
        for records in (native, cred):
            ws = np.array([records[statement]["chains"][slot]["t"] for slot in slots])
            values.append(float(np.average(ps, weights=ws)) if ws.sum() else values[0])
        groups[group].append((bool(record["gold"]), *values))

    summary = {}
    for group, rows in groups.items():
        summary[group] = {"routed_n": coverage[group], "paired_n": len(rows)}
        if rows:
            gold, *scores = zip(*rows)
            for name, values in zip(("chain_mean", "native", "rlcr_cred"), scores):
                values = ev_mod.metrics(values, gold)
                summary[group][name] = dict(zip(ev_mod.METRICS, (float(v) if np.isfinite(v) else None for v in values)))
    return summary


def score_stage5_and_write_judge(
    cred_model: str,
    run_dir: str,
    ds: str,
    reccon_cfg: str,
    tag: str = "",
    tp: int = 1,
    gpu_util: float = 0.80,
    max_tokens: int = 2048,
    strip_estimate: bool = False,
    add_rules: bool = False,
    fallback_judge: str | None = None,
    prompt_budget: int | None = None,
    batch_size: int = 0,
) -> str:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    spec = importlib.util.spec_from_file_location(
        "cred97", os.path.join(_BTPROP_ROOT, "pipeline_v2", "97_cred_context.py")
    )
    cred97 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cred97)

    cfg = cred97.config.load(reccon_cfg)
    task = cred97.config.task_of(cfg, ds)
    _d, chains, vf, l2 = cred97.load_run(run_dir, ds, "")
    all_rows = list(cred97.iter_rows(chains, vf, l2, task, 0, ds))
    rows = [r for r in all_rows if r.get("spread")]
    tokenizer = AutoTokenizer.from_pretrained(cred_model, trust_remote_code=True) if rows else None
    prompts = []
    for r in rows:
        prob = PTRUE_PAREN_RE.sub("", r["problem"]) if strip_estimate else r["problem"]
        if add_rules:
            prob = inject_reader_guide(prob)
        _, ids, _ = pack_cred_problem(tokenizer, prob, prompt_budget)
        prompts.append({"prompt_token_ids": ids})

    texts = []
    spontaneous_ok = 0
    llm = None
    size = batch_size or max(1, len(prompts))
    for start in range(0, len(prompts), size):
        batch = prompts[start:start + size]
        cache_path = None
        if batch_size:
            identity = json.dumps((os.path.realpath(cred_model), max_tokens, prompt_budget,
                                   strip_estimate, add_rules, batch), sort_keys=True)
            digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
            cache_path = os.path.join(run_dir, ds, f"cred_batch_{start}_{digest}.json")
        if cache_path and os.path.isfile(cache_path):
            saved = cred97.io.load(cache_path)
            if len(saved) != len(batch):
                raise ValueError(f"Incomplete Stage 5 cache: {cache_path}")
            batch_texts = [item["text"] for item in saved]
            spontaneous_ok += sum(bool(item["spontaneous"]) for item in saved)
            texts.extend(batch_texts)
            continue
        if llm is None:
            llm = LLM(model=cred_model, tensor_parallel_size=tp, gpu_memory_utilization=gpu_util)
        outs = llm.generate(batch, sampling_params=SamplingParams(n=1, temperature=0, max_tokens=max_tokens))
        if len(outs) != len(batch):
            raise RuntimeError("Missing Stage 5 completions")
        batch_texts = [out.outputs[0].text for out in outs]
        spontaneous = [extract_belief(value) is not None for value in batch_texts]
        spontaneous_ok += sum(spontaneous)
        need_idx = [i for i, ok in enumerate(spontaneous) if not ok]
        if need_idx:
            suffix_ids = tokenizer.encode(BELIEF_AT_END_INSTRUCTION, add_special_tokens=False)
            rec_prompts = [
                {"prompt_token_ids": batch[i]["prompt_token_ids"]
                 + list(outs[i].outputs[0].token_ids) + suffix_ids}
                for i in need_idx
            ]
            rec_outs = llm.generate(rec_prompts, sampling_params=SamplingParams(n=1, temperature=0, max_tokens=24))
            if len(rec_outs) != len(need_idx):
                raise RuntimeError("Missing Stage 5 recovery completions")
            for idx, ro in zip(need_idx, rec_outs, strict=True):
                batch_texts[idx] += f"<belief>{ro.outputs[0].text}</belief>"
        if cache_path:
            cred97.io.atomic_dump([{"text": value, "spontaneous": ok}
                                   for value, ok in zip(batch_texts, spontaneous, strict=True)], cache_path)
        texts.extend(batch_texts)

    native = cred97.io.load(fallback_judge) if fallback_judge else {}
    judged_out: dict[str, dict] = {}
    parsed_total = 0
    fallback_total = 0
    for r, txt in zip(rows, texts):
        val = extract_belief(txt)
        if val is None:
            _, val = extract_belief_lenient(txt)
        s = r["statement"]
        original = native.get(s, {}).get("chains", {}).get(r["chain"], {})
        w, source = stage5_weight(val, original)
        parsed = source == "rlcr_cred"
        parsed_total += parsed
        fallback_total += source == "native_fallback"
        rec = judged_out.setdefault(s, {"parse_ok": True, "chains": {}})
        rec["chains"][r["chain"]] = {
            "parse_ok": w is not None,
            "rlcr_parse_ok": parsed,
            "score_source": source,
            "t": w,
            "n_questions": r["n_questions"],
        }
    for r in all_rows:
        s = r["statement"]
        if not r["spread"]:
            rec = judged_out.setdefault(s, {"parse_ok": True, "chains": {}})
            rec["chains"][r["chain"]] = {
                "parse_ok": True,
                "score_source": "not_routed",
                "t": 1.0,
                "n_questions": r["n_questions"],
            }

    missing_context_statements = 0
    for statement, record in chains.items():
        if statement in judged_out:
            continue
        slots = record.get("chains", {})
        if set(slots) != {"s1", "s2", "s3"} or any(c.get("p_true") is None for c in slots.values()):
            continue
        if np.ptp([c["p_true"] for c in slots.values()]) <= 0.25:
            continue
        missing_context_statements += 1
        original = native.get(statement, {}).get("chains", {})
        fallback_slots = {}
        for slot in slots:
            weight, source = stage5_weight(None, original.get(slot, {}))
            fallback_slots[slot] = {"parse_ok": weight is not None, "rlcr_parse_ok": False,
                                    "t": weight, "score_source": source, "n_questions": 0}
        judged_out[statement] = {"chains": fallback_slots, "missing_context": True}

    for rec in judged_out.values():
        rec["parse_ok"] = usable_judgment(rec["chains"])

    suffix = f"_{tag}" if tag and not tag.startswith("_") else tag
    out_path = os.path.join(run_dir, ds, f"judge{suffix}.json")
    cred97.io.atomic_dump(judged_out, out_path)
    if suffix:
        for base_name in ("verify", "layer2"):
            src_f = os.path.join(run_dir, ds, f"{base_name}.json")
            dst_f = os.path.join(run_dir, ds, f"{base_name}{suffix}.json")
            if os.path.exists(src_f) and not os.path.exists(dst_f):
                try:
                    os.symlink(f"{base_name}.json", dst_f)
                except OSError:
                    import shutil
                    shutil.copyfile(src_f, dst_f)
    print(
        f"[101_e2e] wrote RLCR-CRED judge file ({len(judged_out)} statements; "
        f"spread chains={len(rows)}, spontaneous={spontaneous_ok}/{len(rows)} ({100.0*spontaneous_ok/max(1,len(rows)):.1f}%), "
        f"parsed_after_recovery={parsed_total}/{len(rows)}, native_fallback={fallback_total}, "
        f"missing={len(rows)-parsed_total-fallback_total}, missing_context_statements={missing_context_statements}) "
        f"-> {out_path}"
    )
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cred-model", required=True, help="Path to RLCR-CRED checkpoint")
    ap.add_argument("--run", required=True, help="ReCCon run directory containing <ds>/{chains,verify,layer2,statements}.json")
    ap.add_argument("--ds", nargs="+", default=["ifqa"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--config", default=os.path.join(_BTPROP_ROOT, "configs", "reccon.yaml"))
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-util", type=float, default=0.80)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--prompt-budget", type=int)
    ap.add_argument("--batch-size", type=int, default=0, help="Resumable Stage 5 completions per batch")
    ap.add_argument("--strip-estimate", action="store_true")
    ap.add_argument("--add-rules", action="store_true")
    ap.add_argument("--fallback-judge", help="Original judge JSON for the same chain records (single dataset)")
    ap.add_argument("--paired-report", help="Write paired spread metrics by verdict direction (requires --fallback-judge)")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.batch_size < 0:
        ap.error("--batch-size must be nonnegative")
    if args.fallback_judge and len(args.ds) != 1:
        ap.error("--fallback-judge requires a single dataset")
    if args.paired_report and not args.fallback_judge:
        ap.error("--paired-report requires --fallback-judge")

    for d in args.ds:
        path = score_stage5_and_write_judge(
            cred_model=args.cred_model,
            run_dir=args.run,
            ds=d,
            reccon_cfg=args.config,
            tag=args.tag,
            tp=args.tp,
            gpu_util=args.gpu_util,
            max_tokens=args.max_tokens,
            strip_estimate=args.strip_estimate,
            add_rules=args.add_rules,
            fallback_judge=args.fallback_judge,
            prompt_budget=args.prompt_budget,
            batch_size=args.batch_size,
        )
        if args.paired_report:
            io.atomic_dump(paired_spread_report(os.path.join(args.run, d), args.fallback_judge, path), args.paired_report)

    eval_tag = f"_{args.tag}" if args.tag and not args.tag.startswith("_") else args.tag
    sys.argv = [
        "evaluate.py",
        *args.ds,
        "--config",
        args.config,
        "--run",
        args.run,
        "--tag",
        eval_tag,
        "--bootstrap",
        str(args.bootstrap),
        "--out",
        args.out,
    ]
    ev_mod.main()


if __name__ == "__main__":
    main()
