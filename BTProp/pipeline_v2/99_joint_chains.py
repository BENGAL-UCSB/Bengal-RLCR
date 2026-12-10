"""Stage 1 drop-in replacement using a trained RLCR-Joint model.

For every statement in a frozen input file (`ifqa`, OOD, or LongBench):
  - Reads evidence supplied in JSONL or Parquet. Retrieval is done before this step.
  - Samples 3 chains (`s1`, `s2`, `s3`) at `temperature=0.7` with distinct seeds (`41`, `42`, `43`)
    using the `tabc_long` system prompt and `JOINT_TASK_TEMPLATE_EVIDENCE` user prompt.
  - Parses `<think>`, `<answer>True|False</answer>`, `<analysis>`, and `<confidence>q</confidence>`.
  - Converts self-confidence `q` into statement truth probability:
        p_true = q       if answer == True
        p_true = 1 - q   if answer == False
  - If `<answer>` or `<confidence>` is missing on a sample, performs a single recovery pass
    (`ans_at_end` / `confidence_at_end`) so `parse_ok` is preserved.
  - Writes a standard `<run>/<ds>/chains.json` and `<run>/<ds>/statements.json` that drop straight
    into ReCCon Stages 2-5 and `eval/evaluate.py`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
import os
import re
import sys
from pathlib import Path

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_BOOL_ROOT = os.path.join(_REPO_ROOT, "BENGAL-RLCR-Boolean")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _BOOL_ROOT not in sys.path:
    sys.path.insert(0, _BOOL_ROOT)

from system_prompts import get_sys_prompt  # noqa: E402

EMPTY_EVIDENCE = "(no evidence retrieved)"
SEEDS = {"s1": 41, "s2": 42, "s3": 43}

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

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.MULTILINE)
ANS_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.MULTILINE)
ANALYSIS_RE = re.compile(r"<analysis>(.*?)</analysis>", re.DOTALL | re.MULTILINE)
CONF_RE = re.compile(r"<confidence>(.*?)</confidence>", re.DOTALL | re.MULTILINE)


def parse_verdict(text: str) -> bool | None:
    m = ANS_RE.findall(text or "")
    if not m:
        return None
    tok = m[-1].strip().lower().strip(".,:;!\"'*_` ")
    if tok == "true":
        return True
    if tok == "false":
        return False
    return None


def parse_conf(text: str) -> float | None:
    m = CONF_RE.findall(text or "")
    if not m:
        return None
    raw = m[-1].strip()
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if 0 <= val <= 1 else None


def extract_rationale(text: str, p_true: float | None) -> tuple[list[str], str]:
    thinks = [t.strip() for t in THINK_RE.findall(text or "") if t.strip()]
    analyses = [a.strip() for a in ANALYSIS_RE.findall(text or "") if a.strip()]
    body = analyses[-1] if analyses else (thinks[-1] if thinks else "Evaluated statement against retrieved evidence.")
    raw_formatted = f'{body}\n{{"p_true": {p_true:.4f}}}' if p_true is not None else body
    return (thinks or [body]), raw_formatted


def chain_with_fallback(chain, original):
    if chain["joint_parse_ok"]:
        return {**chain, "score_source": "rlcr_joint"}
    score = original.get("p_true")
    if original.get("ok") is True and isinstance(score, (int, float)) and 0 <= score <= 1:
        return {**original, "joint_parse_ok": False, "score_source": "native_fallback"}
    return {**chain, "score_source": "missing"}


def load_inputs(path):
    if path.suffix == ".jsonl":
        with path.open() as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    elif path.suffix == ".parquet":
        import pyarrow.parquet as pq
        rows = pq.read_table(path).to_pylist()
    else:
        raise ValueError("Stage 1 inputs must be JSONL or Parquet")
    if not rows:
        raise ValueError("Stage 1 input file is empty")
    for index, row in enumerate(rows):
        if not isinstance(row.get("statement"), str) or not row["statement"].strip():
            raise ValueError(f"row {index}: statement must be nonempty text")
        if not isinstance(row.get("root_gold"), bool):
            raise ValueError(f"row {index}: root_gold must be a JSON boolean")
        if "evidence" not in row or not isinstance(row["evidence"], str):
            raise ValueError(f"row {index}: evidence must be text")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Path to trained Stage 1 model")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", help="JSONL or Parquet with statement, root_gold and evidence")
    source.add_argument("--parquet", help="Legacy alias for --inputs")
    ap.add_argument("--out-dir", required=True, help="Output directory (<run>/<ds>) for statements.json & chains.json")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--prompt-mode", choices=["tabc", "belief"], default="tabc")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-util", type=float, default=0.80)
    ap.add_argument("--fallback-chains", help="Native chains.json for the same statements and chain slots")
    ap.add_argument("--embed-context", action="store_true", help="Preserve supplied context/context_id for downstream stages")
    ap.add_argument("--resume", action="store_true", help="Resume completed batches in this output directory")
    ap.add_argument("--batch-size", type=int, default=0, help="Checkpoint after each generation batch")
    args = ap.parse_args()
    if args.batch_size < 0:
        ap.error("--batch-size must be nonnegative")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    os.makedirs(args.out_dir, exist_ok=True)
    input_path = os.path.abspath(args.inputs or args.parquet)
    rows = load_inputs(Path(input_path))
    # Deduplicate by statement preserving order
    seen = set()
    uniq_rows = []
    for r in rows:
        s = r["statement"].strip()
        if s in seen:
            continue
        seen.add(s)
        uniq_rows.append(r)

    from reccon import io

    fallback = {}
    if args.fallback_chains:
        fallback = {row["statement"].strip(): row["chains"] for row in io.load(args.fallback_chains)}

    def store_chain(statement, slot, chain):
        original = fallback.get(statement, {}).get(slot, {})
        chains_by_stmt[statement]["chains"][slot] = chain_with_fallback(chain, original)

    statements = [{"statement": r["statement"].strip(), "gold": bool(r["root_gold"])} for r in uniq_rows]
    if args.embed_context:
        for statement, row in zip(statements, uniq_rows, strict=True):
            for field in ("context", "context_id"):
                if field in row:
                    statement[field] = row[field]
    io.atomic_dump(statements, os.path.join(args.out_dir, "statements.json"))

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    if args.prompt_mode == "belief":
        from eval.check_functions_boolean import extract_belief_lenient
        from system_prompts_boolean import BELIEF_ANALYSIS_PROMPT, BELIEF_TASK_TEMPLATE_EVIDENCE
        from reward_fns_boolean import extract_belief as extract_belief_strict

        sys_prompt = BELIEF_ANALYSIS_PROMPT
        prompts = []
        for r in uniq_rows:
            user_body = BELIEF_TASK_TEMPLATE_EVIDENCE.format(
                statement=r["statement"].strip(),
                evidence=r.get("evidence") or EMPTY_EVIDENCE,
            )
            chat = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"\n\n{user_body}\n\n"},
            ]
            prompts.append(tokenizer.apply_chat_template(chat, add_generation_prompt=True))
    else:
        sys_prompt = get_sys_prompt("tabc_long")
        prompts = []
        for r in uniq_rows:
            user_msg = "\n\nPROBLEM: " + JOINT_TASK_TEMPLATE_EVIDENCE.format(
                statement=r["statement"].strip(),
                evidence=r.get("evidence") or EMPTY_EVIDENCE,
            ) + "\n\n"
            chat = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ]
            ids = tokenizer.apply_chat_template(chat, add_generation_prompt=True)
            prompts.append(ids)

    chains_by_stmt: dict[str, dict] = {
        r["statement"].strip(): {"statement": r["statement"].strip(), "gold": bool(r["root_gold"]), "chains": {}}
        for r in uniq_rows
    }

    out_path = os.path.join(args.out_dir, "chains.json")
    if args.resume:
        manifest = os.path.join(args.out_dir, "joint_generation_manifest.json")
        inputs = vars(args).copy()
        inputs.pop("inputs" if args.parquet else "parquet")
        inputs["model"] = os.path.realpath(args.model)
        with open(input_path, "rb") as handle:
            inputs["parquet_sha256" if args.parquet else "inputs_sha256"] = hashlib.sha256(handle.read()).hexdigest()
        if os.path.exists(manifest) and io.load(manifest) != inputs:
            raise ValueError(f"Joint run configuration has changed: {manifest}")
        if not os.path.exists(manifest) and os.path.exists(out_path):
            raise ValueError(f"Cannot resume unmanifested Joint generation: {out_path}")
        io.atomic_dump(inputs, manifest)
        for record in io.load(out_path, []):
            chains_by_stmt[record["statement"]] = record
        if all(set(record["chains"]) == set(SEEDS) for record in chains_by_stmt.values()):
            print(f"[99_joint_chains] all generation batches complete: {out_path}", flush=True)
            return

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_util,
        disable_custom_all_reduce=True,
        enforce_eager=True,
    )

    for v, seed in SEEDS.items():
        pending = [
            (row, ids) for row, ids in zip(uniq_rows, prompts, strict=True)
            if v not in chains_by_stmt[row["statement"].strip()]["chains"]
        ]
        batch_size = args.batch_size or max(1, len(pending))
        for start in range(0, len(pending), batch_size):
            batch_rows, batch_prompts = zip(*pending[start:start + batch_size])
            sp = SamplingParams(n=1, temperature=args.temperature, max_tokens=args.max_tokens, seed=seed)
            outputs = llm.generate([{"prompt_token_ids": ids} for ids in batch_prompts], sampling_params=sp)
            texts = [o.outputs[0].text for o in outputs]

            if args.prompt_mode == "belief":
                belief_at_end = (
                    "Thinking time ended \n\n. My probability that the statement is true, as a "
                    "number between 0 and 1, is equal to "
                )
                need_b = [i for i, t in enumerate(texts) if extract_belief_strict(t) is None]
                if need_b:
                    b_outs = llm.generate(
                        [tokenizer.decode(batch_prompts[i]) + texts[i] + belief_at_end for i in need_b],
                        sampling_params=SamplingParams(n=1, temperature=0, max_tokens=24),
                    )
                    for idx, bo in zip(need_b, b_outs):
                        texts[idx] += f"<belief>{bo.outputs[0].text}</belief>"

                for r, txt in zip(batch_rows, texts, strict=True):
                    s = r["statement"].strip()
                    b_val = extract_belief_strict(txt)
                    if b_val is None:
                        _, b_val = extract_belief_lenient(txt)
                    ok = b_val is not None and 0 <= b_val <= 1
                    p_true = float(b_val) if ok else None
                    verdict = p_true >= 0.5 if ok else None
                    conf = max(p_true, 1.0 - p_true) if ok else None
                    reasonings, raw_formatted = extract_rationale(txt, p_true)
                    store_chain(s, v, {
                        "p_true": round(p_true, 6) if ok else None,
                        "ok": ok,
                        "raw": raw_formatted,
                        "n_search": 1,
                        "reasoning_turns": reasonings,
                        "transcript": [],
                        "finish_reasons": ["stop"],
                        "doc_tokens": None,
                        "model": args.model,
                        "seed": seed,
                        "transport": "vllm_offline_belief",
                        "reasoning_chars": sum(len(x) for x in reasonings),
                        "joint_verdict": verdict,
                        "joint_confidence": round(conf, 6) if ok else None,
                        "joint_parse_ok": ok,
                    })
            else:
                # Recover missing <answer>
                need_ans_idx = [i for i, t in enumerate(texts) if parse_verdict(t) is None]
                if need_ans_idx:
                    ans_prompts = [tokenizer.decode(batch_prompts[i]) + texts[i] + "Thinking time ended \n\n. My final answer is " for i in need_ans_idx]
                    ans_outs = llm.generate(ans_prompts, sampling_params=SamplingParams(n=1, temperature=0, max_tokens=25))
                    for idx, ao in zip(need_ans_idx, ans_outs):
                        texts[idx] += f"<answer> {ao.outputs[0].text} </answer>"

                # Recover missing <confidence>
                need_conf_idx = [i for i, t in enumerate(texts) if parse_conf(t) is None]
                if need_conf_idx:
                    conf_prompts = [
                        tokenizer.decode(batch_prompts[i]) + texts[i]
                        + "Thinking time ended \n\n. My verbalized confidence in my answer as a number between 0 and 1 is equal to "
                        for i in need_conf_idx
                    ]
                    conf_outs = llm.generate(conf_prompts, sampling_params=SamplingParams(n=1, temperature=0, max_tokens=20))
                    for idx, co in zip(need_conf_idx, conf_outs):
                        texts[idx] += f"<confidence>{co.outputs[0].text}</confidence>"

                for r, txt in zip(batch_rows, texts, strict=True):
                    s = r["statement"].strip()
                    verdict = parse_verdict(txt)
                    conf = parse_conf(txt)
                    ok = (verdict is not None) and (conf is not None)
                    if not ok:
                        p_true = None
                    else:
                        p_true = float(conf) if verdict else float(1.0 - conf)
                    reasonings, raw_formatted = extract_rationale(txt, p_true)
                    store_chain(s, v, {
                        "p_true": round(p_true, 6) if ok else None,
                        "ok": ok,
                        "raw": raw_formatted,
                        "n_search": 1,
                        "reasoning_turns": reasonings,
                        "transcript": [],
                        "finish_reasons": ["stop"],
                        "doc_tokens": None,
                        "model": args.model,
                        "seed": seed,
                        "transport": "vllm_offline",
                        "reasoning_chars": sum(len(x) for x in reasonings),
                        "joint_verdict": verdict,
                        "joint_confidence": conf,
                        "joint_parse_ok": ok,
                    })

            if args.resume:
                io.atomic_dump(list(chains_by_stmt.values()), out_path)
                print(f"[99_joint_chains] {v}: {min(start + batch_size, len(pending))}/{len(pending)} pending rows", flush=True)

    out_list = list(chains_by_stmt.values())
    io.atomic_dump(out_list, out_path)
    print(dict(Counter(ch["score_source"] for record in out_list for ch in record["chains"].values())))
    print(f"[99_joint_chains] wrote {len(out_list)} statements x 3 chains -> {out_path}")


if __name__ == "__main__":
    main()
