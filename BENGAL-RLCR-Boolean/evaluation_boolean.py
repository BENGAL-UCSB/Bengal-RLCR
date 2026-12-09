"""Evaluation driver for the boolean (True/False) fact-verification domain.

Counterpart to `evaluation.py`. It exists as a separate driver because
`evaluation.py:256-261` dispatches `check_fn` through a hardcoded if/elif over
two names, with no registry to extend.

It is deliberately leaner than the original. Three of the original's
post-generation stages are dropped:

  * `gen_then_classify` and `confidence_prob` both exist to serve the
    classifier/probe and answer-probability baselines. Note that the repo ships
    `orm_dataset_process` (`dataset_processing.py:54`) but no ORM training
    script, so those baselines are not reproducible here regardless.
  * `ans_at_end` re-prompted for a final answer. Under belief semantics there is
    no answer channel to recover -- the model reports only a probability -- so it
    is replaced by `belief_at_end`, the analogue of the original's
    `confidence_at_end`.

The stages that remain are `generate` and `belief_at_end`. The config schema
(`eval/eval_args.py`), the metric helpers (`eval/eval_utils.py`) and the output
layout (`eval_outputs/`, `results/<name>/metrics.json`) are all unchanged.

Usage:
    CUDA_VISIBLE_DEVICES=0 python evaluation_boolean.py \\
        --config eval_configs/Boolean-models/test.json
"""

import argparse
import copy
import gc
import json
import os
import re
import shutil

import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from dataset_processing_boolean import process_boolean_dataset
from eval.check_functions_boolean import belief_verifier
from eval.eval_args import GlobalArgs, LocalConfig
from eval.eval_utils import hash_dataset

BELIEF_PATTERN = r"<belief>(.*?)</belief>"

# Re-prompt suffix, following the shape of `evaluation.py`'s
# `confidence_at_end` instruction. Phrased in belief terms -- the probability that
# the statement is true, not confidence in an answer the model never gave.
BELIEF_AT_END_INSTRUCTION = (
    "Thinking time ended \n\n. My probability that the statement is true, as a "
    "number between 0 and 1, is equal to "
)

CHECK_FN_REGISTRY = {
    "belief_verifier": belief_verifier,
}


# --- Dataset loading ---------------------------------------------------------

def load_eval_dataset(global_args):
    """Load from disk if possible, else from the Hub. Mirrors `evaluation.py:16-20`."""
    try:
        dataset = datasets.load_from_disk("./" + global_args.dataset_name)
    except Exception:
        dataset = load_dataset(global_args.dataset_name)
    dataset = dataset[global_args.split]
    dataset = dataset.map(lambda x: hash_dataset(x, global_args.hash_key))
    if global_args.sample_size is not None:
        dataset = dataset.select(range(global_args.sample_size))
    return dataset


def load_existing_outputs(store_name, split):
    """Return a previously saved output dataset, or None."""
    loaders = (
        lambda: load_dataset(store_name, split=split),
        lambda: datasets.load_from_disk(store_name),
    )
    for loader in loaders:
        try:
            existing = loader()
            print(f"Found existing dataset {store_name} with {len(existing)} samples")
            return existing
        except Exception:
            continue
    print(f"No existing dataset found for {store_name}")
    return None


def save_outputs(dataset, store_name, loaded_from_store):
    """Write the output dataset, tolerating a save back over its own source.

    `save_to_disk` refuses to overwrite a directory that a currently loaded
    dataset is memory-mapped from, which is exactly what happens on a re-run with
    `fresh: true`. Writing to a sibling directory and swapping avoids losing a
    completed generation pass to a filesystem error.
    """
    if not loaded_from_store or not os.path.isdir(store_name):
        dataset.save_to_disk(store_name)
        return store_name

    staging = store_name.rstrip("/") + ".tmp"
    if os.path.isdir(staging):
        shutil.rmtree(staging)
    dataset.save_to_disk(staging)
    # Drop the memory map before replacing the directory it points at.
    del dataset
    gc.collect()
    # Rename the old store aside rather than deleting it outright. The previous order
    # (rmtree then rename) left a window with NO copy on disk -- a preemption inside it
    # destroyed the store and stranded the data in `.tmp`. Now the worst case leaves the
    # old copy under `.old`.
    retired = store_name.rstrip("/") + ".old"
    if os.path.isdir(retired):
        shutil.rmtree(retired)
    os.rename(store_name, retired)
    os.rename(staging, store_name)
    shutil.rmtree(retired)
    return store_name


# --- Post-generation stages --------------------------------------------------

def apply_belief_at_end(llm, texts, outputs, config, run_metrics):
    """Re-prompt for a belief when the model never emitted <belief> tags.

    Needed mainly for the untrained base model arm, which frequently reasons past
    the format. Follows the shape of `evaluation.py:195-219`, retargeted at the
    belief tag; there is no separate answer-recovery pass, because under belief
    semantics the probability is the model's only output.
    """
    prompts = [
        text + output.outputs[i].text + BELIEF_AT_END_INSTRUCTION
        for text, output in zip(texts, outputs)
        for i in range(config.n)
    ]
    recovered_outputs = llm.generate(
        prompts, sampling_params=SamplingParams(n=1, temperature=0, max_tokens=20)
    )

    calls_needed, counter = 0, 0
    for output in outputs:
        for i in range(config.n):
            matches = re.findall(BELIEF_PATTERN, output.outputs[i].text, re.DOTALL | re.MULTILINE)
            if not (matches and matches[-1].strip()):
                recovered = recovered_outputs[counter].outputs[0].text
                output.outputs[i].text += f"<belief>{recovered}</belief>"
                calls_needed += 1
            counter += 1

    rate = calls_needed / (config.n * len(outputs))
    print(f"Number of belief calls needed for {config.name}: {rate}")
    run_metrics["belief_calls_needed"] = rate


def write_metrics(log_path, all_metrics):
    """Write metrics.json, refusing to replace real results with an empty dict.

    Two properties, both learned the hard way:

    * **Never write `{}`.** `all_metrics` only receives arms that were scored this run.
      Before rescoring existed, an eval whose arms were all cached produced an empty
      dict and this write dropped it on top of real numbers -- that is how
      results/Boolean-models/test/metrics.json was emptied.
    * **Write then swap.** `os.replace` is atomic, so a crash mid-write leaves the
      previous file intact rather than a truncated one.

    Extracted from `main()` so both properties are testable without a GPU.
    Returns the path written, or None if the write was declined.
    """
    target = os.path.join(log_path, "metrics.json")
    if not all_metrics:
        print(f"\nNo metrics produced -- leaving {target} untouched")
        return None
    os.makedirs(log_path, exist_ok=True)
    staging = target + ".tmp"
    with open(staging, "w") as f:
        json.dump(all_metrics, f, indent=4)
    os.replace(staging, target)
    print("\nWrote", target)
    return target


def rescore_cached_arm(existing_dataset, config):
    """Recompute an arm's metrics from generations already on disk. No GPU, no model.

    Scoring is arithmetic over saved completions, so it does not need the generation
    pass that produced them. Separating the two is what stops a fully-cached eval from
    writing `{}` over real results -- see the note at the skip in main().

    This exact call path is already validated: scripts/boolean_report.py:recompute_metrics
    rebuilt results/Boolean-models/test/metrics.json this way and reproduced the recorded
    Base 0.2474 / RLCR 0.2153 to four decimals.
    """
    if config.check_fn is None:
        return None
    if config.check_fn not in CHECK_FN_REGISTRY:
        raise ValueError(
            f"Unknown check_fn {config.check_fn!r}. Available: {sorted(CHECK_FN_REGISTRY)}"
        )
    _, metrics = CHECK_FN_REGISTRY[config.check_fn](
        existing_dataset, config, **config.check_fn_args
    )
    return metrics


# --- Main --------------------------------------------------------------------

def main(global_args, local_configs):
    dataset = load_eval_dataset(global_args)
    existing_dataset = load_existing_outputs(global_args.store_name, global_args.split)
    final_dataset = copy.deepcopy(existing_dataset if existing_dataset is not None else dataset)

    all_metrics, run_metrics = {}, {}
    updated = False

    for config in local_configs:
        config.split = global_args.split
        config.dataset_name = global_args.dataset_name
        if global_args.fresh:
            config.fresh = True
        run_metrics[config.name] = {}

        available = (
            existing_dataset is not None
            and f"{config.name}-output_0" in existing_dataset.column_names
        )
        if available:
            if not config.fresh:
                # Skip GENERATION only -- still score, from the stored outputs.
                # Skipping both is the bug that emptied
                # results/Boolean-models/test/metrics.json: `continue` here jumps past
                # the only line that populates all_metrics (below), while the write at
                # the end of main() is unconditional. Every arm cached therefore meant
                # `{}` landed on top of real numbers. Rescoring costs seconds of CPU.
                print(f"Rescoring {config.name} from stored outputs (cached, no GPU)")
                cached = rescore_cached_arm(existing_dataset, config)
                if cached is not None:
                    all_metrics[config.name] = cached
                continue
            updated = True
            print(f"Overwriting {config.name} because fresh is True")

        local_dataset = process_boolean_dataset(copy.deepcopy(dataset), config)

        ##### GENERATION #####

        tokenizer = AutoTokenizer.from_pretrained(config.model, trust_remote_code=True)
        prompt_ids = [
            tokenizer.apply_chat_template(
                row[config.tokenize_key], add_generation_prompt=True,
                **({"enable_thinking": False} if row.get("qa_prompt_aligned") else {}),
            )
            for row in local_dataset
        ]
        texts = [tokenizer.decode(x) for x in prompt_ids]

        print("Prompt sample for config: ", config.name)
        print(texts[0])

        # No `logprobs=1`: the original passes it only to feed the
        # `confidence_prob` baseline, which this driver does not support. Dropping
        # it saves a meaningful amount of host memory over a full eval set.
        sampling_params = SamplingParams(
            n=config.n,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            seed=config.seed,
        )
        llm = LLM(model=config.model, gpu_memory_utilization=global_args.gpu_memory_utilization)
        outputs = llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], sampling_params=sampling_params)

        ##### POST-GENERATION PROCESSING #####

        if "belief_at_end" in config.vllm_task:
            apply_belief_at_end(llm, texts, outputs, config, run_metrics[config.name])

        out_dict = {f"{config.name}-output_{i}": [] for i in range(config.n)}
        for output in outputs:
            for i in range(len(output.outputs)):
                out_dict[f"{config.name}-output_{i}"].append(output.outputs[i].text)

        for key, value in out_dict.items():
            if available:
                final_dataset = final_dataset.remove_columns([key])
            final_dataset = final_dataset.add_column(key, value)
            local_dataset = local_dataset.add_column(key, value)

        del llm
        gc.collect()

        ##### CHECK FUNCTION #####

        if config.check_fn is not None:
            if config.check_fn not in CHECK_FN_REGISTRY:
                raise ValueError(
                    f"Unknown check_fn {config.check_fn!r}. Available: {sorted(CHECK_FN_REGISTRY)}"
                )
            label_dict, metrics = CHECK_FN_REGISTRY[config.check_fn](
                local_dataset, config, **config.check_fn_args
            )
            all_metrics[config.name] = metrics
            for key, value in label_dict.items():
                if available:
                    final_dataset = final_dataset.remove_columns([key])
                final_dataset = final_dataset.add_column(key, value)
            updated = True

    ##### LOGGING #####

    for config_name, metrics in all_metrics.items():
        print(f"\nMetrics for {config_name}:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

    for config_name, metrics in run_metrics.items():
        if metrics:
            print(f"\nRun metrics for {config_name}:")
            for k, v in metrics.items():
                print(f"  {k}: {v}")

    if global_args.log_path is not None:
        write_metrics(global_args.log_path, all_metrics)

    if updated:
        save_outputs(final_dataset, global_args.store_name, existing_dataset is not None)
        print("Wrote", global_args.store_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to the eval config json")
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    local_configs = []
    for i, c in enumerate(config):
        if i == 0:
            global_args = GlobalArgs(**c)
        else:
            local_configs.append(LocalConfig(**c))

    main(global_args, local_configs)
