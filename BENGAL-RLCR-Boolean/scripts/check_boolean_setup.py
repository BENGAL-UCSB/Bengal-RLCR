"""Preflight validation for a boolean (True/False) domain training config.

Run this before every job submission. It catches, in about two seconds, the
class of config error that otherwise surfaces only after a multi-minute model
load on an allocated node:

  * a reward name that does not exist in the boolean registry
  * reward_funcs / reward_weights length mismatch
  * a system prompt name that does not resolve
  * a format_pattern that asks for tags the chosen prompt never requests
    (this silently pins the format reward to zero for the whole run)
  * a generation_batch_size that num_generations does not divide
  * a dataset path that will not load, or is missing required columns

Nothing here is specific to the BTProp dataset -- every check reads the boolean
registry and prompt table, so this validates any config for this domain.

It deliberately avoids importing torch, trl and vllm, so it runs on a laptop.

Usage:
    python scripts/check_boolean_setup.py --config configs/Qwen3-8B/boolean/RLCR.yaml
    python scripts/check_boolean_setup.py --config configs/Qwen3-8B/boolean/RLCR.yaml --num-processes 4
"""

import argparse
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from reward_fns_boolean import (  # noqa: E402
    BOOLEAN_REWARD_FUNCS,
    CORRECTNESS_REWARDS,
    SCORED_REWARDS,
    VALID_FORMAT_PATTERNS,
)
from system_prompts_boolean import (  # noqa: E402
    BOOLEAN_SYS_PROMPTS,
    PROMPT_FORMAT_PATTERNS,
    get_boolean_sys_prompt,
)

REQUIRED_DATASET_COLUMNS = {"problem", "answer"}

# Weight above which a diagnostic reward is assumed to be a mistake rather than
# an intentional logging-only registration.
DIAGNOSTIC_WEIGHT_CEILING = 1e-3


# --- Result accumulation -----------------------------------------------------

class Report:
    def __init__(self):
        self.errors = []
        self.warnings = []

    def ok(self, message):
        print(f"  [ok]    {message}")

    def warn(self, message):
        self.warnings.append(message)
        print(f"  [warn]  {message}")

    def fail(self, message):
        self.errors.append(message)
        print(f"  [FAIL]  {message}")

    def skip(self, message):
        print(f"  [skip]  {message}")


# --- Checks ------------------------------------------------------------------

def check_reward_funcs(config, report):
    print("\nReward functions")
    reward_funcs = config.get("reward_funcs")
    reward_weights = config.get("reward_weights")

    if not reward_funcs:
        report.fail("reward_funcs is missing or empty")
        return

    unknown = [name for name in reward_funcs if name not in BOOLEAN_REWARD_FUNCS]
    if unknown:
        report.fail(
            f"unknown reward function(s) {unknown}; available: {sorted(BOOLEAN_REWARD_FUNCS)}"
        )
    else:
        report.ok(f"all {len(reward_funcs)} reward names resolve in the boolean registry")

    if reward_weights is None:
        report.warn("reward_weights is unset; TRL will weight every function equally")
        return

    if len(reward_weights) != len(reward_funcs):
        report.fail(
            f"reward_weights has {len(reward_weights)} entries but reward_funcs has "
            f"{len(reward_funcs)} (GRPO_Trainer.py:244 raises on this)"
        )
        return
    report.ok("reward_funcs and reward_weights lengths match")

    scored = [n for n, w in zip(reward_funcs, reward_weights) if w > DIAGNOSTIC_WEIGHT_CEILING]
    if not scored:
        report.fail("no reward carries a non-negligible weight; nothing would be optimised")
    else:
        report.ok(f"scored rewards: {scored}")

    # Weighting a correctness term reintroduces the discontinuity that belief
    # semantics exists to avoid: the indicator flips at b = 0.5, so the total
    # reward steps by the correctness weight there, and GRPO turns sampling noise
    # on genuinely-uncertain claims into large advantages.
    #
    # This is a WARNING, not a failure, because it is now a supported experiment:
    # configs/Qwen3-8B/boolean/RLCR-acc-8gpu.yaml deliberately weights it at 0.5 to
    # reproduce the paper's objective as a controlled comparison against the
    # pure-Brier run. Both submit scripts run this preflight with `|| exit 1`, so a
    # hard failure would block that submission outright. An accidental weighting
    # still surfaces here -- read the warning before assuming it was intended.
    weighted_correctness = [n for n in scored if n in CORRECTNESS_REWARDS]
    if weighted_correctness:
        report.warn(
            f"correctness reward(s) {weighted_correctness} carry real weight. This makes "
            "the objective DISCONTINUOUS at b = 0.5: measured on this reward stack, the "
            "total steps from 0.001 to 0.501 across b = 0.499 -> 0.501, a ~500x larger "
            "jump than the pure-Brier objective. Expect belief mass to migrate out of "
            "0.4-0.6 toward the extremes. Intended only for RLCR-acc-8gpu.yaml; if you "
            "did not mean to reproduce the paper's objective, set this weight back to 1e-6."
        )
        if "derived_accuracy" in weighted_correctness:
            report.warn(
                "derived_accuracy is NOT format-gated (reward_fns_boolean.py:225), unlike "
                "the paper's accuracy_reward. A malformed completion with a correct-side "
                "belief still scores 1.0 here, so malformed rollouts stop tying at -0.5 "
                "and GRPO can reinforce one. Watch rewards/format_reward_boolean in the "
                "first ~20 steps: it should climb to 1.0 as it did in the pure-Brier run."
            )

    stray = [n for n in scored if n not in SCORED_REWARDS and n not in CORRECTNESS_REWARDS]
    if stray:
        report.warn(
            f"diagnostic reward(s) {stray} carry real weight; these are intended for "
            f"logging only at ~1e-6"
        )

    has_brier = "brier" in reward_funcs and reward_weights[reward_funcs.index("brier")] > DIAGNOSTIC_WEIGHT_CEILING
    has_comp = (
        "compositional_brier" in reward_funcs
        and reward_weights[reward_funcs.index("compositional_brier")] > DIAGNOSTIC_WEIGHT_CEILING
    )
    if "brier" not in reward_funcs and "compositional_brier" not in reward_funcs:
        report.fail("neither 'brier' nor 'compositional_brier' is present: belief would never be learned")
    elif not (has_brier or has_comp):
        report.fail(
            "both 'brier' and 'compositional_brier' weights are negligible, so belief receives no training signal."
        )

    missing_diagnostics = sorted(
        {"belief_parse_rate", "between_prompt_belief_std"} - set(reward_funcs)
    )
    if missing_diagnostics:
        report.warn(
            f"not logging {missing_diagnostics}; these are the parse-drift and "
            "belief-collapse detectors for this domain"
        )


def check_prompt_and_format(config, report):
    print("\nPrompt and format pattern")
    sys_prompt_name = config.get("sys_prompt_name")
    format_pattern = config.get("format_pattern")

    try:
        get_boolean_sys_prompt(sys_prompt_name)
        report.ok(f"sys_prompt_name {sys_prompt_name!r} resolves")
    except ValueError as exc:
        report.fail(str(exc))
        return

    if format_pattern not in VALID_FORMAT_PATTERNS:
        report.fail(
            f"format_pattern {format_pattern!r} is not one of {sorted(VALID_FORMAT_PATTERNS)}"
        )
        return
    report.ok(f"format_pattern {format_pattern!r} is valid")

    # The pairing is exact, not merely compatible: the two patterns are mutually
    # exclusive on whether an <analysis> block is present, so a mismatch pins the
    # format reward to zero for the entire run. That looks like a training
    # failure rather than a config error, which is why this is a hard fail in
    # both directions.
    expected_pattern = PROMPT_FORMAT_PATTERNS[sys_prompt_name]
    if format_pattern != expected_pattern:
        report.fail(
            f"prompt {sys_prompt_name!r} produces output matching {expected_pattern!r}, but "
            f"format_pattern is {format_pattern!r}. Format reward would stay at 0 for the "
            f"whole run. Set format_pattern to {expected_pattern!r}."
        )
    else:
        report.ok(f"prompt {sys_prompt_name!r} pairs with format_pattern {format_pattern!r}")

    if config.get("task_spec", "gen") != "gen":
        report.fail(f"task_spec must be 'gen' for the boolean domain, got {config.get('task_spec')!r}")


def check_batch_math(config, num_processes, report):
    """Replicate arguments.GRPOConfig.__post_init__ (arguments.py:275-324)."""
    print(f"\nBatch math (assuming num_processes={num_processes})")
    per_device_train = config.get("per_device_train_batch_size", 8)
    grad_accum = config.get("gradient_accumulation_steps", 4)
    num_generations = config.get("num_generations", 4)
    generation_batch_size = config.get("generation_batch_size")
    steps_per_generation = config.get("steps_per_generation")

    if generation_batch_size is not None and steps_per_generation is not None:
        report.fail("generation_batch_size and steps_per_generation cannot both be set")
        return

    if steps_per_generation is None:
        steps_per_generation = grad_accum
    if generation_batch_size is None:
        generation_batch_size = per_device_train * num_processes * steps_per_generation

    report.ok(
        f"generation_batch_size = {per_device_train} x {num_processes} x "
        f"{steps_per_generation} = {generation_batch_size}"
    )

    if generation_batch_size % num_generations != 0:
        valid = [n for n in range(2, generation_batch_size + 1) if generation_batch_size % n == 0]
        report.fail(
            f"num_generations={num_generations} does not divide generation_batch_size="
            f"{generation_batch_size}; valid values: {valid}"
        )
    else:
        report.ok(f"num_generations={num_generations} divides generation_batch_size")

    if config.get("eval_strategy", "no") != "no":
        per_device_eval = config.get("per_device_eval_batch_size", 8)
        global_eval = per_device_eval * num_processes
        if global_eval % num_generations != 0:
            valid = [n for n in range(2, global_eval + 1) if global_eval % n == 0]
            report.fail(
                f"num_generations={num_generations} does not divide the global eval batch "
                f"size {per_device_eval} x {num_processes} = {global_eval}; valid: {valid}"
            )
        else:
            report.ok(f"num_generations divides the global eval batch size ({global_eval})")


def check_dataset(config, report):
    print("\nDataset")
    dataset_name = config.get("dataset_name")
    train_split = config.get("dataset_train_split", "train")
    eval_split = config.get("dataset_test_split", "test")

    try:
        import datasets
    except ImportError:
        report.skip("datasets not installed; skipping (pip install -r requirements-dev.txt)")
        return None

    path = os.path.join(_REPO_ROOT, dataset_name)
    if not os.path.isdir(path):
        report.fail(
            f"dataset path {dataset_name!r} does not exist; "
            "run `python data/creation_scripts/btprop.py`"
        )
        return None

    try:
        loaded = datasets.load_dataset(path)
    except Exception as exc:
        report.fail(f"load_dataset({dataset_name!r}) failed: {exc}")
        return None

    report.ok(f"loaded splits {sorted(loaded.keys())} with sizes "
              f"{ {k: len(v) for k, v in sorted(loaded.items())} }")

    for split_name, role in ((train_split, "train"), (eval_split, "eval")):
        if split_name not in loaded:
            report.fail(f"{role} split {split_name!r} not present in the dataset")
            return None

    if train_split == eval_split:
        report.fail(f"train and eval splits are both {train_split!r}")
    elif eval_split == "test":
        report.warn(
            "the in-loop eval split is 'test'; prefer 'validation' so the reported "
            "test set stays held out"
        )
    else:
        report.ok(f"train={train_split!r}, in-loop eval={eval_split!r} (test held back)")

    missing = REQUIRED_DATASET_COLUMNS - set(loaded[train_split].column_names)
    if missing:
        report.fail(f"train split is missing required column(s) {sorted(missing)}")
    else:
        report.ok(f"required columns present: {sorted(REQUIRED_DATASET_COLUMNS)}")

    if "source" in loaded[train_split].column_names:
        report.warn(
            "a column named 'source' is present; it is harmless for the boolean reward "
            "functions but would reroute the ORIGINAL reward_fns.accuracy_reward"
        )

    labels = set(loaded[train_split]["answer"])
    if labels - {"True", "False"}:
        report.fail(f"train answers contain unexpected labels: {sorted(labels)}")
    else:
        report.ok("all train answers are 'True' or 'False'")

    subset_size = config.get("train_subset_size")
    if subset_size is not None and subset_size > len(loaded[train_split]):
        report.fail(
            f"train_subset_size={subset_size} exceeds the split size "
            f"{len(loaded[train_split])}"
        )

    limit = config.get("max_prompt_length")
    if limit is not None:
        for split_name in (train_split, eval_split):
            split = loaded[split_name]
            if "packed_prompt_tokens" in split.column_names:
                maximum = max((length for length in split["packed_prompt_tokens"] if length is not None), default=0)
                if maximum > limit:
                    report.fail(f"{split_name} contains packed inputs of {maximum} tokens, exceeds max_prompt_length={limit}")

    return loaded[train_split]


def print_rendered_prompts(config, split, report, count=2):
    """Show what the model will actually see. Read these before spending GPU time."""
    print("\nRendered prompts")
    if split is None:
        report.skip("dataset unavailable; cannot render prompts")
        return

    from dataset_processing_boolean import process_boolean_dataset

    class _Args:
        task_spec = config.get("task_spec", "gen")
        sys_prompt_name = config.get("sys_prompt_name")

    try:
        processed = process_boolean_dataset(split.select(range(count)), _Args())
    except Exception as exc:
        report.fail(f"prompt construction failed: {exc}")
        return

    for i in range(count):
        row = processed[i]
        print(f"\n{'=' * 78}\nEXAMPLE {i}  (gold answer: {row['answer']})\n{'=' * 78}")
        for message in row["prompt"]:
            print(f"\n--- {message['role']} ---\n{message['content']}")
    print(f"\n{'=' * 78}")


# --- Entrypoint --------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a training YAML config")
    parser.add_argument(
        "--num-processes",
        type=int,
        default=1,
        help="Number of accelerate processes the job will launch with; batch math depends on it",
    )
    parser.add_argument("--no-prompts", action="store_true", help="Skip rendering example prompts")
    args = parser.parse_args()

    try:
        import yaml
    except ImportError:
        print("pyyaml is required: pip install -r requirements-dev.txt", file=sys.stderr)
        return 2

    with open(args.config) as f:
        config = yaml.safe_load(f)

    print(f"Checking {args.config}")
    print(f"  model:   {config.get('model_name_or_path')}")
    print(f"  dataset: {config.get('dataset_name')}")

    report = Report()
    check_reward_funcs(config, report)
    check_prompt_and_format(config, report)
    check_batch_math(config, args.num_processes, report)
    split = check_dataset(config, report)
    if not args.no_prompts:
        print_rendered_prompts(config, split, report)

    print(f"\n{'=' * 78}")
    if report.errors:
        print(f"FAILED with {len(report.errors)} error(s) and {len(report.warnings)} warning(s):")
        for error in report.errors:
            print(f"  - {error}")
        return 1
    print(f"PASSED with {len(report.warnings)} warning(s).")
    for warning in report.warnings:
        print(f"  - {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
