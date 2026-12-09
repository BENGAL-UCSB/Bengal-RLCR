"""GRPO training entrypoint for the boolean (True/False) fact-verification domain.

Counterpart to `rl_runner.py`. It exists as a separate entrypoint because
`rl_runner.py` hardcodes its reward registry and its dataset processor at
`rl_runner.py:71` and `rl_runner.py:80`, with no hook to swap either.

Everything else is shared and unmodified: `arguments.GRPOScriptArguments`,
`arguments.GRPOConfig`, `arguments.ModelConfig` and `GRPO_Trainer.CustomTrainer`
are all imported as-is, so the optimisation is identical to the paper's and only
the *verifier* differs.

Usage:
    accelerate launch --num_processes 4 --config_file deepspeed.yaml \\
        rl_runner_boolean.py --config configs/Qwen3-8B/boolean/RLCR.yaml
"""

import json
import logging
import os
os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
import sys
from functools import partial

import datasets
import torch
import transformers
from datasets import load_dataset
from transformers import set_seed
from trl import TrlParser

from GRPO_Trainer import CustomTrainer
from arguments import GRPOConfig, GRPOScriptArguments, ModelConfig
from checkpoint_retention import StripOptimizerStateCallback, newest_resumable_checkpoint
from dataset_processing_boolean import process_boolean_dataset
from reward_fns_boolean import BOOLEAN_REWARD_FUNCS, FORMAT_PATTERN_REWARDS
from resume_compat import enable_rng_state_load

logger = logging.getLogger(__name__)


# --- Reward registry ---------------------------------------------------------
# The registry itself lives in `reward_fns_boolean` so that
# `scripts/check_boolean_setup.py` can validate a config's reward names without
# importing torch or trl. Here it is only resolved and bound.

def build_reward_funcs(script_args):
    """Resolve config reward names to callables, binding `format_pattern`."""
    unknown = [name for name in script_args.reward_funcs if name not in BOOLEAN_REWARD_FUNCS]
    if unknown:
        raise ValueError(
            f"Unknown reward function(s) {unknown}. Available: {sorted(BOOLEAN_REWARD_FUNCS)}"
        )
    reward_funcs = []
    for name in script_args.reward_funcs:
        func = BOOLEAN_REWARD_FUNCS[name]
        if name in FORMAT_PATTERN_REWARDS:
            func = partial(func, format_pattern=script_args.format_pattern)
        reward_funcs.append(func)
    return reward_funcs


# --- Setup helpers -----------------------------------------------------------
# Identical to `rl_runner.py`; duplicated rather than imported so that this
# entrypoint has no import-time dependency on the original module.

def logger_setup(script_args, training_args, model_args):
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f" distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )
    logger.info(f"Model parameters {model_args}")
    logger.info(f"Script parameters {script_args}")
    logger.info(f"Training parameters {training_args}")


def model_init(model_args, training_args):
    logger.info("*** Initializing model kwargs ***")
    torch_dtype = (
        model_args.torch_dtype
        if model_args.torch_dtype in ["auto", None]
        else getattr(torch, model_args.torch_dtype)
    )
    return dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
    )


# --- Training ----------------------------------------------------------------

def main(script_args, training_args, model_args):
    set_seed(training_args.seed)
    logger_setup(script_args, training_args, model_args)

    # NOT get_last_checkpoint(): that returns the highest-numbered checkpoint-N without
    # looking inside it, so once retention starts stripping optimizer state it can hand
    # back a weights-only directory. Resuming from one raises
    # `ValueError: Can't find a valid checkpoint` from
    # transformers/integrations/deepspeed.py -- AFTER the queue wait, which has run to
    # ~36 h for an 8-GPU allocation here. `keep >= 2` should make this unreachable;
    # the helper exists so that "should" is not what a lost allocation rests on.
    last_checkpoint = newest_resumable_checkpoint(training_args.output_dir)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming training at {last_checkpoint=}.")

    # transformers 4.51.3 hardcodes `torch.load(rng_file, weights_only=True)` at
    # trainer.py:3130 when restoring RNG state, and an rng_state file holds numpy's
    # random state -- whose array reconstructor is not on torch's safe allowlist. Every
    # rank dies with UnpicklingError ~3 minutes in, before the first training step
    # (job 777579). Allowlisting the numpy types keeps weights_only=True in force rather
    # than disabling the check. See resume_compat.py for the full diagnosis, and
    # run it against a checkpoint to verify before submitting.
    if last_checkpoint is not None or training_args.resume_from_checkpoint is not None:
        added = enable_rng_state_load()
        logger.info(f"Resume: allowlisted {len(added)} numpy type(s) for torch.load.")

    with training_args.main_process_first(desc="load and process boolean dataset"):
        dataset = load_dataset(script_args.dataset_name, name=script_args.dataset_config)
        reward_funcs = build_reward_funcs(script_args)
        dataset = process_boolean_dataset(dataset, script_args)

    for split in dataset:
        if "messages" in dataset[split].column_names:
            dataset[split] = dataset[split].remove_columns("messages")

    training_args.model_init_kwargs = model_init(model_args, training_args)

    if training_args.wandb_project is not None:
        os.environ["WANDB_PROJECT"] = training_args.wandb_project

    train_dataset = dataset[script_args.dataset_train_split]
    eval_dataset = dataset[script_args.dataset_test_split]
    if script_args.train_subset_size is not None:
        train_dataset = train_dataset.select(range(script_args.train_subset_size))
    if script_args.eval_subset_size is not None:
        eval_dataset = eval_dataset.select(range(script_args.eval_subset_size))

    logger.info(f"Train split {script_args.dataset_train_split}: {len(train_dataset)} examples")
    logger.info(f"Eval split {script_args.dataset_test_split}: {len(eval_dataset)} examples")
    logger.info("Example prompt:\n%s", train_dataset[0]["prompt"])

    #############################
    # Initialize the GRPO trainer
    #############################
    trainer = CustomTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if training_args.eval_strategy != "no" else None,
    )

    # Reclaim ~115 GB of the ~131 GB each checkpoint costs, as soon as it is safe to.
    # Without this a run grows at ~98 GB/hour and five epochs is ~3.5 TB; with it the
    # footprint is 2 full checkpoints plus 16.4 GB each thereafter. The newest two always
    # keep their optimizer state, so preemption recovery is unaffected. Failures inside
    # the callback warn and are swallowed -- unreclaimed disk must never kill a 36-hour
    # job. See checkpoint_retention.py for why this is in-loop rather than post-hoc.
    trainer.add_callback(StripOptimizerStateCallback(training_args.output_dir))

    ###############
    # Training loop
    ###############
    logger.info("*** Train ***")
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint

    # Where we start from, so we can tell afterwards whether anything actually trained.
    # Read from the checkpoint rather than predicted: no assumption about how transformers
    # computes its step target.
    steps_before = 0
    if checkpoint is not None:
        try:
            with open(os.path.join(checkpoint, "trainer_state.json")) as f:
                steps_before = json.load(f).get("global_step", 0)
        except (OSError, ValueError) as exc:
            logger.warning(f"Could not read global_step from {checkpoint}: {exc}")

    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = train_result.metrics
    metrics["train_samples"] = script_args.train_subset_size
    try:
        trainer.save_state()
    except Exception:
        print("Failed to save state, please debug")

    ##################################
    # Save model and create model card
    ##################################
    # `save_model` below runs unconditionally, so a resume that trains ZERO steps still
    # overwrites the saved model. That is the real hazard when continuing a run, and it
    # cannot be reliably prevented before launch: transformers derives its step target by
    # building an actual DataLoader (`max_steps = ceil(num_train_epochs *
    # len(dataloader) // gradient_accumulation_steps)`), and TRL replaces the sampler for
    # GRPO so each prompt repeats `num_generations` times. Any pre-flight prediction of
    # that number duplicates library internals and drifts.
    #
    # So check what HAPPENED instead of predicting it. `trainer.state.global_step` after
    # train() is ground truth, whatever transformers decided the target was.
    steps_after = trainer.state.global_step
    if checkpoint is not None and steps_after <= steps_before:
        logger.error(
            f"Trained 0 steps: resumed at {steps_before}, ended at {steps_after}. "
            f"REFUSING to overwrite {training_args.output_dir} -- the existing model is "
            f"more valuable than an identical rewrite, and this run had no effect. "
            f"Almost certainly num_train_epochs needs raising above "
            f"{training_args.num_train_epochs}."
        )
        return

    logger.info("*** Save model ***")
    if checkpoint is not None:
        logger.info(f"Trained {steps_after - steps_before} step(s): "
                    f"{steps_before} -> {steps_after}")
    trainer.save_model(training_args.output_dir)
    logger.info(f"Model saved to {training_args.output_dir}")

    kwargs = {
        "dataset_name": script_args.dataset_name,
        "tags": ["rl-verify", "boolean-belief"],
    }
    if trainer.accelerator.is_main_process:
        trainer.create_model_card(**kwargs)
        # Restore k,v cache for fast inference
        trainer.model.config.use_cache = True
        trainer.model.config.save_pretrained(training_args.output_dir)

    # No final in-training eval on purpose. eval_strategy="steps" only fires on exact
    # multiples of eval_steps, and an 89-step epoch (5754 examples / 64 prompts) is
    # prime, so no eval_steps value hits both intermediate points and the last step.
    # The reported numbers come from evaluation_boolean.py on the saved checkpoint
    # instead -- 1 GPU, ~5 min, temperature 0 (deterministic), on the held-out test and
    # OOD splits. That is reproducible and re-runnable, which in-training eval at
    # temperature 0.9 on the validation split is not. See eval_configs/Boolean-models/.


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
